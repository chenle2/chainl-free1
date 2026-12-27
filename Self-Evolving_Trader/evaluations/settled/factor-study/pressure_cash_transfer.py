from __future__ import annotations
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np
import time
from sim.group_ledger import frozen, read
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pressure_audit import HOME, tab
from pressure_reset_wealth import prepare, calculate, EXPECTED, DEST as INPUT
from pressure_bounded_engine import FailedFill

KEY = "f1bec841906c21b6d07c36d2a584ab4fe6de4525efe32ed662cab7654819a3d6"
PLAN = HOME / "prior-wealth-67.json"
PROFILE = read(PLAN)["design"]
OUTPUT = HOME / "prior-wealth-67"
OPEN = {}
REFERENCE = {}


def setup():
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    prepare()
    ref = read(INPUT / "proof.json")
    assert digest(Path(__file__).with_name("pressure_reset_wealth.py")) == ref["code"]
    assert all(digest(INPUT / file) == h for file, h in ref["files"].items())
    assets = tab(INPUT / "assets.csv")
    inputs = assets[assets.资金处理 == "连续"]
    for job, group in inputs.groupby(["模型", "措施", "相位", "延迟", "复投", "年", "递补"]):
        initial, end = EXPECTED[job][:2]
        month = group.groupby("月").净收益.sum().sort_index().to_numpy()
        assert len(month) == 12 and abs(initial + month.sum() - end) < 1.0e-5
        OPEN[job] = initial + np.r_[0.0, month.cumsum()[:-1]]
        REFERENCE[job] = group.set_index(["月", "合约"])[["价格支出前", "执行费用", "资金费", "净收益"]]
    assert len(OPEN) == 192


def response(job, month, capital, own):
    record, units, *_ = calculate(job, month, capital)
    codes = [asset[1] for asset in units]
    data = np.asarray([v[2:] for v in units])
    assert len(codes) == len(set(codes)) == 20
    if own:
        ready = REFERENCE[job].loc[month + 1].reindex(codes)
        np.testing.assert_allclose(data, ready.to_numpy(), rtol=0.0, atol=1.0e-5)
    assert abs(data[:, 3].sum() - (record[1] - record[0])) < 1.0e-6
    return codes, data, record[2]


def contrast(item):
    test, phase, lag, grow, y, o = item
    p = phase if test in (25, 43) else 0
    job_a = PROFILE["方案"], PROFILE["基准"], phase, lag, grow, y, o
    job_b = PROFILE["方案"], test, p, lag, grow, y, o
    groups = []
    summaries = []
    errors = []
    for month in range(12):
        a = OPEN[job_a][month]
        b = OPEN[job_b][month]
        header = [*item, month + 1, a, b]
        try:
            labels, aa, h = response(job_a, month, a, True)
            other, bb, _ = response(job_b, month, b, True)
            assert labels == other
            if abs(a - b) < 1.0e-10:
                ab = aa
                ba = bb
            else:
                paired, ab, _ = response(job_a, month, b, False)
                alternate, ba, _ = response(job_b, month, a, False)
                assert labels == paired == alternate
        except FailedFill as exc:
            errors.append([*header, str(exc)])
            continue
        behavior = (ba - aa + bb - ab) / 2.0
        wealth = (ab - aa + bb - ba) / 2.0
        gap = bb - aa
        np.testing.assert_allclose(gap, behavior + wealth, rtol=0.0, atol=1.0e-8)
        for diff in (behavior, wealth, gap):
            np.testing.assert_allclose(
                diff[:, 0] - diff[:, 1] - diff[:, 2], diff[:, 3], rtol=0.0, atol=1.0e-7
            )
        raw = np.column_stack([aa[:, 3], bb[:, 3], ba[:, 3], ab[:, 3], gap[:, 3], behavior, wealth])
        for j, name in enumerate(labels):
            groups.append([*header, h, name, *raw[j]])
        summaries.append([*header, h, *np.sum(raw, axis=0)])
    return groups, summaries, errors


def main(n):
    now = time.time()
    setup()
    jobs = [
        (choice, phase, delay, flag, y, o)
        for choice in PROFILE["措施"]
        for phase in (0, 1)
        for delay in (180, 600)
        for flag in (0, 1)
        for y, o in [(2022, 0), (2023, 0), (2024, 0), (2025, 0), (2026, 0), (2026, 1)]
    ]
    results = {jobs[0]: contrast(jobs[0])}
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        tasks = {pool.submit(contrast, k): k for k in jobs[1:]}
        for f in as_completed(tasks):
            results[tasks[f]] = f.result()
            if len(results) % 24 == 0:
                print(len(results), time.time() - now, flush=True)
    coins, months, miss = ([row for key in jobs for row in results[key][k]] for k in range(3))
    assert len(months) + len(miss) == len(jobs) * 12
    prefix = "措施 相位 延迟 复投 年 递补 月 原本金 试验本金 "
    terms = "原净额 试验净额 用原本金试验 用试验本金持有 总差 调整行情 调整支出 调整资金费 调整净收益 本金行情 本金支出 本金资金费 本金净收益"
    files = {}
    OUTPUT.mkdir(exist_ok=True, parents=True)
    for stem, header, values in [
        ("assets", "小时 合约 " + terms, coins),
        ("months", "小时 " + terms, months),
        ("invalid", "原因", miss),
    ]:
        columns = (prefix + header).split()
        assert all(len(r) == len(columns) for r in values)
        f = OUTPUT / (stem + ".csv")
        write_csv(f, columns, values)
        files[f.name] = digest(f)
    frozen(
        OUTPUT / "proof.json",
        dict(
            script=digest(Path(__file__)),
            plan=KEY,
            pairs=len(months),
            missed=len(miss),
            files=files,
            seconds=time.time() - now,
        ),
    )
    print(len(coins), len(months), len(miss), time.time() - now)


if __name__ == "__main__":
    main(int(sys.argv[1]))
