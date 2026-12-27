from __future__ import annotations
import sys
from pathlib import Path
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pressure_family_inputs import PLAN, KEY, DIR
from pressure_audit import HOME, CASES, tab
from pressure_setup_helpers import cache_signals
from pressure_engine import run_year, FailedFill
from pressure_position import by_side
from pressure_factors import tilt
from pressure_risk import protect

DEST = HOME / "transfer-16/monthly-records"
LABELS = read(PLAN)["design"]["方案"]
READY = {}


def trials(w, z, rows, spans):
    rank = z["rank"][rows]
    combined = z["combined"][rows]
    active = z["jump"][rows]
    cash = z["cash"][rows]
    # 仅用本次可知的目标比较上一次已发出的空头金额。
    prev = np.vstack([np.zeros_like(w[:1]), w[:-1]])
    for left, right in spans:
        month = np.flatnonzero((rows >= left) & (rows < right))
        if len(month):
            prev[month[0]] = 0.0
    short = np.minimum(0.0, prev)
    limited = np.where(active & (w < short), short, w)
    first = tilt(w, combined, 0.5)
    return (
        w,
        by_side(w, rank, "多头", 0.25),
        by_side(w, rank, "空头", 0.25),
        tilt(w, rank, 0.25),
        first,
        w,
        first,
        protect(first, active, "仅多头", 0.5, True),
        by_side(w, -cash, "多头", 0.25),
        by_side(first, -cash, "多头", 0.25),
        limited,
        tilt(w, rank, -0.25),
    )


BASIS = "年 递补 策略 复投 启动 延迟 周期 版本 做法"
SCORES = "总小时 净收益 每小时 最大回撤 最差小时 最差日 换手金额 成交支出 资金费 平均仓位 成交数 部分 未成交 未成交额 最高占用 持仓超额小时 同侧增仓 同侧减仓 开仓 清仓 调整次数 毛收益"


def run(bundle):
    tag, files = bundle
    ready = DEST / f"{tag:03d}"
    ready.mkdir(exist_ok=True, parents=True)
    source = digest(Path(__file__))
    spec = digest(Path(__file__).with_name("pressure_setup_helpers.py"))
    receipt = ready / "proof.json"
    if receipt.is_file():
        stamp = read(receipt)
        assert stamp["program"] == source and stamp["helper"] == spec and stamp["design"] == KEY
        assert all(digest(ready / path) == value for path, value in stamp["files"].items())
        return tag, stamp["valid"], stamp["failed"], digest(receipt)
    metrics = []
    missed = []
    hours = []
    for y, o, role, model, invest, phase, span, periods, path, seal, code in files:
        assert digest(DIR / path) == seal
        view, z = READY[y, o]
        with np.load(DIR / path, allow_pickle=False) as q:
            weights = q["w"]
            rows = q["rows"]
            given = {180: q["curve"], 600: q["slow"]}
        assert (
            len(rows) == periods
            and len(weights) == periods
            and all(np.all((rows[(rows >= a) & (rows < b)] - a) % span == phase) for a, b in view.spans)
        )
        trigger = np.zeros(len(view.clock), dtype=bool)
        trigger[rows] = True
        proposals = trials(weights, z, rows, view.spans)
        for index, (label, signals) in enumerate(zip(LABELS, proposals, strict=True)):
            w = np.zeros((len(trigger), 20))
            w[rows] = signals
            changed = int((np.abs(signals - weights).sum(1) > 1.0e-8).sum())
            threshold = 0.005 if index in (0, 1, 2, 3, 4, 11) else 0.02
            settings = [10000.0, 10000.0, invest, 7.5, 2.0, 4.0, 0.05, threshold]
            for lag in (180, 600):
                prefix = [y, o, model, invest, phase, lag, span, index, label]
                try:
                    score, curve, _, _ = run_year(view, w, trigger, lag, settings, False)
                except FailedFill as err:
                    if index == 0:
                        raise
                    missed.append([*prefix, str(err)])
                    continue
                gain = curve - given[lag]
                if index == 0:
                    np.testing.assert_allclose(curve, given[lag], rtol=0.0, atol=1.0e-6)
                summary = curve.reshape(-1, 24).sum(1)
                metrics.append(
                    [*prefix, changed, *score, gain.mean(), np.max(abs(gain)), np.sum(abs(gain) > 1.0e-7)]
                )
                hours.append(np.pad(summary, (0, 366 - len(summary)), constant_values=np.nan))
    assert len(metrics) + len(missed) == len(files) * 2 * len(LABELS)
    checked = {}
    for file, cols, records in [
        ("scores", "改变计划 " + SCORES + " 每小时增量 最大差异小时 损益改变小时", metrics),
        ("missing", "问题", missed),
    ]:
        f = ready / (file + ".csv")
        names = (BASIS + " " + cols).split()
        assert all(len(row) == len(names) for row in records)
        write_csv(f, names, records)
        checked[f.name] = digest(f)
    output = ready / "daily.npz"
    np.savez_compressed(output, gain=np.stack(hours))
    checked[output.name] = digest(output)
    frozen(
        receipt,
        dict(program=source, helper=spec, design=KEY, files=checked, valid=len(metrics), failed=len(missed)),
    )
    return tag, len(metrics), len(missed), digest(receipt)


def main(n):
    started = time.time()
    assert digest(PLAN) == KEY and 1 <= n <= 32
    saved = read(DIR / "proof.json")
    assert digest(DIR / "index.csv") == saved["index"] and saved["plan"] == KEY and saved["paths"] == 2100
    assert all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    items = tab(DIR / "index.csv").values.tolist()
    assert len(items) == 1050
    for key in CASES:
        READY[key] = cache_signals(*key)
    jobs = list(enumerate([items[a : a + 10] for a in range(0, len(items), 10)]))
    values = {}
    good = 0
    failed = 0
    prepared = time.time()
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        for f in as_completed([pool.submit(run, k) for k in jobs]):
            tag, total, excluded, checksum = f.result()
            values[f"{tag:03d}"] = checksum
            good += total
            failed += excluded
            print("进度", len(values), good, failed, flush=True)
    assert good + failed == 2100 * len(LABELS)
    frozen(
        DEST / "verified.json",
        dict(
            source=digest(Path(__file__)),
            input=digest(DIR / "proof.json"),
            design=KEY,
            receipts=values,
            valid=good,
            failed=failed,
            prepare=prepared - started,
            duration=time.time() - started,
            n=n,
        ),
    )
    print("归档完成", len(values), good, failed, time.time() - started)


if __name__ == "__main__":
    main(int(sys.argv[1]))
