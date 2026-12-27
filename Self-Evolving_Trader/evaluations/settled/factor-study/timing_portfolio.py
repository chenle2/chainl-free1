from __future__ import annotations
import gc
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import frozen
from sim.rate_audit import write_csv
from shared_ledger import (
    SPLIT,
    CASES,
    STATS,
    table,
    history,
    config,
    REG,
    KEEP,
    Shortfall,
    prices,
    month_table,
)
from equal_exposure import (
    setup,
    KEY,
    DIR,
    SCENARIOS,
    SIZE,
    SPEC,
    parameters,
    prior,
    align,
    schedules,
    measure,
)

PREF = "年 递补 费用 启动 延迟"


def samples(job):
    y, o, tier, sample = job
    required, anchor = prior(y, o, tier)
    swapped, second = prior(y, 1 - o, tier) if y == 2026 else (None, None)
    source = history(y, o, tier, (REG, KEEP)) if y != 2022 else None
    quotes = prices if source is None else source.quotes
    model = config(REG, tier)
    scores = []
    outcomes = []
    pending = []
    check = []
    attempts = []
    records = []
    validity = []
    for phase in range(6):
        arms = table(source, phase)
        for lag in SPLIT[tier]:
            head = [y, o, tier, phase, lag]
            proofs, local = required[phase, lag]
            other = swapped[phase, lag][1] if swapped else None
            decisions, evidence = parameters(arms[0], local, other, proofs[8][3])
            records.extend([*head, *row] for row in evidence)
            raw = {}
            paths = {}
            for version in [0, 1, 2, 3, 4, 5] + ([8] if swapped else []):
                calendar = schedules(arms, decisions, version)
                try:
                    measures, profit = measure(calendar, phase, lag, model, quotes, SIZE)
                except Shortfall as err:
                    if version in (0, 1):
                        raise
                    pending.append([*head, version, str(err)])
                    continue
                if version in (0, 1):
                    comparison, count, fee, ratio = proofs[version * 8]
                    np.testing.assert_allclose(profit, comparison, atol=1.0e-6, rtol=0)
                    assert abs(measures[7] - fee) < 1.0e-6 and measures[9] == count
                    check.append(
                        [
                            *head,
                            version,
                            float(abs(profit - comparison).max()),
                            float(measures[7] - fee),
                            count,
                            ratio,
                        ]
                    )
                raw[version] = measures, profit
                if version in (1, 3):
                    paths[version] = calendar
            if 3 in raw:
                try:
                    new, trial, gap = align(paths, raw, phase, lag, model, quotes)
                    raw.update(new)
                    attempts.extend([*head, *r] for r in trial)
                    validity.append([*head, gap, len(trial), int(gap <= SPEC["match"])])
                except Shortfall as err:
                    pending.extend([*head, arm, str(err)] for arm in (6, 7))
            else:
                pending.extend([*head, arm, "定比对照未完成"] for arm in (6, 7))
            for idx, (metrics, pnl) in sorted(raw.items()):
                scores.append([*head, idx, SCENARIOS[idx], *metrics])
                outcomes.append(pnl)
            if sample:
                print(validity, flush=True)
                return y, o, tier, len(scores), len(pending), len(check)
        print(y, o, tier, phase, len(scores), len(pending), len(attempts), flush=True)
    folder = DIR / f"{tier}-{y}-{o}"
    folder.mkdir(exist_ok=True, parents=True)
    files = {}
    for name, labels, data in [
        ("scores", PREF + " 版本 方法 " + STATS + " 平均净敞口绝对值 总成交额 小时标准差 资金上限", scores),
        (
            "inputs",
            PREF + " 时间 时长 复盘 年均 一周前 先前均值 历史次数 一周前可用 另一池 另一池可用",
            records,
        ),
        ("baseline", PREF + " 版本 逐时差 成本差 成交数 份额", check),
        ("scales", PREF + " 批次 调整侧 预算 目标 结果 绝对偏差率", attempts),
        ("aligned", PREF + " 偏差率 调整数 达标", validity),
        ("missing", PREF + " 版本 原因", pending),
    ]:
        cols = labels.split()
        file = folder / (name + ".csv")
        assert all(len(r) == len(cols) for r in data)
        write_csv(file, cols, data)
        files[file.name] = digest(file)
    f = folder / "ledgers.npz"
    if not f.exists():
        np.savez_compressed(f, net=np.stack(outcomes))
    else:
        with np.load(f, allow_pickle=False) as z:
            np.testing.assert_allclose(z["net"], np.stack(outcomes), atol=1e-6, rtol=0)
    files[f.name] = digest(f)
    assert len(scores) + len(pending) == (9 if swapped else 8) * 6 * len(SPLIT[tier])
    frozen(
        folder / "receipt.json",
        dict(
            terms=KEY,
            origin=anchor,
            other=second,
            program=digest(Path(__file__)),
            logic=digest(Path(__file__).with_name("equal_exposure.py")),
            tables=files,
            count=len(scores),
            failed=len(pending),
        ),
    )
    quotes.cache_clear()
    month_table.cache_clear()
    gc.collect()
    return y, o, tier, len(scores), len(pending), sum(v[-1] for v in validity)


def main(cpu, stage):
    setup()
    assert 1 <= cpu <= 6 and stage in ("check", "full")
    if stage == "check":
        for task in ((2026, 0, "pressure", True), (2024, 0, "regular", True), (2022, 0, "pressure", True)):
            print(samples(task), flush=True)
        return
    work = [(y, o, tier, False) for y, o in [*CASES, (2022, 0)] for tier in SPLIT]
    with ProcessPoolExecutor(max_workers=cpu, mp_context=get_context("spawn")) as executor:
        results = list(executor.map(samples, work))
    print(sum(r[3] for r in results), sum(r[4] for r in results), sum(r[5] for r in results))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
