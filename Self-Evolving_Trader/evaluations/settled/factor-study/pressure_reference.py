from __future__ import annotations
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np
import pandas as pd
from pressure_audit import HOME, tab
from pressure_timing import base
from pressure_phase import CASES
from pressure_inputs import load_data
from pressure_engine import run_year
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from sim.group_ledger import frozen, read
from paired_engine import history, planned, config, run, FIELDS

ORIGINAL = HOME / "timing-06"
DEST = HOME / "slow-confirmation"
PROOF = read(ORIGINAL / "receipts.json")
ALL = {}


def restore(job):
    y, o, p = job
    label = f"{y}-{o}-{p}"
    ref = ORIGINAL / label
    assert digest(ref / "verified.json") == PROOF["receipts"][label]
    assert all(digest(ref / k) == v for k, v in read(ref / "verified.json")["files"].items())
    out = tab(ref / "accounts.csv")
    value = tab(ref / "coins.csv")
    with np.load(ref / "hourly.npz") as z:
        hours = z["net"]
    src, weights, data = ALL[y, o]
    model = config("regime-half", "pressure")
    results = []
    events = []
    evidence = []
    for row_id, q in out[out.版本.isin([15, 35])].iterrows():
        ix, lag, wealth = int(q.版本), int(q.延迟), int(q.复投)
        threshold = 0.02 if ix == 15 else 0.01
        w = weights[1 if ix == 15 else 2]
        aligned = planned(src.months, p, w, src.proposal["seen"][:, 0])
        proposal = dict(model, threshold=threshold, reinvest=bool(wealth))
        args = [10000.0, 10000.0, wealth, 7.5, 2.0, 4.0, 0.05, threshold]
        state, net, portfolio, _ = run(src, aligned, proposal, lag)
        _, fast, _, detail = run_year(data, w, np.arange(len(w)) % 6 == p, lag, args, True)
        refhours = hours[row_id]
        gold = np.asarray([q[k] for k in FIELDS.split()])
        sub = value[(value.版本 == ix) & (value.复投 == wealth) & (value.延迟 == lag)]
        refcoins = dict(zip(sub.合约, sub.净收益))
        assert set(refcoins) == set(portfolio)
        coin_error = max(abs(refcoins[s] - v) for s, v in portfolio.items())
        np.testing.assert_allclose(net, fast, rtol=0, atol=1e-6)
        np.testing.assert_allclose(net, refhours, rtol=0, atol=1e-6)
        np.testing.assert_allclose(state, gold, rtol=0, atol=1e-5)
        assert coin_error < 1.0e-6
        entry = [y, o, p, lag, wealth, ix]
        results.append(
            [*entry, len(net), state[10], abs(fast - net).max(), abs(gold - state).max(), coin_error]
        )
        daily = net.reshape(-1, 24).sum(1)
        for title, begin, span in [
            ("最差日", daily.argmin() * 24, 24),
            ("最佳日", daily.argmax() * 24, 24),
            ("最差小时", net.argmin(), 1),
            ("最佳小时", net.argmax(), 1),
        ]:
            left = begin
            right = begin + span
            contribution = detail[left:right, :, 5].sum(0)
            assert abs(contribution.sum() - net[left:right].sum()) < 1.0e-6
            pos = int(np.argmax(abs(contribution)))
            stamp = int(data.clock[left])
            past = 0 if begin == 0 or begin in data.spans[:, 0] else detail[left - 1, pos, 1]
            first = detail[left, pos, 1]
            events.append(
                [
                    *entry,
                    title,
                    stamp,
                    net[left:right].sum(),
                    data.symbols[left, pos],
                    contribution[pos],
                    past,
                    first,
                    detail[left, pos, 6],
                    detail[left:right, pos, 3].sum(),
                    detail[left:right, pos, 2].sum(),
                    data.hour[right - 1, pos, 1],
                ]
            )
        for t in np.flatnonzero(np.arange(len(w)) % 6 == p):
            if t >= len(w):
                continue
            old = detail[t - 1, :, 1] if t > 0 and t not in data.spans[:, 0] else np.zeros(20)
            evidence.append(
                [
                    *entry,
                    int(data.clock[t]),
                    int((np.abs(detail[t, :, 1] - old) > 1.0e-9).sum()),
                    float(abs(old * data.hour[t, :, 6]).sum()),
                    float(abs(detail[t, :, 1] * data.hour[t, :, 0]).sum()),
                    float(np.sum(detail[t, :, 2])),
                ]
            )
    assert len(results) == 8
    src.quotes.cache_clear()
    return label, results, events, evidence


def main(n):
    assert 1 <= n <= 18
    start = time.time()
    for y, o in CASES:
        prior = history(y, o, "pressure", ("regime-half",))
        src = load_data(y, o, True)
        weights = np.concatenate(
            [base(src.targets[a:b, 0], src.series[ix]) for ix, (a, b) in enumerate(src.spans)], axis=1
        )
        ALL[y, o] = (prior, weights, src)
    jobs = [(y, o, phase) for y, o in CASES for phase in range(6)]
    total, events, actions = [], [], []
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        for f in as_completed([pool.submit(restore, k) for k in jobs]):
            label, lines, extremes, evidence = f.result()
            total.extend(lines)
            events.extend(extremes)
            actions.extend(evidence)
            print(label, len(total), flush=True)
    assert len(total) == 240 and len(events) == 960
    DEST.mkdir(parents=True, exist_ok=True)
    fields = {}
    for name, cols, rows in [
        ("controls", "小时 成交数 每小时偏差 指标偏差 分合约偏差", total),
        (
            "tails",
            "极值 时间 净收益 主要合约 主要贡献 调仓前数量 首小时数量 初始价 资金费 实际交易支出 结束价",
            events,
        ),
        ("executions", "时间 调整合约数 原名义持仓 现名义持仓 下单支出", actions),
    ]:
        f = DEST / (name + ".csv")
        write_csv(f, ("年 递补 起点 延迟 复投 版本 " + cols).split(), sorted(rows))
        fields[f.name] = digest(f)
    frozen(
        DEST / "report.json",
        dict(
            program=digest(Path(__file__)),
            input=digest(ORIGINAL / "receipts.json"),
            source=digest(Path(__file__).with_name("paired_engine.py")),
            count=len(total),
            time=time.time() - start,
            files=fields,
        ),
    )
    print("实际重算", len(total), sum(q[6] for q in total), np.max(np.array(total)[:, -3:], 0))
    print(pd.Series([q[9] for q in events if q[6] == "最差小时"]).value_counts().head(3).to_dict())


if __name__ == "__main__":
    main(int(sys.argv[1]))
