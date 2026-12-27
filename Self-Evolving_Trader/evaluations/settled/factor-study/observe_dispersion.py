from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import csv
import numpy as np
from state_selection import gains, relative_scores, CONDITIONS, summarize
from allocate_period import FRICTION, POOLS, sample, minute_path, MARKS, TradingMonth, HERE, OUT as PREVIOUS
from regime_odds import folds, load_train
from sim.group_ledger import read
from sim.regime_observation import digest
from sim.rate_audit import write_csv

OUTPUT = PREVIOUS.parent / "selection"
GATE = read(OUTPUT / "plan.json")
M = GATE["share"]
H = GATE["horizon"]


def ratios(x, labels):
    names = list(labels)
    width = x[:, names.index("dispersion_24")]
    scale = x[:, names.index("market_vol")] * np.sqrt(24.0)
    return width / np.maximum(1.0e-9, scale)


def variants(train, past, now):
    earlier = np.concatenate([w["original"][0] for w in past])
    timer = train["clock"]
    start = now["clock"][0]
    rows, goal = gains(earlier, timer, H)
    valid = timer[rows] + (H + GATE["embargo"]) * 3600 <= start
    target = goal[valid]
    old = rows[valid]
    clock = timer[old]
    week = clock // 604800
    assert max(clock) + (H + GATE["embargo"]) * 3600 <= start
    w = 2.0 ** (-(start - clock) / (86400 * 180))
    dispersion = ratios(train["x"][old], now["labels"])
    threshold = np.quantile(dispersion, GATE["q"])
    flag = train["states"][old] + 6 * (dispersion >= threshold)
    standard = list(relative_scores(train, earlier, now, np.arange(len(now["clock"])), H))
    sizes = {}
    local = {}
    for state in range(12):
        use = flag == state
        sizes[state] = int(use.sum())
        if use.sum() < GATE["minimum"]:
            continue
        mu, error, _ = summarize(target[use], np.ones(use.sum()), week[use], w[use])
        strength = use.sum() / (use.sum() + GATE["shrink"])
        local[state] = (strength, mu - 0.65 * error)
    for i, (field, stat) in enumerate((("x", "states"), ("x_late", "later"))):
        old_rating = standard[i][2]
        recent = ratios(now[field], now["labels"])
        state = now[stat] + 6 * (recent >= threshold)
        revised = old_rating.copy()
        for key, (strength, mu) in local.items():
            mask = state == key
            revised[mask] = old_rating[mask] * (1 - strength) + mu * strength
        a, b = [np.argsort(-x, kind="stable", axis=1)[:, :M] for x in (old_rating, revised)]
        assert np.isfinite(revised).all()
        yield a, b, recent >= threshold, threshold


def assess(job):
    group, history, key = job
    past, cur, train = load_train(history, key)
    pre = list(variants(train, past, cur))
    n = len(cur["clock"])
    hours = np.arange(n - H + 1)
    assert np.all(cur["signal_time"] < cur["clock"])
    operators = []
    cases = []
    for shift, (base, variant, high, level) in enumerate(pre):
        target = gains(cur["original"][0], cur["clock"], H)[1]
        value = np.stack(
            [np.take_along_axis(target, rank[: len(hours)], axis=1).mean(1) for rank in (base, variant)]
        )
        change = np.mean(np.sort(base, 1) != np.sort(variant, 1), axis=1)
        for extreme, label in ((0, "普通"), (1, "较大")):
            keep = high[hours] == extreme
            if not np.any(keep):
                continue
            operators.append(
                [
                    key[:7],
                    group,
                    shift,
                    label,
                    level,
                    int(keep.sum()),
                    int((change[hours][keep] > 0).sum()),
                    value[0, keep].mean(),
                    value[1, keep].mean(),
                    (value[1, keep] - value[0, keep]).mean(),
                ]
            )
    if group == "price":
        return operators, [], None
    with np.load(HERE / key, allow_pickle=False) as archive:
        legs = archive["instant"], archive["delayed"]
        a, b = int(archive["start"]), int(archive["end"])
        symbols = tuple(archive["instruments"])
    v, first = sample(POOLS[int(key[:4])], "20", a, b)
    assert v.panel.symbols == symbols and n * 3600 == b - a
    stress = {t: minute_path(path, v.panel, t, t + 86400) for t, path in MARKS.items() if a <= t < b}
    strategy = TradingMonth(
        a,
        b,
        v,
        first,
        {"top": dict(capital=10000.0, reinvest=False, threshold=0.005)},
        {},
        None,
        {},
        {},
        {},
        stress,
    )
    paths = np.zeros((2, 3, 6, n // 24))
    for tier, fee in enumerate(FRICTION):
        late = int(tier == 2)
        lag = 1 + late
        for phase in range(6):
            due = np.arange(phase, n, 6)
            for i, label in enumerate(GATE["choices"]):
                selected = pre[late][i][due]
                movement = int(np.sum(~(selected[1:, :, None] == selected[:-1, None, :]).any(2)))
                positions = legs[late][due[:, None], selected].mean(1)
                assert abs(positions).sum(1).max() <= 1.00001
                signal = np.zeros_like(v.panel.open)
                signal[due + first - 1 - lag] = positions
                net, result, low, failure = strategy.settle("top", phase, lag, fee, 10000.0, (signal, 6))
                nav = 10000.0 + np.r_[0.0, net.cumsum()]
                dd = (1.0 - nav / np.maximum.accumulate(nav)).max()
                paths[i, tier, phase] = net.reshape(-1, 24).sum(1)
                cases.append(
                    [
                        key[:7],
                        label,
                        CONDITIONS[tier],
                        phase,
                        n,
                        net.sum(),
                        result[2],
                        result[3],
                        result[4],
                        dd,
                        result[7] / n,
                        movement,
                        low,
                        int(failure < len(net)),
                    ]
                )
    print(key, len(cases), flush=True)
    return operators, cases, paths


def main():
    assert digest(OUTPUT / "plan.json") == "c9dab6d5dbeeba25a4d8ef83dfcfad890a85558bb289ccf5f0dd81e43ae9970f"
    assert digest(HERE / "manifest.json") == GATE["base"]
    tasks = list(folds("liquid")) + list(folds("price"))
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        records = list(pool.map(assess, tasks, chunksize=4))
    predictions = sum([r[0] for r in records], [])
    portfolios = sum([r[1] for r in records], [])
    with (PREVIOUS / "dispatch.csv").open(encoding="utf-8-sig") as f:
        old = {
            (r[0], r[4], int(r[3])): float(r[7])
            for r in list(csv.reader(f))[1:]
            if r[1:3] == ["6", "6"] and r[5] == "六类状态"
        }
    for row in portfolios:
        if row[1] == GATE["choices"][0]:
            assert abs(old[row[0], row[2], row[3]] - row[5]) < 1.0e-6
    assert len(portfolios) == 2 * len(old)
    write_csv(
        OUTPUT / "rank.csv",
        ["月", "市场", "信息滞后", "分化", "阈值", "小时", "选择变化", "原前五均值", "新前五均值", "增量"],
        predictions,
    )
    write_csv(
        OUTPUT / "portfolio.csv",
        [
            "月",
            "方法",
            "条件",
            "启动",
            "小时",
            "净收益",
            "费用",
            "资金费支出",
            "交易数",
            "回撤",
            "持仓",
            "策略切换",
            "最差不利净值",
            "耗尽",
        ],
        portfolios,
    )
    summary = []
    rng = np.random.default_rng(GATE["seed"])
    for first, end, caption in (
        ("2024-01", "2026-01", "前两年"),
        ("2026-01", "2027-01", "2026"),
        ("2024-01", "2027-01", "全期"),
    ):
        blocks = [r[2] for job, r in zip(tasks, records) if job[0] == "liquid" and first <= job[2][:7] < end]
        pnl = np.concatenate(blocks, axis=3)
        dates = pnl.shape[-1]
        raw = pnl.sum(-1) / (dates * 24)
        change = raw[1] - raw[0]
        draw = (pnl[1, 0] - pnl[0, 0]).mean(0)
        assert np.isclose(change[0].mean(), draw.mean() / 24)
        indices = ((rng.integers(0, dates, (5000, (dates + 27) // 28, 1)) + np.arange(28)) % dates).reshape(
            5000, -1
        )[:, :dates]
        bounds = np.quantile(draw[indices].mean(1) / 24, [0.025, 0.975])
        stats = np.array(
            [
                [
                    [float(row[k]) for k in (6, 7, 8, 9, 11)]
                    for row in portfolios
                    if first <= row[0] < end and row[2] == CONDITIONS[0] and row[1] == v
                ]
                for v in GATE["choices"]
            ]
        )
        delta = (stats[1] - stats[0]).sum(0) / 6
        summary.append(
            [
                caption,
                dates * 24,
                raw[0, 0].mean(),
                raw[1, 0].mean(),
                *change.mean(1),
                int((change[0] > 0).sum()),
                *bounds,
                *stats[:, :, 3].max(1),
                delta[0] / dates / 24,
                delta[1] / dates / 24,
                delta[2],
                delta[4],
            ]
        )
    write_csv(
        OUTPUT / "comparison.csv",
        [
            "期间",
            "小时",
            "基线",
            "新每小时",
            "增益",
            "成本提高",
            "信号滞后",
            "改善起点",
            "28日下界",
            "28日上界",
            "原最差月回撤",
            "新最差月回撤",
            "交易成本变化",
            "资金费变化",
            "交易数变化",
            "切换变化",
        ],
        summary,
    )
    print(len(predictions), len(portfolios))
    print(summary[-1])


if __name__ == "__main__":
    main()
