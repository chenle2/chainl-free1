from __future__ import annotations
import csv
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from observe_dispersion import (
    OUTPUT,
    GATE,
    M,
    H,
    load_train,
    folds,
    FRICTION,
    CONDITIONS,
    HERE,
    POOLS,
    sample,
    minute_path,
    MARKS,
    TradingMonth,
    write_csv,
    relative_scores,
    gains,
    summarize,
    digest,
    read,
)
from sim.rate_audit import estimate


TYPES = (*GATE["choices"], "原六类核对成本", "细分后核对成本")
RULE = read(OUTPUT / "cost-plan.json")


def filter_cost(ordered, scores, day, view, first, lag, due):
    result = ordered[due].copy()
    clock = due + first - 1 - lag
    p = view.panel
    ticks = np.broadcast_to(p.ticks, p.close.shape)[clock]
    for i in range(1, len(due)):
        prior = result[i - 1]
        selected = result[i]
        if set(prior) == set(selected):
            continue
        row = due[i]
        at = clock[i]
        advantage = (scores[row, selected].mean() - scores[row, prior].mean()) * H
        assert advantage >= -1.0e-7
        current = day[row, prior].mean(0)
        next_ = day[row, selected].mean(0)
        amount = abs(next_ - current) * 9800.0
        costs = estimate(
            amount, p.close[at], view.volume[at], ticks[i], dict(commission=5.0, spread=4.0, slippage=1.0)
        )
        assert np.isfinite(costs).all()
        if advantage <= 2.0 * costs.sum():
            result[i] = prior
    return result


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
        yield a, b, old_rating, revised


def assess(job):
    group, history, key = job
    past, cur, train = load_train(history, key)
    pre = list(variants(train, past, cur))
    n = len(cur["clock"])
    operators = []
    cases = []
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
    paths = np.zeros((4, 3, 6, n // 24))
    for tier, fee in enumerate(FRICTION):
        late = int(tier == 2)
        lag = 1 + late
        for phase in range(6):
            due = np.arange(phase, n, 6)
            for i, label in enumerate(TYPES):
                rank = pre[late][i % 2]
                scores = pre[late][2 + i % 2]
                selected = rank[due] if i < 2 else filter_cost(rank, scores, legs[late], v, first, lag, due)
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


def summarize_cost(paths, rows, tasks):
    records = []
    rng = np.random.default_rng(RULE["seed"])
    for first, end, title in (
        ("2024-01", "2026-01", "前两年"),
        ("2026-01", "2027-01", "2026"),
        ("2024-01", "2027-01", "全期"),
    ):
        all_days = np.concatenate(
            [pieces for item, pieces in zip(tasks, paths) if first <= item[2][:7] < end], axis=3
        )
        performance = all_days.mean(2)
        n = performance.shape[-1]
        effect = performance[1:, 0] - performance[:1, 0]
        avg = effect.mean(1) / 24
        picks = (rng.integers(n, size=(5000, (n + 27) // 28, 1)) + np.arange(28)) % n
        weight = np.stack([np.bincount(w, minlength=n) for w in picks.reshape(5000, -1)[:, :n]])
        samples = (weight @ effect.T) / n / 24
        scale = np.maximum(samples.std(0), 1.0e-11)
        score = ((samples - avg) / scale).max(1)
        for j, tag in enumerate(TYPES[1:]):
            i = j + 1
            base = 0 if i < 2 else i - 2
            model = [r for r in rows if first <= r[0] < end and r[1] == tag and r[2] == CONDITIONS[0]]
            comparison = [
                r for r in rows if first <= r[0] < end and r[1] == TYPES[base] and r[2] == CONDITIONS[0]
            ]
            x = all_days[i] - all_days[base]
            benefit = x.mean((1, 2)) / 24
            floor, high = np.quantile(samples[:, j], [0.025, 0.975])
            added = np.quantile(weight @ x[0].mean(0) / (24 * n), [0.025, 0.975])
            difference = (
                np.array(
                    [
                        np.mean([r[q] for r in model]) - np.mean([r[q] for r in comparison])
                        for q in (6, 7, 8, 11)
                    ]
                )
                * len(model)
                / 6
            )
            calibrated = (1 + np.sum(score >= avg[j] / scale[j])) / 5001
            pmax = max(r[9] for r in model)
            cmax = max(r[9] for r in comparison)
            result = performance[i].mean(1) / 24.0
            assert np.isclose(result[0], sum(r[5] for r in model) / (6 * n * 24))
            entries = int((x[0].sum(1) > 1e-9).sum())
            records.append(
                [
                    title,
                    tag,
                    TYPES[base],
                    n * 24,
                    *result,
                    avg[j],
                    floor,
                    high,
                    calibrated,
                    *benefit,
                    *added,
                    entries,
                    pmax,
                    pmax - cmax,
                    difference[0] / 24 / n,
                    difference[1] / 24 / n,
                    difference[2],
                    difference[3],
                    np.sort(effect[j])[:-3].sum() / 24 / n,
                ]
            )
    return records


def main():
    assert (
        digest(OUTPUT / "cost-plan.json")
        == "65eeff9c4bd17746c6d9d5bb6e853ce8ebd40ebb3f31a9dc17e1035ac408b576"
    )
    assert digest(OUTPUT / "comparison.csv") == RULE["prior"]
    tasks = list(folds("liquid"))
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        trials = list(pool.map(assess, tasks, chunksize=4))
    full = sum((v[1] for v in trials), [])
    daily = [v[2] for v in trials]
    with (OUTPUT / "portfolio.csv").open(encoding="utf-8-sig") as f:
        old = list(csv.reader(f))
    check = [r for r in full if r[1] in TYPES[:2]]
    assert len(check) == len(old) - 1 and len(full) == len(check) * 2
    for orig, replayed in zip(old[1:], check):
        assert orig[:3] == replayed[:3]
        np.testing.assert_allclose(np.asarray(orig[3:], float), replayed[3:], rtol=0, atol=1.0e-7)
    result = summarize_cost(daily, full, tasks)
    write_csv(OUTPUT / "cost-paths.csv", old[0], full)
    write_csv(
        OUTPUT / "cost-result.csv",
        [
            "期间",
            "方法",
            "对照",
            "小时数",
            "净收益每小时",
            "成本提高后",
            "延迟一小时后",
            "相对原六类增量",
            "下界",
            "上界",
            "三项校正",
            "相对指定对照",
            "成本提高增量",
            "滞后增量",
            "指定对照下界",
            "指定对照上界",
            "改善起点",
            "最差月内回撤",
            "回撤增加",
            "费用增加",
            "资金费支出变化",
            "交易次数变化",
            "切换次数变化",
            "最高三日增量归零",
        ],
        result,
    )
    print(len(full), len(check), sum(r[-1] for r in full))


if __name__ == "__main__":
    main()
