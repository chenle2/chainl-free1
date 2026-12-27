from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import time
import numpy as np
from sim.basket import utc
from sim.rate_audit import write_csv
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from pressure_audit import HOME
from pressure_shock_orders import setup, SIGNAL, PRICES_FLAT, FEED, STORAGE, DEST as SOURCE
from pressure_shock_observation import SAMPLES

DEST = HOME / "shock-recovery-88"
SPEC = DEST.with_suffix(".json")
KEY = "b46379973c29ebafeb7c29ee0147e321393be9d94dab1f8fe251b46f18e18648"
PLAN = read(SPEC)["design"]
GAP = PLAN["间隔"]
LIFE = PLAN["信号延续"]
WINDOW = PLAN["观察分钟"]
BOUNCE = PLAN["恢复阈值"]
BUY = PLAN["主动买入"]
COUNT = PLAN["广度"]
FACETS = (
    "分批直接",
    "五点反弹与成交",
    "仅五点反弹",
    "仅主动成交",
    "三个合约急跌",
    "广度与反弹",
    "三倍成交额",
    "反弹或广度",
    "反弹且买盘改善",
)


def ratio(orders):
    amounts = orders.sum(0)
    total = amounts.sum()
    return amounts[1] / total if total > 0.0 else -1.0


def features(price, flow, low, breadth):
    assert len(price) == len(flow) and len(price) > 0 and np.isfinite(price[-1]) and price[-1] > 0.0
    now = price[-1]
    change = now / low - 1.0
    ret = [now / price[-n - 1] - 1.0 if len(price) > n and price[-n - 1] > 0.0 else np.nan for n in (1, 3, 5)]
    recent = ratio(flow[-3:]) if len(flow) >= 3 else -1.0
    before = ratio(flow[-4:-1]) if len(flow) >= 4 else -1.0
    last = ratio(flow[-1:])
    den = flow[-63:-3].sum() if len(flow) >= 63 else 0.0
    size = 20.0 * flow[-3:].sum() / den if den > 0.0 else -1.0
    return [change, *ret, recent, size, before, last, breadth]


def conditions(table):
    shock, _, _, _, buys, size, before, last, wide = table
    recovered = shock >= BOUNCE
    demand = buys >= BUY
    common = wide >= COUNT
    better = before >= 0.0 and last > before and last >= 0.5
    return (
        True,
        recovered and demand,
        recovered,
        demand,
        common,
        common and recovered,
        size >= 3.0,
        common or recovered,
        recovered and better,
    )


def records(start, prices, cash, signal, names):
    any_down = signal[:, :2].sum(1) > 0
    alert = (signal[:, 2:] >= 2) & any_down[:, None]
    spread = alert.sum(1)
    warnings = np.flatnonzero(spread)
    markets = {}
    cluster = -GAP - 1
    prior = -GAP - 1
    for t in warnings:
        if t - prior > GAP:
            cluster = t
        markets[t] = start + int(cluster + 1) * 60
        prior = t
    events = []
    raw = []
    accepted = defaultdict(list)
    times = defaultdict(list)
    for j, name in enumerate(names):
        hours = np.flatnonzero(alert[:, j])
        if not len(hours):
            continue
        sections = np.split(hours, np.flatnonzero(np.diff(hours) > GAP) + 1)
        for section in sections:
            origin = section[0]
            start_time = start + int(origin + 1) * 60
            group = markets[origin]
            end = section[-1]
            level = 0
            count = 0
            moment = -1
            seen = 0
            low = np.inf
            limit = min(len(alert), end + LIFE + 1)
            for i in range(origin, limit):
                px = prices[i, j]
                if alert[i, j]:
                    moment = i
                    level = max(level, int(signal[i, 2 + j]))
                    count = max(count, int(spread[i]))
                    seen += 1
                if not 0.0 < px < np.inf:
                    continue
                low = min(low, px)
                if i - moment > LIFE:
                    continue
                feature = features(
                    prices[max(0, i - 62) : i + 1, j], cash[max(0, i - 62) : i + 1, j], low, count
                )
                stamp = start + int(i + 1) * 60
                flags = conditions(feature)
                raw.append(
                    [stamp, name, group, start_time, i - origin, i - moment, level, seen, px, low, *feature]
                )
                for code, allow in enumerate(flags):
                    if not allow:
                        continue
                    if code == 0 and not alert[i, j]:
                        continue
                    grade = int(signal[i, 2 + j]) if code == 0 else level
                    key = code, j
                    times[key].append((i, grade))
                    accepted[start_time, j, code].append((i, px, grade))
            for code in range(len(conditions([0.0] * 9))):
                moments = accepted[start_time, j, code]
                triggered = bool(moments)
                idx = origin if not triggered else moments[0][0]
                after = prices[idx, j]
                fields = []
                for n in WINDOW:
                    if idx + n >= len(prices):
                        fields.extend([np.nan] * 3)
                        continue
                    values = prices[idx : idx + n + 1, j]
                    if not np.isfinite(values).all() or np.min(values) <= 0.0:
                        fields.extend([np.nan] * 3)
                        continue
                    fields.extend(
                        [100.0 * (s / after - 1.0) for s in (values[-1], values.min(), values.max())]
                    )
                events.append(
                    [
                        name,
                        group,
                        start_time,
                        start + int(end + 1) * 60,
                        level,
                        code,
                        int(triggered),
                        int(idx - origin) if triggered else -1,
                        after,
                        *fields,
                    ]
                )
    keyed = []
    for (rule, j), pairs in sorted(times.items()):
        keyed.extend([rule, int(i), j, r] for i, r in pairs)
    return sorted(raw), sorted(events), keyed


def month(key, index):
    y, o = key
    src = STORAGE[key][0]
    a, b = src.spans[index]
    clock = int(src.clock[a])
    names = list(src.symbols[a])
    assert utc(clock)[:7] == f"{y}-{index + 1:02d}"
    prices = PRICES_FLAT[key][a * 60 : b * 60]
    cash = FEED[key][a:b, :, :, 3:5].reshape(-1, 20, 2)
    signal = SIGNAL[key][a * 60 : b * 60]
    raw, events, grid = records(clock, prices, cash, signal, names)
    got = [(i, j, g) for k, i, j, g in grid if not k]
    mask = (signal[:, 2:] >= 2) & (signal[:, 0:2].sum(1) > 0)[:, None]
    expected = [(int(i), int(j), int(signal[i, 2 + j])) for i, j in zip(*np.nonzero(mask), strict=True)]
    assert sorted(got) == expected
    assert len(grid) == len({(v[0], v[1], v[2]) for v in grid})
    checkpoints = set([len(signal) // 2])
    if expected:
        for i in [0, len(expected) // 2, -1]:
            t = expected[i][0] + 1
            checkpoints.update([t, min(t + 7, len(signal))])
    for cutoff in sorted(checkpoints):
        shortened, _, points = records(clock, prices[:cutoff], cash[:cutoff], signal[:cutoff], names)
        known = [r for r in raw if r[0] <= clock + cutoff * 60]
        assert len(shortened) == len(known)
        for line, confirmed in zip(known, shortened, strict=True):
            assert line[:4] == confirmed[:4]
            np.testing.assert_allclose(line[4:], confirmed[4:], rtol=0.0, atol=1.0e-9, equal_nan=True)
        assert [row for row in grid if row[1] < cutoff] == points
    code = [y, o, index + 1]
    return (
        [[*code, *r] for r in raw],
        [[*code, *r] for r in events],
        [[*code, *r] for r in grid],
        [
            *code,
            len(checkpoints),
            len(raw),
            len(events),
            len(grid),
            len(expected),
            len(set(r[1] for r in events)),
        ],
    )


def main():
    begin = time.time()
    assert digest(SPEC) == KEY and all(digest(Path(f)) == v for f, v in read(SPEC)["inputs"].items())
    setup()
    trials = [month(k, i) for k in SAMPLES for i in range(12)]
    raw, events, grid = ([r for item in trials for r in item[i]] for i in range(3))
    checks = [g[3] for g in trials]
    DEST.mkdir(exist_ok=True, parents=True)
    first = "年 递补 月 "
    columns = (
        first
        + "时点 合约 集群 事件起点 距触发 距上次 档位 警告数 当前价 最低价 反弹 一分钟 三分钟 五分钟 三分买入 相对成交 前三分买入 一分买入 广度"
    )
    outcomes = (
        first
        + "合约 集群 事件起点 末次警告 最高档 规则 确认 等待 评价起价 "
        + " ".join(f"时点{n} 最低{n} 最高{n}" for n in WINDOW)
    )
    files = {}
    for title, header, rows in [
        ("features", columns, raw),
        ("outcomes", outcomes, events),
        ("signals", first + "规则 行 合约序号 等级", grid),
        ("tests", first + "截断 样本 成熟 选择 基准 集群", checks),
    ]:
        assert all(len(r) == len(header.split()) for r in rows), title
        file = DEST / (title + ".csv")
        write_csv(file, header.split(), rows)
        files[file.name] = digest(file)
    frozen(
        DEST / "proof.json",
        dict(
            plan=KEY,
            program=digest(Path(__file__)),
            source=digest(SOURCE / "proof.json"),
            files=files,
            labels=list(FACETS),
            seconds=time.time() - begin,
        ),
    )
    print("急跌观察", len(raw), len(events), len(grid), sum(r[3] for r in checks), time.time() - begin)


if __name__ == "__main__":
    main()
