from __future__ import annotations
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import gc
import math
import sys
import numpy as np
from sim.rate_audit import estimate, write_csv
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from breadth_memory import (
    REG,
    KEEP,
    CASES,
    SPLIT,
    ROOT,
    broker_for,
    config,
    prices,
    history,
    prior,
    base,
    month_table,
    Shortfall,
)
from review_duration import costs
from winner_orders import path
from gain_proposal import suggestion

KEY = "14acb82384deade005004971da29104d93ec55f4a99233212907fc6e73147d41"
PLAN = ROOT / "winner-follow.json"
OUT = ROOT / "winner-follow"
CASES_ALL = [*CASES, (2022, 0)]
HOURS = (1, 4, 5, 10)
GROUPS = read(PLAN)["design"]["variants"]
PREFIX = "年 递补 费用 启动 延迟"
COLUMNS = "小时 净收益 每小时 最大回撤 最差日 最差小时 交易成本 资金费 成交数 部分成交 未成交 总换手 调仓时点 可检查 正收益 单一贡献 方向支持 触发时点 发出减仓请求 调整次数 实际减少多头 实际减少空头 持仓异常"
EVENT_INFO = "时点 最高盈利合约 入选金额 首小时组合 首小时主合约 最近买卖差 主动卖出占优 是否新增多头 目标减持金额 其他合约合计"
MEASURES = "期限 保持收益 单独减多增量 分散减多增量 双侧定向增量 双侧分散增量 单独减空增量 选币增量 交互增量 定向多头金额 分散多头金额 空头金额 金额偏差百分比 可比 价格影响 成交成本影响 资金费影响 平仓准备影响 后续持仓差"


def expected(k, profile, qty, known):
    table = profile["plans"][k]
    values = np.array([table.get(s, q) for s, q in zip(known, qty, strict=True)], float)
    assert np.all(np.sign(qty) * values >= -1.0e-8)
    return k, values


class Candidate:
    def __init__(self, v, active, variant):
        self.v = v
        self.active = active
        self.variant = variant
        self.events = {}
        self.recorded = []
        self.rules = {
            s: dict(step=step, minimum=minimum)
            for s, step, minimum in zip(v.panel.symbols, v.step, v.minimum, strict=True)
        }
        self.stats = Counter()

    def __call__(self, k, held, positions, incomes):
        if k < 2 or not self.active[k - 2]:
            return None
        self.stats["scheduled"] += 1
        if k + 4 > len(self.active):
            return None
        assert not any(self.active[k : k + 4])
        v = self.v
        p = v.panel
        now = 960 + k
        cut = now - 2
        prior = positions[k - 2]
        if (abs(prior - held) > v.step * 1.0e-7).any():
            self.stats["changed"] += 1
            return None
        self.stats["checked"] += 1
        pnl = incomes[k - 2]
        net = float(pnl.sum())
        if net <= 1.0e-7:
            return None
        self.stats["positive"] += 1
        pos = int(pnl.argmax())
        if pnl[pos] <= net + 1.0e-7:
            return None
        self.stats["concentrated"] += 1
        if prior[pos] <= 0:
            return None
        self.stats["long"] += 1
        price = p.close[cut]
        q = {s: x for s, x in zip(p.symbols, prior.tolist(), strict=True) if abs(x) > 1e-9}
        moves = dict(zip(p.symbols, pnl.tolist(), strict=True))
        levels = dict(zip(p.symbols, price.tolist(), strict=True))
        entry = suggestion(q, moves, net, levels, self.rules)
        if not entry["eligible"]:
            return None
        s = entry["leader"]
        assert s == p.symbols[pos] and p.time[cut] == p.time[now] - 7200
        if not v.live[cut, pos] or p.volume[cut, pos] <= 0:
            self.stats["invalid"] += 1
            return None
        prev = positions[k - 3, pos] if k >= 3 else 0.0
        hit = 2.0 * p.buy[cut, pos] / p.volume[cut, pos] - 1.0
        assert np.isfinite(hit) and -1.000001 <= hit <= 1.000001
        self.stats["accepted"] += 1
        cells = [
            int(p.time[now]),
            s,
            prior[pos] * price[pos],
            net,
            pnl[pos],
            hit,
            int(hit < 0),
            int(prev <= 0),
            entry["amount"],
            net - pnl[pos],
        ]
        self.events[k] = entry, cells
        self.recorded.append(cells)
        if self.variant == 0 or (self.variant >= 6 and hit >= 0):
            return None
        return expected({6: 3, 7: 4}.get(self.variant, self.variant), entry, held, p.symbols)


def isolated(m, model, delay, quotes, baseline, k, case):
    first, end, v, weights, triggers = m
    rows, _, _, holdings, _, _, _ = baseline
    instructions, label = case
    p = v.panel
    i = k + 960
    limit = min(k + 10, len(triggers))
    start = holdings[k - 1]
    funds = rows[k - 1][2]
    close = p.close[i - 1]
    tick = np.broadcast_to(p.ticks, p.open.shape)[i - 1]
    reserve = estimate(abs(start) * close, close, v.volume[i - 3], tick, model["scenario"]["costs"])
    assert abs(reserve.sum() - rows[k - 1][6]) < 1.0e-6
    paths = []
    quantity = []
    done = []
    for arm in range(6):
        trader = broker_for(delay, model, quotes, [m])
        trader.steps = dict(zip(p.symbols, v.step, strict=True))

        def single(offset, held, units, marks):
            if not arm or offset != k:
                return None
            return expected(arm, instructions, held, p.symbols)

        report = path(
            v, model, first, end, weights, triggers, trader, funds, k, limit, start, reserve, single
        )
        out, fills, _, storage, _, _, adjustments = report
        if arm == 0:
            np.testing.assert_allclose(storage, holdings[k:limit], rtol=0, atol=1.0e-8)
            np.testing.assert_allclose(
                np.array([r[1:] for r in out]), np.array([r[1:] for r in rows[k:limit]]), rtol=0, atol=1.0e-6
            )
        else:
            assert len(adjustments) == 1 and adjustments[0][:2] == (int(p.time[i]), arm)
        path_data = costs(v, out, storage, start, reserve.sum(), k).cumsum(0)
        paths.append(path_data)
        quantity.append(storage)
        done.append(adjustments[0] if adjustments else [0] * 7)
        assert len(fills) == len(trader.records)
    sold = done[3][4]
    long = done[4][4]
    cover = done[3][5]
    gap = abs(sold - long) / max(1.0e-9, sold) * 100
    short = np.minimum(np.array([q[0] for q in quantity]), 0)
    match = np.allclose(short[3], short[4], rtol=0, atol=1e-7)
    ready = bool(min(sold, long, cover) > 1.0e-8 and gap <= 1.0 and match and not any(z[2] for z in done))
    records = []
    for h in HOURS:
        if k + h > limit:
            continue
        effect = [x[h - 1] - paths[0][h - 1] for x in paths]
        direct, prorata, both, total, hedge = [x[-1] for x in effect[1:]]
        spread = both - total
        interaction = both - direct - hedge
        residual = float(abs(quantity[3][h - 1] - quantity[0][h - 1]) @ p.close[i + h - 1])
        assert abs(both - effect[3][:4].sum()) < 1.0e-6
        records.append(
            [
                *label,
                h,
                paths[0][h - 1, 4],
                direct,
                prorata,
                both,
                total,
                hedge,
                spread,
                interaction,
                sold,
                long,
                cover,
                gap,
                int(ready),
                *effect[3][:4],
                residual,
            ]
        )
    return records


def full(schedule, model, delay, quote, variant, split):
    equity = 10000.0
    totals = Counter()
    plans = []
    orders = []
    values = []
    traces = []
    broker = broker_for(delay, model, quote, schedule)
    paid = turnover = 0.0
    n = 0
    for month in schedule:
        begin, end, v, weights, selected = month
        blank = np.zeros(len(v.panel.symbols))
        study = Candidate(v, selected, variant)
        report = path(
            v, model, begin, end, weights, selected, broker, equity, 0, len(selected), blank, blank, study
        )
        rows, trades, _, positions, _, _, executed = report
        ledger = costs(v, rows, positions, blank, 0.0, 0)
        values.append(ledger)
        n += len(trades)
        paid += math.fsum(order[4] for order in trades)
        turnover += math.fsum(abs(order[2] * order[3]) for order in trades)
        equity = rows[-1][2]
        plans.extend(study.recorded)
        orders.extend(executed)
        totals += study.stats
        assert study.stats["invalid"] == 0
        if split:
            for k, case in study.events.items():
                traces.extend(isolated(month, model, delay, quote, report, k, case))
    matrix = np.vstack(values)
    tick = matrix[:, 4]
    nav = 10000.0 + np.r_[0.0, tick.cumsum()]
    assert (
        abs(nav[-1] - equity) < 1.0e-6
        and abs(paid + matrix[:, 1].sum()) < 1.0e-6
        and n == len(broker.records)
    )
    assert abs(matrix[:, 3].sum()) < 1.0e-6
    dd = 100 * (1.0 - nav / np.maximum.accumulate(nav)).max()
    actual = [r for r in orders if not r[2] and r[6] > 0]
    info = [
        len(tick),
        tick.sum(),
        tick.mean(),
        dd,
        tick.reshape(-1, 24).sum(1).min(),
        tick.min(),
        paid,
        -matrix[:, 2].sum(),
        n,
        broker.tally["部分"],
        broker.tally["未成交"],
        turnover,
        totals["scheduled"],
        totals["checked"],
        totals["positive"],
        totals["concentrated"],
        totals["long"],
        len(plans),
        len(orders),
        len(actual),
        math.fsum(r[4] for r in actual),
        math.fsum(r[5] for r in actual),
        totals["changed"],
    ]
    return info, matrix, plans, orders, traces


def run_year(job):
    y, o, tier, sample = job
    source = history(y, o, tier, (REG, KEEP)) if y != 2022 else None
    quotes = prices if y == 2022 else source.quotes
    model = dict(config(KEEP, tier), capital=5000)
    ref = prior(y, o, tier)
    stats = []
    checks = []
    paths = []
    proposals = []
    orders = []
    examples = []
    failed = []
    incremental = []
    for phase in range(6):
        schedule = base(source, KEEP, phase)
        for delay in SPLIT[tier]:
            lead = [y, o, tier, phase, delay]
            for arm in range(8):
                label = [*lead, arm]
                try:
                    info, matrix, choices, actual, pair = full(schedule, model, delay, quotes, arm, arm == 0)
                except Shortfall as e:
                    failed.append([*label, str(e)])
                    if arm == 0:
                        raise
                    continue
                if arm == 0:
                    baseline = matrix
                    required, paid, n = ref[6, phase, delay]
                    np.testing.assert_allclose(matrix[:, 4], required, atol=1.0e-6, rtol=0)
                    assert abs(info[6] - paid) < 1.0e-6 and info[8] == n
                    checks.append([*lead, abs(matrix[:, 4] - required).max(), info[6] - paid, n])
                    examples.extend([*lead, *r] for r in pair)
                stats.append([*label, *info])
                proposals.extend([*label, *r] for r in choices)
                orders.extend([*label, *r] for r in actual)
                paths.append(matrix[:, 4])
                mark = np.full(len(matrix), -99999, dtype=int)
                for r in actual:
                    if r[2] or r[6] == 0:
                        continue
                    k = (r[0] - schedule[0][0]) // 3600
                    assert 0 <= k < len(mark) and mark[k] < 0
                    mark[k] = k
                last = np.maximum.accumulate(mark)
                gap = np.arange(len(matrix)) - last
                where = np.select([last < 0, gap < 4, gap == 4], [3, 0, 1], default=2)
                extra = matrix - baseline
                assert np.max(abs(extra[where == 3]), initial=0) < 1.0e-6
                for segment in range(4):
                    part = extra[where == segment]
                    incremental.append([*label, segment, len(part), *part.sum(0)])
            if sample:
                return lead, len(stats), len(examples), len(orders), len(failed)
        print(y, o, tier, phase, len(stats), len(examples), len(failed), flush=True)
    output = OUT / f"{tier}-{y}-{o}"
    output.mkdir(exist_ok=True, parents=True)
    reports = {}
    for file, names, values in (
        ("accounts", PREFIX + " 版本 " + COLUMNS, stats),
        ("profiles", PREFIX + " 版本 " + EVENT_INFO, proposals),
        ("movements", PREFIX + " 版本 时点 动作 风控覆盖 计划金额 实减多头 实减空头 笔数", orders),
        ("cases", PREFIX + " " + EVENT_INFO + " " + MEASURES, examples),
        (
            "periods",
            PREFIX + " 版本 时段 小时 价格影响 成本影响 资金费影响 预计平仓成本影响 净增量",
            incremental,
        ),
        ("baseline", PREFIX + " 收益误差 成本差 成交数", checks),
        ("failed", PREFIX + " 版本 原因", failed),
    ):
        label = names.split()
        target = output / (file + ".csv")
        assert all(len(x) == len(label) for x in values), (file, len(label), len(values[0]))
        write_csv(target, label, values)
        reports[target.name] = digest(target)
    capture = output / "hourly.npz"
    if capture.exists():
        with np.load(capture, allow_pickle=False) as z:
            np.testing.assert_allclose(z["net"], np.stack(paths), rtol=0, atol=1.0e-7)
    else:
        np.savez_compressed(capture, net=np.stack(paths))
    reports[capture.name] = digest(capture)
    assert len(stats) + len(failed) == 6 * len(SPLIT[tier]) * len(GROUPS)
    frozen(
        output / "receipt.json",
        dict(
            design=KEY,
            source=digest(Path(__file__)),
            calculation=digest(Path(__file__).with_name("winner_orders.py")),
            count=len(stats),
            failures=len(failed),
            files=reports,
        ),
    )
    quotes.cache_clear()
    month_table.cache_clear()
    gc.collect()
    return y, o, tier, len(stats), len(examples), len(failed)


def run(n, option):
    assert 1 <= n <= 6 and option in ("test", "all") and len(GROUPS) == 8
    assert digest(PLAN) == KEY and all(digest(Path(f)) == sha for f, sha in read(PLAN)["sources"].items())
    if option == "test":
        for task in ((2024, 0, "regular", True), (2022, 0, "pressure", True)):
            print(run_year(task), flush=True)
        return
    jobs = [(y, o, tier, False) for y, o in CASES_ALL for tier in SPLIT]
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(run_year, jobs))
    print(sum(r[3] for r in results), sum(r[4] for r in results), sum(r[5] for r in results))


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
