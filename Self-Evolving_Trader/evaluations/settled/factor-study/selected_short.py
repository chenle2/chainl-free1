from __future__ import annotations
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import math
import numpy as np
from sim.attribution import account, midpoint
from sim.group_ledger import read, advance, frozen
from sim.paper import new_account
from sim.regime_observation import digest
from sim.trader_view import known_positions
from decision_clock import SOURCE, DESK, HOUR, write_table
from gain_trial import move
from short_target import check, KEY, PLAN, TITLES, NAMES, select

T = 1798365600
DIR = DESK / "short-specific"


def inputs(uid):
    data = read(DESK / f"plans/{T}.json")
    market = data["market"]
    proposal = data["plans"]["forward." + uid]
    assert proposal["initial"] == "half" and proposal["category"] == "逆向扩散"
    assert proposal["scene"]["net"] < -0.35 and not proposal["scene"]["due"]
    symbols = market["symbols"]
    account = read(SOURCE / uid / "paper.json")
    held, _ = known_positions(account["trades"], symbols, proposal["scene"]["issued"])
    units = np.array([held[s] for s in symbols])
    rules = read(SOURCE / f"events/{T - HOUR}/market.json")["entries"]
    step = np.array([rules[s]["rules"]["step"] for s in symbols])
    count = np.array([rules[s]["rules"]["minimum"] for s in symbols])
    close = np.array(market["close"])
    relative = np.array(market["relative"])
    flow = np.array(market["imbalance"])
    plans = []
    for arm in range(9):
        target = select(units, close, relative, flow, step, count, arm)
        plans.append(
            {
                s: round(float(target[i]), 12)
                for i, s in enumerate(symbols)
                if abs(target[i] - units[i]) > step[i] * 1.0e-7
            }
        )
    return dict(initial=held, plans=plans)


def run(stop):
    check()
    assert stop in [T + HOUR, T + 4 * HOUR]
    meta = read(SOURCE / "trial.json")
    data = {}
    refs = {str(PLAN): KEY}
    for k in range(meta["start"], stop + HOUR, HOUR):
        src = SOURCE / f"events/{k}"
        fields = ["market.json"] if k == stop else ["market.json", "decision.json", "funding.json"]
        data[k] = [read(src / f) for f in fields]
        for f in fields:
            refs[str(src / f)] = digest(src / f)
    tables = []
    trades = []
    totals = []
    for uid in NAMES:
        base = SOURCE / uid
        profile = read(base / "model.json")
        assert digest(base / "model.json") == meta["versions"][uid]
        refs[str(base / "model.json")] = meta["versions"][uid]
        original = read(base / "paper.json")
        setup = inputs(uid)
        baseline = sum(math.fsum(r["pnl"].values()) for r in original["hours"] if T <= r["start"] < stop)
        current = []
        for arm in range(9):
            with TemporaryDirectory() as area:
                folder = Path(area)
                state = new_account(profile, meta["versions"][uid], meta["start"])
                for moment, records in data.items():
                    end = moment == stop
                    market = records[0]
                    order, charge = (None, None) if end else records[1:]
                    if moment >= T and not end:
                        assert not order["targets"][uid]["due"]
                    advance(state, folder, uid, order, market, charge, end)
                    if moment == T:
                        targets = move(uid, setup, state, market, folder, arm, T)
                assert not state["invalid"] and all(not r["invalid"] for r in state["hours"])
                booked, result = account(
                    folder, state, T, stop, data[T][0]["before"], data[stop][0]["before"]
                )
                assert (
                    result.missing == 0
                    and abs(math.fsum(s.net for s in booked.values()) - result.net) < 1.0e-6
                )
                if arm == 0:
                    assert abs(result.net - baseline) < 1.0e-6
                turnover = math.fsum(r[9] for r in targets)
                fees = math.fsum(r[10] for r in targets)
                reduced = ",".join(sorted(set(r[2] for r in targets)))
                exposure = math.fsum(
                    v["qty"] * midpoint(data[stop][0]["before"][s]) for s, v in state["positions"].items()
                )
                trades.extend(targets)
                current.append(
                    [
                        uid,
                        arm,
                        TITLES[arm],
                        reduced,
                        turnover,
                        fees,
                        result.price_pnl + result.spread,
                        -result.spread,
                        -result.fee,
                        -result.funding,
                        -result.reserve,
                        result.net,
                        result.net - baseline,
                        exposure,
                    ]
                )
        assert len(current) == 9
        main, comp = current[3], current[4]
        diff = 100 * (abs(main[4] - comp[4]) / main[4]) if main[4] > 1.0e-6 else None
        tables.extend(current)
        totals.append(
            [
                uid,
                main[3],
                main[4],
                comp[4],
                diff,
                main[12],
                main[11] - comp[11],
                main[11] - current[1][11],
                int(diff is not None and diff <= 1.0),
            ]
        )
    segment = DIR / str(stop)
    segment.mkdir(exist_ok=True, parents=True)
    files = dict(
        [
            write_table(segment, stem, title, items)
            for stem, title, items in [
                (
                    "options",
                    "策略 编号 方案 减仓合约 成交金额 手续费 价格影响 执行成本影响 手续费影响 资金费影响 平仓准备变化 净收益 相对保持增量 期末净敞口",
                    tables,
                ),
                (
                    "trades",
                    "策略 编号 合约 毫秒 原持仓 剩余持仓 数量 中间价 成交价 金额 手续费 成交偏差 订单簿摘要",
                    trades,
                ),
                (
                    "paired",
                    "策略 目标合约 指定成交 分散成交 差异百分比 相对持有 相对分散 相对全账户减半 金额可比",
                    totals,
                ),
            ]
        ]
    )
    if stop > T + HOUR:
        assert files["trades.csv"] == digest(DIR / str(T + HOUR) / "trades.csv")
    frozen(
        segment / "review.json",
        dict(
            plan=KEY,
            source=digest(Path(__file__)),
            script=digest(Path(__file__).with_name("short_target.py")),
            inputs=refs,
            tables=files,
            begin=T,
            end=stop,
            method="已观察首小时结果后登记的回看，后续保留原数量与成交凭据。",
        ),
    )
    print(len(tables), len(trades), totals)


if __name__ == "__main__":
    run(int(sys.argv[1]))
