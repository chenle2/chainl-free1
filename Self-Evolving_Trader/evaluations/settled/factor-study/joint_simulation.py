from pathlib import Path
import math
import sys
from collections import defaultdict
from sim.group_ledger import read, frozen
from sim.live_table import write
from sim.regime_observation import digest
from sim.attribution import midpoint
from joint_plan import CODE, FILE, FOLDER, verify_composite
from sizing_forward import OPEN, END, DEST, BOOK, collect, records, trial, verify


def compare(stop):
    assert OPEN <= stop <= END and (stop - OPEN) % 3600 == 0
    length = (stop - OPEN) // 3600
    plan = verify_composite()
    prior = verify()
    _, markets, proof = collect(stop)
    if stop == OPEN:
        event = BOOK / f"events/{OPEN}"
        markets[OPEN] = markets[OPEN][0], read(event / "decision.json"), read(event / "funding.json"), False
        for name in ("decision.json", "funding.json"):
            proof[str(OPEN)][name] = digest(event / name)
    baseline = DEST / str(stop)
    records_before = records(baseline / "accounts.csv")
    known = read(baseline / "outcome.json")
    assert known["sources"] == proof and known["proof"] == digest(DEST / "tranches.json")
    comparison = []
    holdings = []
    original = []
    for uid in (0, 4):
        measured = trial(uid, OPEN, stop, prior, markets)
        previous = records_before[uid]
        assert abs(measured[0][3] - float(previous[3])) < 1.0e-7 and float(previous[13]) == round(
            measured[0][13], 8
        )
        original.append(measured)
    combined = [trial(i, OPEN, stop, plan, markets) for i in range(4)]
    details = combined[0][0]
    duo = [d[0] for d in original]
    delta = details[3] - sum(r[3] for r in duo)
    contrast = details[7] - sum(r[7] for r in duo)
    charges = [sum(r[i] for r in duo) - details[i] for i in range(8, 12)]
    assert abs(delta - contrast - math.fsum(charges)) < 1.0e-6

    prices = markets[OPEN][0]["entries"]
    signals = markets[OPEN][1]["targets"]
    individual_orders = defaultdict(list)
    for j in [*original, combined[0]]:
        for _, asset, stamp, q, p, fee, signature in j[2]:
            if stamp >= (OPEN + 3600) * 1000:
                continue
            assert prices[asset]["time"] == stamp
            individual_orders[asset].append([stamp, q, p, fee, signature])

    def units(items, s):
        return math.fsum(r[3] for r in items[2] if r[1] == s and r[2] < (OPEN + 3600) * 1000)

    nominal = maxuse = 0.0
    for s, events in individual_orders.items():
        positions = [units(v, s) for v in original]
        merged = units(combined[0], s)
        mid = midpoint(prices[s]["book"])
        prior_size = sum(abs(z) for z in positions) * mid
        cap = min(10000.0 * 0.98 * 0.25, signals["ridge-short"]["volume"][s] * 0.0025)
        residual = (merged - sum(positions)) * mid
        nominal += abs(residual)
        maxuse = max(maxuse, abs(sum(positions)) * mid / max(cap, 1.0e-8))
        holdings.append(
            [s, *positions, merged, mid, residual, prior_size, abs(merged) * mid, cap, events[0][0]]
        )
    assert abs(sum(r[6] for r in holdings) - math.fsum(r[13] for r in duo)) < 1.0e-6

    nav = 10000.0
    peak = nav
    draw = 0.0
    tracks = []
    for k in range(length):
        flows = [j[3][k][2] for j in original]
        combined_gain = combined[0][3][k][2]
        nav += sum(flows)
        peak = max(peak, nav)
        draw = max(draw, (1 - nav / peak) * 100)
        tracks.append(
            [
                original[0][3][k][1],
                *flows,
                sum(flows),
                combined_gain,
                combined_gain - sum(flows),
                nav - 10000.0,
                draw,
            ]
        )
    assert abs(nav - 10000.0 - sum(row[3] for row in duo)) < 1.0e-6
    separate = sum(row[3] for row in duo)
    check = rows_match(holdings, prices)
    for result in combined:
        h = result[0]
        comparison.append([*h, h[3] - separate, h[5] - draw])
    headline = dict(
        separate=separate,
        draw=draw,
        gross=math.fsum(v[13] for v in duo),
        change=delta,
        mark=contrast,
        costs=charges,
        units_gap=nominal,
        maxnet=maxuse,
        liquidity=check,
        first=OPEN,
        stop=stop,
        hours=length,
        approval=bool(delta > 0 and check and maxuse <= 1.000001) if stop == END else None,
    )
    target = FOLDER / str(stop)
    target.mkdir(exist_ok=True)
    table = {}

    for stem, fields, rows in [
        (
            "values",
            "编号 名称 小时 净收益 每小时 最大回撤 成交数 中间价损益 价差滑点 手续费 资金费 退出成本 首笔后净持仓 首笔后总持仓 初始持仓数 相对分别执行 回撤变化",
            comparison,
        ),
        (
            "price",
            "合约 反弹减半数量 优先留仓数量 合并数量 中间价 金额偏差 分别执行总额 合并执行总额 共同上限 时间",
            holdings,
        ),
        ("hourly", "时间 反弹减半 优先留仓 分开合计 合并交易 收益差 分开累计 分开回撤", tracks),
    ]:
        file = target / (stem + ".csv")
        assert all(len(v) == len(fields.split()) for v in rows)
        write(
            file,
            fields.split(),
            [[round(z, 8) or 0.0 if isinstance(z, float) else z for z in r] for r in rows],
        )
        table[file.name] = digest(file)
    frozen(
        target / "review.json",
        dict(
            plan=CODE,
            prior=digest(FILE),
            program=digest(Path(__file__)),
            base=digest(baseline / "outcome.json"),
            inputs=proof,
            tables=table,
            effects=headline,
        ),
    )
    print(length, [(r[0], round(r[3], 3), round(r[5], 4), round(r[13], 3)) for r in comparison])
    print(headline)


def rows_match(holdings, prices):
    for s, a, b, _, _, _, total, _, cap, _ in holdings:
        if total > cap + 1.0e-6:
            return False
        for side, direction in (("bids", -1), ("asks", 1)):
            available = math.fsum(float(q) for p, q in prices[s]["book"][side])
            if sum(max(direction * v, 0.0) for v in (a, b)) > available + 1.0e-9:
                return False
    return True


if __name__ == "__main__":
    compare(int(sys.argv[1]))
