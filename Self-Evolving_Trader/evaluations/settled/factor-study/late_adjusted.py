from __future__ import annotations
import sys
import math
from pathlib import Path
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.book_receipt import validate
from sim.basket import utc
from sim.live_table import write
from sizing_forward import verify, BOOK, OPEN, END, FILE, DEST, collect, trial, records, OUT
from delay_report import fill, DELAY, METHOD, HOME

KEY = "2db07646c5028f5e00320899bb356a16dee6d9a7143451dae1a579d30c879504"
DESIGN = OUT / "small-book-delay.json"


def sources(end):
    profile = verify()
    plan = read(DESIGN)
    assert digest(DESIGN) == KEY and all(digest(Path(k)) == v for k, v in plan["sources"].items())
    assert OPEN <= end <= END and plan["issued_ms"] < profile["issued_ms"] < OPEN * 1000
    meta, tape, receipts = collect(end)
    market, order, charges, _ = tape[OPEN]
    place = BOOK / f"events/{OPEN}"
    assert meta["delay"] == 5
    if end == OPEN:
        order = read(place / "decision.json")
        charges = read(place / "funding.json")
        tape[OPEN] = market, order, charges, False
        for name in ("decision.json", "funding.json"):
            receipts[str(OPEN)][name] = digest(place / name)
    assert order["issued_ms"] > plan["issued_ms"]
    active = DEST / str(end)
    anchored = read(active / "outcome.json")
    assert anchored["proof"] == digest(FILE) and anchored["sources"] == receipts
    assert all(digest(active / k) == v for k, v in anchored["files"].items())
    prior = records(active / "accounts.csv")
    docs = {
        str(active / "outcome.json"): digest(active / "outcome.json"),
        str(FILE): digest(FILE),
        str(DESIGN): KEY,
    }
    paths = {}
    for lag in DELAY:
        file = HOME / str(OPEN) / (str(lag) + ".json")
        raw = read(file)
        assert raw["plan"] == METHOD and raw["delay"] == lag and raw["at"] == OPEN
        assert raw["main"] in (None, digest(place / "market.json"))
        if raw["main"] is None:
            assert all(v["status"] != "可比" for v in raw["quotes"].values())
        docs[str(file)] = digest(file)
        quotes = {}
        for name, v in raw["quotes"].items():
            if v["status"] != "可比":
                continue
            at = (OPEN + lag) * 1000
            validate(v, OPEN, name, v["time"])
            assert at <= v["sent"] <= v["time"] < at + 20000 and at <= v["book"]["E"] < at + 20000
            assert v["elapsed_ns"] >= 0
            quotes[name] = {**v, "rules": market["entries"][name]["rules"]}
        paths[lag] = quotes
    return profile, tape, docs, prior, paths


def actual_costs(items, sources):
    labels = []
    orders = {}
    market, plan, _, _ = sources[OPEN]
    config = plan["targets"]["ridge-short"]
    costs = read(BOOK / "ridge-short/model.json")["scenario"]["costs"]
    for uid, s, stamp, q, p, fee, key in items:
        if stamp >= (OPEN + 3600) * 1000:
            continue
        prior = market["entries"][s]
        assert prior["time"] == stamp
        px, c, x = fill(q, s, prior["book"], config, costs)
        assert abs(px - p) < 1.0e-8 and abs(c - fee) < 1.0e-8
        assert s not in orders
        orders[s] = (q, x, p, c)
        labels.append((uid, s, stamp, q, p, c, key))
    return orders, config, costs, labels


def compare_orders(q, ticket, allocation, costs):
    rules = ticket["rules"]
    book = ticket["book"]
    midpoint = (float(book["asks"][0][0]) + float(book["bids"][0][0])) * 0.5
    if abs(q) + 1.0e-9 < rules["minimum"] or abs(q) * midpoint + 1.0e-8 < rules["notional"]:
        return None
    if not math.isclose(
        abs(q) / rules["step"], round(abs(q) / rules["step"]), rel_tol=1.0e-11, abs_tol=1.0e-6
    ):
        return None
    try:
        return fill(q, ticket["symbol"], book, allocation, costs)
    except ValueError as err:
        if "深度不足" not in str(err):
            raise
        return None


def main(end):
    profile, data, proof, control, alternatives = sources(end)
    folder = DEST / f"timing-{end}"
    folder.mkdir(exist_ok=True, parents=True)
    clock = (end - OPEN) // 3600
    events = []
    comparison = []
    quotes = []
    for lag, tickets in alternatives.items():
        for s, item in tickets.items():
            quotes.append(
                [
                    lag,
                    s,
                    item["sent"],
                    item["time"],
                    item["book"]["E"],
                    item["elapsed_ns"] / 1.0e6,
                    item["time"] - item["book"]["E"],
                ]
            )
    for ident, spec in profile["pairs"].items():
        uid = int(ident)
        target = spec["allocation"]
        original, _, fills, _, _ = trial(uid, OPEN, end, profile, data)
        reference = next(r for r in control if int(r[0]) == uid)
        assert abs(original[3] - float(reference[3])) < 1.0e-6
        positions, rule, cost, orders = actual_costs(fills, data)
        for lag, tickets in alternatives.items():
            later = []
            for _, s, ts, q, p, fee, code in orders:
                candidate = compare_orders(q, tickets[s], rule, cost) if s in tickets else None
                projected = net = impact = None
                if candidate is not None:
                    projected, other, net = candidate
                    impact = positions[s][1] - net
                    later.append(impact)
                events.append([uid, s, lag, q, ts, p, fee, projected, impact, code])
            matched = len(later) == len(orders)
            advantage = math.fsum(later) if matched else None
            size = changed = net = delta = risk = None
            needed = {k for k, v in target.items() if abs(v) > 1.0e-12}
            status = "缺少所需盘口"
            if needed <= set(tickets):
                moved = data.copy()
                initial, order, charge, terminal = data[OPEN]
                updated = dict(initial, entries={**initial["entries"], **tickets})
                moved[OPEN] = updated, order, charge, terminal
                try:
                    line, _, revised, _, _ = trial(uid, OPEN, end, profile, moved)
                    actual = {r[1]: r[3] for r in revised if r[2] < (OPEN + 3600) * 1000}
                    changed = sum(
                        abs(actual.get(k, 0.0) - positions.get(k, (0.0,))[0]) > 1e-7 for k in needed
                    )
                    size = line[13]
                    net = line[3] if clock else None
                    delta = net - original[3] if clock else None
                    risk = line[5] if clock else None
                    status = "可比"
                    if clock and not changed and len(orders) == len(fills) == len(revised) and matched:
                        assert abs(delta - advantage) < 1.0e-6
                except ValueError as error:
                    if "深度不足" not in str(error):
                        raise
                    status = "深度不足"
            comparison.append(
                [
                    uid,
                    spec["name"],
                    spec["ceiling"],
                    clock,
                    lag,
                    len(orders),
                    len(later),
                    advantage,
                    status,
                    size,
                    changed,
                    original[3] if clock else None,
                    net,
                    delta,
                    risk,
                ]
            )
    files = {}
    for stem, names, values in [
        (
            "estimates",
            "编号 策略 上限 小时 延迟 原持仓合约 可比合约 同量成本改善 重新定量状态 调整后持仓金额 数量改变合约数 原收益 新收益 收益差 新回撤",
            comparison,
        ),
        (
            "amounts",
            "编号 合约 延迟 数量 原始时刻 原始成交价 原始手续费 延迟成交价 成本差 原始盘口摘要",
            events,
        ),
        ("receipts", "延迟 合约 请求毫秒 响应毫秒 交易所时点毫秒 耗时毫秒 盘口数据年龄毫秒", quotes),
    ]:
        p = folder / (stem + ".csv")
        assert all(len(v) == len(names.split()) for v in values)
        write(
            p, names.split(), [[round(x, 8) or 0.0 if isinstance(x, float) else x for x in r] for r in values]
        )
        files[p.name] = digest(p)
    frozen(
        folder / "confirmed.json",
        dict(plan=KEY, begin=OPEN, end=end, source=digest(Path(__file__)), inputs=proof, output=files),
    )
    print(
        "估值", utc(end), len(comparison), len(events), len(quotes), sum(v[8] == "可比" for v in comparison)
    )
    print([(v[0], v[4], v[7], v[10], v[13]) for v in comparison if v[0] in (0, 4)])


if __name__ == "__main__":
    main(int(sys.argv[1]))
