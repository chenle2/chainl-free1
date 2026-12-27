from __future__ import annotations
from pathlib import Path
from itertools import combinations
import math, sys, json, csv
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.reconcile import recompute
from sim.attribution import midpoint
from sim.rate_audit import write_csv
from sim.basket import timestamp, utc

L = Path("evaluations/live")
EXTRA = L / "studies-next"


def assess(boundary):
    records = {}
    matched = {}
    prior = {}
    actions = {}
    first = timestamp("2026-12-26T15:00:00Z")
    groups = ["disparity", "participation"]
    snapshots = []
    amounts = []
    pairs = []
    for tag in groups:
        path = L / tag
        names = list(read(path / "trial.json")["versions"])
        for name in names:
            r = recompute(path, name)
            assert not r["invalid"]
            state = read(path / name / "paper.json")
            symbols = sorted(state["positions"])
            entry = read(path / "trial.json")
            assert (
                entry["start"] <= first and entry["end"] >= boundary and state["hours"][-1]["end"] >= boundary
            )
            trial = [v for v in state["hours"] if first <= v["start"] < boundary]
            assert len(trial) == (boundary - first) // 3600
            label = tag + "." + name
            value = {s: math.fsum(x["pnl"][s] for x in trial) for s in symbols}
            order = state["trades"]
            assert math.isclose(
                math.fsum(value.values()),
                math.fsum(
                    r["hourly_net"][(first - state["first"]) // 3600 : (boundary - state["first"]) // 3600]
                ),
                abs_tol=1.0e-6,
            )
            snapshots.append(
                [
                    label,
                    utc(first),
                    utc(boundary),
                    len(trial),
                    sum(x["ts"] // 1000 < boundary for x in order),
                    math.fsum(value.values()),
                    max(value, key=value.get),
                    max(value.values()),
                    min(value, key=value.get),
                    min(value.values()),
                ]
            )
            amounts.extend([label, s, value[s]] for s in symbols)
            matched[label] = value
            prior[label] = {
                s: math.fsum(x["quantity"] for x in order if x["symbol"] == s and x["ts"] < first * 1000)
                for s in symbols
            }
            actions[label] = {
                s: [
                    (x["quantity"], x["price"], x["fee"])
                    for x in order
                    if x["symbol"] == s and first * 1000 <= x["ts"] < boundary * 1000
                ]
                for s in symbols
            }
            corridor = []
            for t in range(first, boundary, 3600):
                origin = read(path / "events" / str(t) / "market.json")["before"]
                shares = {
                    s: math.fsum(
                        x["quantity"] for x in order if x["symbol"] == s and x["ts"] < (t + 3600) * 1000
                    )
                    for s in symbols
                }
                corridor.append({s: q * midpoint(origin[s]) for s, q in shares.items() if abs(q) > 1.0e-8})
            records[label] = corridor
    for one, two in combinations(records, 2):
        gross = 0.0
        common = 0.0
        constant = 0
        changed = set()
        count = set()
        for left, right in zip(records[one], records[two], strict=True):
            base = set(left) | set(right)
            count.update(base)
            constant += int(left == right)
            for s in sorted(base):
                a, b = left.get(s, 0.0), right.get(s, 0.0)
                if abs(a - b) > 1.0e-6:
                    changed.add(s)
                if a * b > 0:
                    common += min(abs(a), abs(b))
                gross += max(abs(a), abs(b))
        changed.update(
            s
            for s in set(prior[one]) | set(prior[two])
            if prior[one].get(s) != prior[two].get(s) or actions[one].get(s) != actions[two].get(s)
        )
        others = sorted(count - changed)
        assert all(math.isclose(matched[one][s], matched[two][s], abs_tol=1.0e-6) for s in others)
        same = math.fsum(matched[one][s] for s in others)
        delta = math.fsum(matched[one][s] - matched[two][s] for s in sorted(changed))
        assert (
            abs(same + math.fsum(matched[one][s] for s in changed) - math.fsum(matched[one].values()))
            < 1.0e-6
        )
        assert abs(delta - (math.fsum(matched[one].values()) - math.fsum(matched[two].values()))) < 1.0e-6
        pairs.append(
            [
                one,
                two,
                len(records[one]),
                constant,
                len(count),
                len(others),
                ",".join(sorted(changed)),
                common / gross if gross else 1.0,
                same,
                delta,
            ]
        )
    for z in snapshots:
        print(z[0], round(z[5], 4), z[6], round(z[7], 4), z[8], round(z[9], 4))
    print([q[3:] for q in pairs if q[0].startswith("disparity") and q[1].startswith("disparity")])
    tag = f"shared-exposure-{boundary}"
    files = {}
    for suffix, names, rows in [
        (
            "summary",
            [
                "账户",
                "起点",
                "截止",
                "小时",
                "截至区间末累计成交",
                "净收益",
                "首位合约",
                "正贡献最高",
                "负贡献合约",
                "负贡献最低",
            ],
            snapshots,
        ),
        ("assets", ["账户", "合约", "净收益"], amounts),
        (
            "pairs",
            [
                "账户甲",
                "账户乙",
                "小时",
                "持仓数量完全相同小时",
                "涉及合约",
                "期初持仓与区间交易均相同的合约数",
                "不同合约",
                "同向重合名义占比",
                "相同仓位贡献",
                "净收益差额",
            ],
            pairs,
        ),
    ]:
        dest = EXTRA / f"{tag}-{suffix}.csv"
        write_csv(dest, names, rows)
        files[dest.name] = digest(dest)
    frozen(EXTRA / f"{tag}.json", dict(entries=len(snapshots), from_time=first, until=boundary, files=files))


if __name__ == "__main__":
    assess(int(sys.argv[1]))
