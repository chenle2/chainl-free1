from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import math

from sim.basket import utc
from sim.group_ledger import read, advance, validate_events
from sim.live_table import write
from sim.reconcile import recompute
from sim.valuation_intervals import marked_cash


ROOT = Path("evaluations/live")
T = 1798286400
INCIDENT = ROOT / f"closing-{T}"


def compare(group, tag):
    root = ROOT / "evidence" / tag
    prior = read(ROOT / "evidence/d26-11" / group / "paper.json")
    account = read(root / group / "paper.json")
    source = ROOT / "aligned" / "evidence" / tag
    manifest = read(source / "trial.json")
    stop = min(prior["next"] + 6 * 3600, account["hours"][-1]["end"])
    assert prior["next"] == T and T <= stop <= T + 21600 and source.is_dir()
    assert account["valuation_sources"][str(T)]["missed_rebalance"]
    assert account["model"] == prior["model"] and not prior["invalid"]
    all_signals = {row["boundary"]: row for row in account["forecasts"]}
    assert all_signals[T] == read(INCIDENT / "original" / group / "paper.json")["forecasts"][-1]
    assert all_signals[T]["allocation"]["scheduled"] and not all_signals[T]["allocation"]["due"]
    assert not [r for r in account["trades"] if T * 1000 <= r["ts"] < (T + 3600) * 1000]
    begin, _ = marked_cash(root, account, T)
    original_count = len(prior["trades"])
    alternative = deepcopy(prior)
    alternate_rows = []
    costs = []
    with TemporaryDirectory() as location:
        for tick in range(T, stop + 1, 3600):
            receipt = source / "events" / str(tick)
            market = read(receipt / "market.json")
            funding = read(receipt / "funding.json")
            parent = read(receipt / "decision.json")
            validate_events(manifest, parent, market, funding)
            if tick > T:
                before = read(root / "depth" / f"{tick}.json")
                market["before"] = {s: before[s] for s in manifest["symbols"]}
                current, _ = marked_cash(root, account, tick)
                hypothetical, _ = marked_cash(root, alternative, tick)
                net = math.fsum(current.values()) - math.fsum(begin.values())
                alternate = math.fsum(hypothetical.values()) - math.fsum(begin.values())
                booked = math.fsum(
                    math.fsum(e["pnl"].values()) for e in account["hours"] if T <= e["start"] < tick
                )
                assert abs(net - booked) < 1.0e-7
                trades = alternative["trades"][original_count:]
                alternate_rows.append(
                    [
                        group,
                        utc(T),
                        utc(tick),
                        (tick - T) // 3600,
                        net,
                        alternate,
                        net - alternate,
                        len(trades),
                        math.fsum(r["fee"] for r in trades),
                    ]
                )
                if tick == stop:
                    break
            signal = all_signals[tick]
            assert signal["input_end"] == tick - 3600 and signal["issued"] < tick
            spec = deepcopy(signal["allocation"])
            spec["weights"] = spec["requested"].copy()
            spec["due"] = spec["scheduled"]
            spec["restore"] = False
            assert (tick == T) == spec["due"]
            choice = dict(
                targets={group: spec},
                issued_ms=signal["issued"] * 1000,
                due=signal["due"],
                input_end=tick - 3600,
            )
            advance(alternative, Path(location), group, choice, market, funding, False)
            if tick == T:
                assert all(
                    math.isclose(alternative["mark"]["nav"][s], v, abs_tol=1.0e-7) for s, v in begin.items()
                )
        trades = alternative["trades"][original_count:]
        for row in trades:
            costs.append(
                [
                    group,
                    row["symbol"],
                    utc(row["ts"] // 1000),
                    row["quantity"],
                    row["price"],
                    row["fee"],
                    row["book_sha256"],
                ]
            )
    check = recompute(root, group)
    assert check["valid"] == check["completed"]
    return alternate_rows, costs


def main(tag):
    data = []
    orders = []
    for group in ("ridge-short", "ridge-mix"):
        samples, fills = compare(group, tag)
        data.extend(samples)
        orders.extend(fills)
        print(
            group,
            "observed and alternate",
            samples[-1][4:7] if samples else "pending",
            len(fills),
            sum(r[5] for r in fills),
        )
    write(
        INCIDENT / "rebalance-comparison.csv",
        [
            "账户",
            "开始 UTC",
            "截止 UTC",
            "自然小时",
            "保留原仓实际模拟净收益",
            "按原计划调仓的情景净收益",
            "跳过调仓的差值",
            "另行情景交易笔数",
            "另行情景手续费",
        ],
        data,
    )
    write(
        INCIDENT / "rebalance-alternative.csv",
        ["账户", "合约", "情景盘口时间 UTC", "模拟增减数量", "模拟价格", "情景手续费", "盘口摘要"],
        orders,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key")
    main(parser.parse_args().key)
