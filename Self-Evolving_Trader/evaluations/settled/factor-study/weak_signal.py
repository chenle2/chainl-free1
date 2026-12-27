from repair_conditions import repaired
from sim.basket import timestamp, utc
from sim.rate_fit import sample, month_edges
from sim.cycle_study import history
from sim.directional import hold
from sim.net_rate import factors
from sim.portfolio_policy import bear_portfolio
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from minute_table import OUT, POOLS
from without_lab import ALL
from assemble import ROOT
import numpy as np


def main():
    policies = {name: read(ROOT / "models" / name / "model.json")["market_cycle"] for name in ALL}
    policy = policies[ALL[0]]
    altered = dict(policy, entry_confirmation=True)
    assert all(p == (altered if k.startswith("confirm-") else policy) for k, p in policies.items())
    assert (
        policy["days"] == 200 and policy["loss"] == 0.15 and policy["check"] == 72 and policy["stride"] == 6
    )
    rows = []
    for tag, roots in [("原行情", POOLS), ("修订", repaired(False))]:
        for year in range(2024, 2027):
            start = timestamp(f"{year}-01-01")
            end = min(timestamp(f"{year + 1}-01-01"), timestamp("2026-12-25"))
            btc, grid = history(roots, start, end)
            for lo, hi in month_edges(start, end):
                view, i = sample(roots[year], "20", lo, hi)
                p = view.panel
                query = p.time - policy["days"] * 86400
                idx = grid.searchsorted(query)
                assert np.array_equal(grid[idx], query)
                price = p.close[:, p.symbols.index("BTCUSDT")]
                bias = price / btc[idx] - 1
                fall = price < btc[idx] * (1 - policy["loss"])
                feat = factors(p)
                base = bear_portfolio(feat, policy)
                alt = bear_portfolio(feat, altered)
                for phase in range(6):
                    first = i + phase
                    ks = np.arange(first, len(p.time), 6) - 2
                    checks = np.arange(first, len(p.time), 72) - 2
                    selected = hold(fall, first, 1, 72)[ks]
                    candidate = alt.select(first, 1)
                    changed = np.any(base[ks] != candidate[ks], axis=1)
                    rows.append(
                        [
                            tag,
                            utc(lo)[:7],
                            phase,
                            len(checks),
                            bias[checks].min(),
                            int(fall[checks].sum()),
                            len(ks),
                            int(selected.sum()),
                            int(changed.sum()),
                            int((changed & selected).sum()),
                        ]
                    )
            current = [r for r in rows if r[0] == tag and r[1][:4] == str(year)]
            print(
                tag,
                year,
                min(r[4] for r in current),
                [sum(r[j] for r in current) for j in [3, 5, 6, 7, 8, 9]],
                flush=True,
            )
    write_csv(
        OUT / "trigger.csv",
        [
            "资料",
            "月",
            "启动",
            "考察数",
            "与200日前相比的最低收益",
            "触发数",
            "调仓数",
            "进入弱势分支",
            "空头名单不同",
            "弱势分支名单不同",
        ],
        rows,
    )
    frozen(
        OUT / "trigger.json",
        dict(rule=policy, recovered=digest(OUT / "repaired.json"), proof=digest(OUT / "trigger.csv")),
    )


if __name__ == "__main__":
    main()
