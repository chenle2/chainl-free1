from __future__ import annotations
from pathlib import Path
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
import sys
import math
import numpy as np
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from sim.regime_observation import digest
from cash_replay_2022 import config, one, calendar, HEADER, SPLIT, settlement, verify, HOME, Shortfall

KEY = "4eeca8bd522932eb0a759e0be03a09f6c5afdfb94539390ad56870a75c358788"
INPUT = HOME.parent / "sizing-early.json"
OUT = HOME / "sizing"
LABEL = "策略 启动 情景 延迟 资金上限"


def run(args):
    uid, phase, limits, price = args
    original = calendar(uid, phase)
    records = []
    balances = []
    exits = []
    issues = []
    for tier, delays in SPLIT.items():
        cfg = config(uid, tier)
        assert not cfg["reinvest"] and cfg["capital"] == 10000
        for lag in delays:
            for ceiling in limits:
                prefix = [uid, phase, tier, lag, ceiling]
                try:
                    net, metrics, months, tokens, orders, messages = one(
                        original, dict(cfg, capital=ceiling), lag, price, phase
                    )
                except Shortfall as err:
                    issues.append([*prefix, str(err)])
                    continue
                assert (
                    abs(metrics[1] - math.fsum(tokens.values())) < 1.0e-6
                    and len(months) == 12
                    and len(messages) == metrics[11] + metrics[12]
                )
                records.append([*prefix, *metrics])
                balances.append(net)
                exits.extend([*prefix, *v] for v in orders)
    print(uid, phase, len(records), len(issues), flush=True)
    return records, balances, exits, issues


def main(n):
    assert digest(INPUT) == KEY and 1 <= n <= 6
    spec = read(INPUT)
    assert all(digest(Path(f)) == v for f, v in spec["sources"].items())
    certificate = verify()
    design = spec["design"]
    quote = settlement()[0]
    jobs = [(name, phase, design["amounts"], quote) for name in design["models"] for phase in range(6)]
    OUT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("spawn")) as executor:
        data = list(executor.map(run, jobs))
    entries, path, orders, issues = [[r for batch in data for r in batch[j]] for j in range(4)]
    assert len(entries) + len(issues) == 300
    files = {}
    for name, header, rows in [
        ("accounts", HEADER, entries),
        ("closed", "终止时间 合约 持仓 价格 费用", orders),
        ("failed", "原因", issues),
    ]:
        f = OUT / (name + ".csv")
        labels = (LABEL + " " + header).split()
        assert all(len(r) == len(labels) for r in rows)
        write_csv(f, labels, rows)
        files[f.name] = digest(f)
    series = OUT / "roll.npz"
    vals = np.stack(path)
    if series.exists():
        with np.load(series, allow_pickle=False) as prior:
            np.testing.assert_allclose(prior["net"], vals, atol=1e-8, rtol=0)
    else:
        np.savez_compressed(series, net=vals)
    files[series.name] = digest(series)
    frozen(
        OUT / "registry.json",
        dict(
            plan=KEY,
            registry=certificate,
            price=quote,
            code=digest(Path(__file__)),
            paths=len(entries),
            failed=len(issues),
            files=files,
        ),
    )
    print("完成", len(entries), len(issues), len(orders))


if __name__ == "__main__":
    main(int(sys.argv[1]))
