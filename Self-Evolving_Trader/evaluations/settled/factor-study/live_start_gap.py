from pathlib import Path
import sys
import math
from sim.group_ledger import read, frozen, verify
from sim.regime_observation import digest
from sim.attribution import account
from sim.basket import utc
from sim.paper import closing_books
from sim.live_table import write

LIVE = Path("evaluations/live")
FRESH = LIVE / "forward"
MODELS = ("equal-long", "equal-short", "ridge-short", "growth-short", "rate-short", "cycle-momentum", "rate")


def assess(key, expected):
    origin = LIVE / "evidence" / key
    definition = read(FRESH / "trial.json")
    first = definition["start"]
    stop = expected
    n = (stop - first) // 3600
    assert 1 <= n <= 12 and verify(FRESH)["through"] >= stop
    inputs = {}
    outputs = []
    coins = []
    times = []
    for t in range(first, stop + 1, 3600):
        left = closing_books(origin, t)
        right = closing_books(FRESH, t)
        count = sum(left[s] == right[s] for s in definition["symbols"] if s in left)
        times.append([utc(t), len(left), len(right), count])
    for uid in MODELS:
        assets = []
        accounts = []
        for parent in [origin, FRESH]:
            path = parent / uid
            state = read(path / "paper.json")
            model = read(path / "model.json")
            assert state["model"] == digest(path / "model.json")
            assert all(r["end"] <= stop or parent == FRESH for r in state["hours"])
            base, final = closing_books(parent, first), closing_books(parent, stop)
            positions, ledger = account(path, state, first, stop, base, final)
            assert ledger.missing == 0
            settled = [x for x in state["hours"] if x["start"] >= first and x["end"] <= stop]
            assert len(settled) == n and not any(r["invalid"] for r in settled)
            assert abs(math.fsum(math.fsum(r["pnl"].values()) for r in settled) - ledger.net) < 1.0e-6
            if parent == origin:
                baseline = model
            else:
                assert baseline == model
            assets.append(positions)
            accounts.append(ledger)
            if parent == origin:
                inputs[str(path / "paper.json")] = digest(path / "paper.json")
            else:
                seal = FRESH / f"audits/{stop}.json"
                inputs[str(seal)] = digest(seal)
        old, new = accounts
        delta = new.net - old.net
        gross = new.price_pnl + new.spread - old.price_pnl - old.spread
        fees = old.fee - new.fee
        costs = old.spread - new.spread
        funding = old.funding - new.funding
        exit_cost = old.reserve - new.reserve
        assert abs(gross + fees + costs + funding + exit_cost - delta) < 1.0e-6
        diff = {s: assets[1][s].net - assets[0][s].net for s in definition["symbols"]}
        high = max(diff, key=diff.get)
        low = min(diff, key=diff.get)
        assert abs(math.fsum(diff.values()) - delta) < 1.0e-6
        outputs.append(
            [
                uid,
                n,
                old.net,
                new.net,
                delta,
                old.count,
                new.count,
                gross,
                fees,
                costs,
                funding,
                exit_cost,
                high,
                diff[high],
                low,
                diff[low],
            ]
        )
        for s, v in diff.items():
            coins.append([uid, s, assets[0][s].net, assets[1][s].net, v])
    d = LIVE / "daily-audits" / ("matched-" + key)
    d.mkdir(exist_ok=True)
    files = {}
    for file, header, items in [
        (
            "relative",
            "账户 小时 原持仓净收益 新起点净收益 新减原 原成交数 新成交数 中间价损益差 手续费影响 价差滑点影响 资金费影响 平仓成本影响 最高贡献合约 最高差值 最低贡献合约 最低差值",
            outputs,
        ),
        ("coins", "账户 合约 原持仓净收益 新起点净收益 新减原", coins),
        ("times", "时间 此前盘口数 同起点盘口数 完全相同盘口数", times),
    ]:
        dst = d / (file + ".csv")
        assert all(len(r) == len(header.split()) for r in items)
        write(dst, header.split(), items)
        files[dst.name] = digest(dst)
    frozen(
        d / "source.json",
        dict(through=stop, hours=n, source=inputs, files=files, first=first, script=digest(Path(__file__))),
    )
    print(times[-1], len(outputs), len(coins))
    for r in outputs[1:3]:
        print(r[0], [round(v, 3) for v in r[2:12]])


if __name__ == "__main__":
    assess(sys.argv[1], int(sys.argv[2]))
