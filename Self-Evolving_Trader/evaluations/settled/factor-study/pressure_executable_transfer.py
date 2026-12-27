from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pressure_audit import HOME
from pressure_forward_market import history
from pressure_forward_account import initial, settle_hour, funding
from pressure_forward_tilt import receipt, register, config, LEVELS

PLAN = HOME / "actual-77.json"
KEY = "f382aba36306e2ffb2177cfd09a49ad1e6c8c834deca56b4b901b266e613cad9"
T = read(PLAN)["design"]["首时"]
DATA = HOME / "partial-tape-73"
DEST = HOME / "actual-77"


def allocate(amount, alternate, permitted, budget, balanced):
    base = np.maximum(-amount, 0.0)
    desire = np.maximum(-alternate, 0.0)
    extra = np.maximum(0.0, desire - base)
    spare = np.maximum(0.0, base - desire)
    room = np.maximum(0.0, permitted / budget - base)
    supported = np.minimum(extra, room)
    assert abs(float(extra.sum() - spare.sum())) < 1.0e-8
    if extra.sum() <= 1.0e-9:
        return amount.copy(), 0.0, 0.0
    scale = supported.sum() / extra.sum() if balanced else 1.0
    result = amount - supported + spare * scale
    assert not np.any(result * amount < 0.0) and abs(result).sum() <= 1.0000001
    if balanced:
        assert abs(result.sum() - amount.sum()) < 1.0e-8
    return result, extra.sum() * budget, supported.sum() * budget


def tape(n):
    if n == 60:
        return history(T + 3600)
    files = DATA / str(n)
    assert digest(files / "tape.npy") == read(files / "proof.json")["market"]
    return np.load(files / "tape.npy", allow_pickle=False)


def run(n):
    assert n in [30, 45, 60] and digest(PLAN) == KEY
    assert all(digest(Path(f)) == v for f, v in read(PLAN)["inputs"].items())
    proof, alternatives, src, source = receipt(T, register(False), False)
    marks, records = funding(T)
    bars = tape(n)
    assert bars.shape == (n, 20, 8)
    quotes = np.column_stack(
        [
            bars[0, :, 0],
            bars[-1, :, 3],
            marks,
            source["volume"],
            source["tick"],
            np.ones(20),
            history(T)[-1, :, 3],
        ]
    )
    price = quotes[:, 0]
    result = []
    effects = []
    for lag in (180, 600):
        label = config(56, 0, lag, 0)
        plan = src["targets"][label]
        controls = initial()
        qty = np.array(src["capacities"][str(lag)])
        risk = src["safety"][str(plan["safety"])]
        regular = np.array(plan["weights"])
        base, reference = settle_hour(T, controls, plan, quotes, source, qty, risk, bars)
        for index, level in enumerate(LEVELS):
            desire = np.array(alternatives["56"][index])
            assert np.array_equal(regular[regular >= 0.0], desire[regular >= 0.0])
            for scenario in ("原始调权", "同步限制", "仅限制新增"):
                w, requested, possible = allocate(
                    regular, desire, qty[:, 0] * price, 9800.0, scenario == "同步限制"
                )
                if scenario == "原始调权":
                    w = desire
                revised = dict(plan, weights=w.tolist())
                book, table = settle_hour(T, controls, revised, quotes, source, qty, risk, bars)
                amount = table[:, 4] * price
                previous = reference[:, 4] * price
                delta = np.abs(amount) - np.abs(previous)
                net = book.cash - base.cash
                proof_net = float(np.sum(table[:, 15] - reference[:, 15]))
                assert abs(net - proof_net) < 1.0e-6
                extra = np.maximum(0.0, delta).sum()
                reduced = -np.minimum(0.0, delta).sum()
                result.append(
                    [
                        n,
                        lag,
                        level,
                        scenario,
                        requested,
                        possible,
                        abs(w - regular).sum() * 4900.0,
                        abs(amount).sum(),
                        extra,
                        reduced,
                        min(extra, reduced),
                        net,
                        book.cash - 10000.0,
                        *(np.sum(table[:, 9:15] - reference[:, 9:15], axis=0)),
                    ]
                )
                for j, k in enumerate(read(Path("evaluations/live/shared-paper/trial.json"))["symbols"]):
                    if abs(regular[j] - desire[j]) < 1.0e-9 and abs(delta[j]) < 1.0e-9:
                        continue
                    effects.append(
                        [
                            n,
                            lag,
                            level,
                            scenario,
                            k,
                            regular[j],
                            desire[j],
                            w[j],
                            qty[j, 0],
                            price[j],
                            reference[j, 3],
                            table[j, 3],
                            reference[j, 4],
                            table[j, 4],
                            table[j, 15] - reference[j, 15],
                        ]
                    )
    folder = DEST / str(n)
    folder.mkdir(exist_ok=True, parents=True)
    tables = {}
    header = "分钟 延迟 强度 模拟 "
    for label, cols, rows in [
        (
            "flow",
            "拟转移 预计可转移 目标变动一半 总名义金额 增加 减少 已转移 净增量 净收益 行情 执行时间 滑点 手续费 资金费 准备金",
            result,
        ),
        (
            "contracts",
            "合约 原始权重 设想权重 本次权重 可用卖量 开盘 初始目标 本次目标 对照成交 本次成交 增量",
            effects,
        ),
    ]:
        path = folder / (label + ".csv")
        keys = (header + cols).split()
        assert all(len(v) == len(keys) for v in rows)
        write_csv(path, keys, rows)
        tables[path.name] = digest(path)
    frozen(
        folder / "proof.json",
        dict(plan=KEY, script=digest(Path(__file__)), source=proof, settled=records, files=tables),
    )
    print(n, len(result), len(effects))


if __name__ == "__main__":
    run(int(sys.argv[1]))
