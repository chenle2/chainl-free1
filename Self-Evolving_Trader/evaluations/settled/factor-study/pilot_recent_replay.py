from __future__ import annotations
from pathlib import Path
import time
import sys
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from pilot_recent_mark import ROOT, PLAN, KEY, SPEC, BEGIN, STOP, NAMES
from pilot_recent_history import market, bundle
from pilot_capped import settings, SPEC as RULES
from pressure_recent_replay import allocation
from pilot_open_engine import run


def main(state):
    now = time.time()
    source = read(ROOT / "source.json")
    assert (
        source["plan"] == KEY == digest(PLAN)
        and source["file"] == digest(ROOT / "reference.npz")
        and source["differences"] == 0
    )
    assert all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items())
    full, blocked, closed, evidence, data = bundle(state, STOP)
    frames, lot, risk, bars = market(data, STOP)
    n = len(frames)
    assert n == 74 and len(full) == 75
    warm = full
    with np.load(ROOT / "reference.npz", allow_pickle=False) as z:
        fees = z["fees"]
        assert list(z["names"]) == list(NAMES)
        marks = z["marks"]
    frames[:, :, 2] = fees
    reference = np.ascontiguousarray(bars[:, :, :, 3:])
    time_axis = BEGIN + np.arange(n) * 3600
    results = []
    orders = []
    hourly = []
    individual = []
    for first in (0, 24, 48):
        for kind in (0, 1):
            if kind == 1 and not first:
                continue
            targets = warm[first:n] if kind else allocation(data, 52, first, n)[0]
            current = time_axis[first:]
            span = np.full((12, 2), len(current), dtype=np.int64)
            span[0, 0] = 0
            lots = np.broadcast_to(lot, (12, 3, 20)).copy()
            ranking = np.broadcast_to(np.argsort(NAMES), (12, 20)).copy()
            for option in SPEC["策略"]:
                amount = RULES["参数"][option][0]
                for minute in SPEC["成交偏移"]:
                    for level in (0, 1):
                        config = settings((option, amount, minute, level, 1))
                        code, _, last, net, acc, nav, stats, rows = run(
                            current,
                            span,
                            lots,
                            frames[first:],
                            reference[first:],
                            marks[first:],
                            targets,
                            risk[first:],
                            np.isfinite(targets),
                            ranking,
                            config,
                            80.0,
                            -1,
                            80.0,
                            False,
                            True,
                            False,
                        )
                        assert code == 0 and abs(80.0 + net.sum() - last) < 1.0e-6
                        keys = [option, amount, first, kind, minute, level]
                        for stop in (69, n):
                            count = stop - first
                            book = acc[count - 1, 1]
                            assert abs(book - 80.0 - net[:count].sum()) < 1.0e-7
                            curve = np.r_[80.0, nav[: count * 60]]
                            results.append(
                                [
                                    *keys,
                                    count,
                                    book,
                                    book - 80.0,
                                    (book - 80.0) / count,
                                    100.0 * np.nanmax(1.0 - curve / np.fmax.accumulate(curve)),
                                    acc[:count, 2].sum(),
                                    acc[:count, 3].sum(),
                                    acc[:count, 7].sum(),
                                    acc[:count, 8].max(),
                                    acc[:count, 9].max(),
                                    np.sum(acc[:count, 10]) / 60.0,
                                    np.sum(acc[:count, 11]) / 60.0,
                                    int(np.isnan(curve).sum()),
                                ]
                            )
                            for j, name in enumerate(NAMES):
                                individual.append([*keys, count, name, net[:count, j].sum()])
                        for t, row in enumerate(acc):
                            hourly.append(
                                [
                                    *keys,
                                    int(current[t]),
                                    row[0],
                                    row[1],
                                    row[1] - row[0],
                                    row[2],
                                    row[3],
                                    row[12],
                                ]
                            )
                        for item in rows:
                            orders.append([*keys, int(item[0]), NAMES[int(item[1])], *item[2:]])
    prefix = "方式 预算 偏移 热启动 进场分钟 高费用 "
    trades = (
        prefix
        + "时刻 合约 类型 数量 价格 费用 原价或止损 触发或止盈 实现金额 开仓时刻 触发时刻 余额 同方向量 锁定 前仓或限价"
    )
    files = {}
    weights = [[int(BEGIN + i * 3600), *v] for i, v in enumerate(warm)]
    for tag, labels, rows in [
        ("signals", "整点 " + " ".join(NAMES), weights),
        (
            "profiles",
            prefix
            + "小时 期末 净收益 每小时 回撤 手续费 资金费 建仓 最高敞口 最大日损 停止小时 持仓小时 缺失分钟",
            results,
        ),
        ("trades", trades, orders),
        ("hourly", prefix + "时间 期初 期末 净额 手续费 资金费 持仓", hourly),
        ("positions", prefix + "小时 合约 净额", individual),
    ]:
        file = ROOT / (tag + ".csv")
        assert all(len(r) == len(labels.split()) for r in rows), tag
        write_csv(file, labels.split(), rows)
        files[file.name] = digest(file)
    saved = ROOT / "context.npz"
    if not saved.exists():
        np.savez_compressed(
            saved, hour=frames, lot=lot, risk=risk, bars=bars, weights=full, blocked=blocked, exits=closed
        )
    files[saved.name] = digest(saved)
    code = {
        name: digest(Path(__file__).with_name(name))
        for name in (
            "pilot_recent_mark.py",
            "pilot_open_engine.py",
            "pilot_recent_history.py",
            "pilot_recent_replay.py",
        )
    }
    frozen(
        ROOT / "proof.json",
        dict(
            programs=code,
            files=files,
            plan=KEY,
            received=digest(ROOT / "source.json"),
            observations=evidence,
            elapsed=time.time() - now,
        ),
    )
    print("核对", len(results), len(orders), len(hourly), time.time() - now)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
