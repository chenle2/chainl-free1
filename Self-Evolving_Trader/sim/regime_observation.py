from __future__ import annotations

import csv
import hashlib
from pathlib import Path
import time

import numpy as np

from .basket import load_panel, utc
from .group_ledger import frozen, read
from .market_state import describe, signals


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extras(folder: Path, panel, when):
    auxiliary = np.full((*panel.close.shape, 4), np.nan)
    if folder is None:
        return auxiliary, None
    identity = folder / "issued.json"
    issued = read(identity)
    path = folder / "factors.csv"
    if (
        issued["time"] != when
        or issued["issued_ms"] >= when * 1000
        or issued["sha256"][path.name] != digest(path)
    ):
        raise ValueError("持仓观测时间或文件摘要不一致")
    with path.open(encoding="utf-8-sig") as file:
        table = {row[2]: row for row in list(csv.reader(file))[1:]}
    if set(table) != set(panel.symbols):
        raise ValueError("持仓观测与市场的合约不同")
    for j, name in enumerate(panel.symbols):
        row = table[name]
        if (
            row[0] != utc(when)
            or row[1] != utc(when - 3600)
            or abs(float(row[3]) - panel.close[-1, j]) > 1.0e-8
        ):
            raise ValueError("持仓数据与决策截止价不一致")
        if issued["sha256"][name + ".json"] != digest(folder / (name + ".json")):
            raise ValueError("持仓原始记录改变")
        large, global_ratio = np.log([float(row[9]), float(row[10])])
        auxiliary[-1, j] = [float(row[7]), float(row[6]), global_ratio, large - global_ratio]
    return np.clip(auxiliary, [-500.0, -100.0, -4.0, -4.0], [500.0, 200.0, 4.0, 4.0]), digest(identity)


def snapshot(panel, aux, proof):
    items = [
        panel.time,
        panel.open,
        panel.high,
        panel.low,
        panel.close,
        panel.volume,
        panel.buy,
        panel.funding,
    ]
    checksum = hashlib.sha256()
    for array in items:
        checksum.update(array.astype("<f8").tobytes())
    context = signals(panel, aux)
    slot = len(panel.time) - 1
    areas = describe(context, slot)
    return dict(
        **areas,
        slot=int(context.regime[slot]),
        symbols=list(panel.symbols),
        source=checksum.hexdigest(),
        supplementary=proof,
        factors=dict(zip(context.labels, context.matrix[slot].tolist())),
        close=panel.close[-1].tolist(),
        relative=context.relative[slot].tolist(),
        risk=context.risk[slot].tolist(),
        imbalance=context.imbalance[slot].tolist(),
        activity=context.activity[slot].tolist(),
        funding_by_symbol=context.funding[slot].tolist(),
        metrics=[[float(x) if np.isfinite(x) else None for x in row] for row in aux[slot]],
    )


def current(root, when, pool, observation, lookback):
    if when % 3600 or lookback < 193:
        raise ValueError("整点或预热区间无效")
    cutoff = when - 3600
    p = load_panel(root, "1h", cutoff - 3600 * lookback, cutoff, universe=pool)
    if int(p.time[-1]) + 3600 != cutoff or len(p.symbols) != 20:
        raise ValueError("整点市场输入不完整")
    raw, identity = extras(observation, p, when)
    return snapshot(p, raw, identity)


def capture(root, when, folder, observation, lookback):
    target = folder / (str(when) + ".json")
    if target.exists():
        result = read(target)
        if result["boundary"] != when or not (when - 3600) * 1000 < result["issued_ms"] < when * 1000:
            raise ValueError("已存决策时间无效")
        return result
    start = time.time_ns() // 1000000
    if not (when - 3600) * 1000 < start < when * 1000:
        raise ValueError("市场状态只能在决策窗口内留存")
    primary = read(root / "synchronized" / "trial.json")["symbols"]
    older = read(root / "hour-v1" / "model.json")["spec"]["symbols"]
    running = dict(
        liquid=current(root, when, primary, observation, lookback),
        price=current(root, when, older, None, lookback),
    )
    stamp = time.time_ns() // 1000000
    if stamp >= when * 1000:
        raise ValueError("当前策略时点已过")
    result = dict(boundary=when, issued_ms=stamp, started_ms=start, universes=running)
    frozen(target, result)
    return result
