from __future__ import annotations

from dataclasses import fields, replace

import numpy as np

from .entry_filter import FlowHistory
from .feedback import require
from .holding_filter import InterestHistory
from .portfolio_rotation import combine_targets, selected_targets
from .rotation_strategy import allocated_shorts, profile, turnover


def paired_families(clock, view, positions, spot, entries, offset, method):
    preset = profile(method)
    require(
        method == 52
        and preset.tilt_before_netting
        and preset.interval == 1
        and np.all(np.diff(clock) == 3600),
        "信号设置不同",
    )
    times = clock[offset:]
    applicable = replace(entries, **{f.name: getattr(entries, f.name)[offset:] for f in fields(entries)})
    values = positions[offset:, :, 0]
    known = np.arange(times[0] - 26 * 3600, times[-1] - 3600, 3600)
    require(len(known) == len(values) == len(times) + 24, "持仓量时间未核平")
    held = selected_targets(times, applicable, InterestHistory(known, values), preset.holding)
    panel = view.panel
    b = int(np.searchsorted(panel.time, times[-1] - 3600))
    a = b - len(times) - 168
    history = FlowHistory(
        panel.time[a:b], panel.volume[a:b], panel.buy[a:b], spot[offset:, :, 0], spot[offset:, :, 1]
    )
    require(np.array_equal(history.time[-len(times) :] + 7200, times), "成交量截止不匹配")
    signal, valid = turnover(values[24:], history, view.live[b - len(times) : b], preset)
    result = {}
    for family, hourly in ((56, held.expansion), (36, held.persistent)):
        adjusted = allocated_shorts(hourly, signal, valid, preset.turnover)
        weights = combine_targets(adjusted, 6, preset.interval)
        require(
            weights.shape == hourly.shape
            and np.isfinite(weights).all()
            and (abs(weights) <= 0.25000001).all()
            and (abs(weights).sum(1) <= 1.000001).all(),
            "调权后数量错误",
        )
        result[family] = weights
    return result, held.persistent_exit, held.expansion_exit


def request_candidates(symbols, targets, warnings, terms, cap):
    require(
        len(symbols) == len(warnings) == len(targets) and len(set(symbols)) == len(symbols),
        "交易目标记录错位",
    )
    accepted = {}
    excluded = {}
    for name, weight, risk in zip(symbols, targets, warnings, strict=True):
        if name not in terms:
            excluded[name] = "合约交易参数不全"
        elif risk and weight < 0:
            excluded[name] = "急跌暂停开空"
        elif abs(weight) * cap < float(terms[name]["notional"]):
            excluded[name] = "低于候选金额要求"
        else:
            accepted[name] = weight
    return accepted, excluded
