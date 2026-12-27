from __future__ import annotations
import sys
import numpy as np
from pressure_short import short_month, exact
from pressure_batch import experiment
from sim.position_signals import standardized

KEY = "c813bc0dd103409d6955789962f6733f36e1906896fe63d54ad8008a2eded1c9"
FACTOR = [
    "趋势六小时",
    "趋势二十四小时",
    "趋势三日",
    "趋势七日",
    "趋势十四日",
    "趋势二十八日",
    "历史资金费三日",
    "历史资金费十四日",
    "成交量比率",
    "主动买入六小时",
    "主动买入一日",
    "持仓量变化一日",
    "持仓量变化三日",
    "大户持仓差异",
    "散户多空比",
    "大户持仓与人数差",
    "持仓份额日变化",
    "波动率三日",
    "成交额三日",
    "距离周内高位",
    "量价一致性",
    "趋势与资金费",
]


def signals(values, count):
    assert len(values) >= count + 958
    use = values[: count + 958]
    when = np.arange(958, count + 958)
    close = np.log(use[:, :, 3])
    vol = use[:, :, 4]
    buy = use[:, :, 5]
    flow = use[:, :, 6] / use[:, :, 0]
    valid = use[:, :, 8] == 1
    metric = use[:, :, 9:]
    oi, _, large, positions, retail, _ = np.moveaxis(metric, 2, 0)
    live = valid[when] & valid[when - 672]

    def amount(x, k):
        table = np.cumsum(x, axis=0)
        return table[when] - table[when - k]

    def change(x, k):
        return x[when] - x[when - k]

    def standard(raw):
        return np.clip(standardized(np.where(live, raw, np.nan)), -2.0, 2.0)

    def flow_share(k):
        return 2.0 * amount(buy, k) / np.maximum(amount(vol, k), 1.0e-11) - 1.0

    ret = np.diff(close, axis=0, prepend=close[:1])
    risk = np.sqrt(np.maximum(1.0e-8, amount(ret**2, 144) / 144))
    returns = [standard(change(close, h) / (risk * np.sqrt(h))) for h in (6, 24, 72, 168, 336, 672)]
    charge = [standard(-amount(flow, h)) for h in (72, 336)]
    usd = use[:, :, 3] * vol
    ratio = np.log((amount(usd, 24) + 1.0) / (amount(usd, 168) / 7.0 + 1.0))
    top = np.lib.stride_tricks.sliding_window_view(close, 168, axis=0)[when - 167].max(2)
    out = [
        *returns,
        *charge,
        standard(ratio),
        standard(flow_share(6)),
        standard(flow_share(24)),
        standard(change(oi, 24)),
        standard(change(oi, 72)),
        standard(positions[when] - retail[when]),
        standard(retail[when]),
        standard(positions[when] - large[when]),
        standard(change(positions, 24)),
        standard(np.sqrt(np.maximum(0.0, amount(ret**2, 72) / 72))),
        standard(np.log(1.0 + amount(usd, 72))),
        standard((close[when] - top) / risk),
        standard(change(close, 24) / risk * np.maximum(ratio, 0.0)),
        standard(returns[4] + 0.35 * charge[-1]),
    ]
    assert len(out) == len(FACTOR) and np.isfinite(out).all()
    return np.stack(out)


def tilt(w, z, gain):
    long = np.maximum(w, 0.0)
    short = np.maximum(-w, 0.0)
    centered = np.exp(gain * z)
    positive = exact(long * centered, long.sum(1, keepdims=True), long)
    negative = exact(short / centered, short.sum(1, keepdims=True), short)
    out = positive - negative
    np.testing.assert_allclose(abs(out).sum(1), abs(w).sum(1), rtol=0, atol=1.0e-8)
    assert (out * w >= 0).all()
    return out


def propose(data):
    calls = []
    for t, (a, b) in enumerate(data.spans):
        weights = short_month(data.targets[a:b, 0])
        target = weights[15]
        arms = [weights[0], target, weights[12], weights[1]]
        prices = data.series[t]
        factors = signals(prices, b - a)
        shortened = signals(prices[: 958 + 151], 151)
        np.testing.assert_allclose(factors[:, :151], shortened, rtol=0, atol=1.0e-10)
        for z in factors:
            arms.extend([tilt(target, z, amount) for amount in (0.5, -0.5)])
        calls.append(np.stack(arms))
    return np.concatenate(calls, axis=1)


if __name__ == "__main__":
    experiment("factors-03", __file__, KEY, propose, None, {0: 0, 3: 6}, int(sys.argv[1]))
