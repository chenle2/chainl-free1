from __future__ import annotations
import numpy as np
from sim.basket import timestamp
from sim.rate_fit import sample
from minute_cash_2022 import delivery, Movements, assess
from normalized_2022 import FIXED, settlement, prices
from loss_engine import tracked
from paired_engine import config
from reserved_factors import Windowed


def main():
    values = settlement()
    for date, end in (("2022-01-01", "2022-02-01"), ("2022-05-01", "2022-06-01")):
        start = timestamp(date)
        stop = timestamp(end)
        original, n = sample(FIXED, "20", start, stop)
        for uid, sign, tier, lag in (("equal-long", 1, "regular", 0), ("equal-short", -1, "pressure", 600)):
            model = config(uid, tier)
            entry = model["scenario"]["costs"]
            signal = np.full_like(original.panel.close, sign / 20.0)
            active = np.arange(len(signal) - n) % 6 == 2
            for price in values[:1] if date[5:7] == "01" else (values[0], values[-1]):
                v = delivery(original, price)
                data = Movements(lag, entry)
                data.start(v, start, stop)
                ledger, trades, coins, held, net = tracked(
                    v, model, start, stop, signal, active, data, 2, 10000.0
                )
                stats = assess(v, 10000.0, data, ledger, held, price)
                old = Windowed(lag, entry, prices)
                old.ends = data.ends
                a, b, c, d, e = tracked(v, model, start, stop, signal, active, old, 2, 10000.0)
                np.testing.assert_allclose(net, e, atol=1.0e-6, rtol=0)
                np.testing.assert_allclose(held, d, atol=1.0e-7, rtol=0)
                assert len(trades) == len(b) == len(old.records) == len(data.records)
                assert a == ledger and b == trades and c == coins
                assert data.records == old.records and data.tally == old.tally
                print(
                    date,
                    uid,
                    price,
                    len(trades),
                    len(data.delivered),
                    stats[-2],
                    stats[-1],
                    stats[5],
                    flush=True,
                )


if __name__ == "__main__":
    main()
