from __future__ import annotations
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from pace_study import early_prices, restored
from pressure_inputs import load_data
from pressure_audit import HOME, CASES
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.basket import utc

KEY = "f96130561a9ed032518f2ed9a88f63f7659794664502340c6e8bdaff4a2f16b3"
PLAN = HOME / "profit-35.json"
DIR = HOME / "profit-35"
OUTPUT = DIR / "minute"


def create(key):
    y, o = key
    data = load_data(y, o, True)
    provider = early_prices if y == 2023 else restored
    file = OUTPUT / f"{y}-{o}.npy"
    feeds = np.lib.format.open_memmap(file, mode="w+", dtype="float64", shape=(len(data.clock), 60, 20, 5))
    for a, b in data.spans:
        record = provider(utc(data.clock[a])[:7])
        for k, name in enumerate(data.symbols[a]):
            book = record.markets[name]
            assert book.opening == data.clock[a] and len(book.bars) % 60 == 0
            kept = len(book.bars) // 60
            feeds[a:b, :, k, 0] = data.hour[a:b, k, 1, None]
            feeds[a:b, :, k, 1:] = 0.0
            feeds[a : a + kept, :, k, 0] = book.bars[:, 3].reshape(-1, 60)
            feeds[a : a + kept, :, k, 1:3] = book.quantity.reshape(-1, 60, 2)
            feeds[a : a + kept, :, k, 3:] = book.value.reshape(-1, 60, 2)
        np.testing.assert_array_equal(
            np.transpose(feeds[a:b, :25, :, 1:], (0, 2, 1, 3)), data.minute[a:b, :, :, 1:]
        )
    assert np.isfinite(feeds).all() and feeds[:, :, :, 0].min() > 0
    feeds.flush()
    return file.name, digest(file)


def main():
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=5, mp_context=get_context("fork")) as pool:
        values = dict(pool.map(create, CASES))
    frozen(OUTPUT / "register.json", dict(source=digest(Path(__file__)), plan=KEY, files=values))
    print("分钟级方向成交记录", len(values), sum((OUTPUT / v).stat().st_size for v in values))


if __name__ == "__main__":
    main()
