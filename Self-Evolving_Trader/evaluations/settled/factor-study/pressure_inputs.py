from __future__ import annotations
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import gc
from types import SimpleNamespace
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.basket import utc
from paired_engine import history
from route_features import history as interest
from family_review import ROOT, CASES
from matched_fills import LIMIT

BASE = ROOT / "pressure-gain/inputs"
RAW = ROOT / "strategy-routing"
RULE = ROOT / "pressure-gain/phase-01.json"
FINGERPRINT = "80949ff780b71614bf60b594600f2cdb0818f6b0e05edd7e7d9c90c4c495df96"


def export(job):
    y, o = job
    folder = BASE / f"{y}-{o}"
    folder.mkdir(exist_ok=True, parents=True)
    receipt = folder / "validated.json"
    if receipt.exists():
        meta = read(receipt)
        assert digest(Path(__file__)) == meta["program"] and meta["rule"] == FINGERPRINT
        assert all(digest(folder / key) == h for key, h in meta["files"].items())
        return folder.name, digest(receipt)
    data = history(y, o, "pressure", ("regime-half",))
    proof = RAW / f"{y}-{o}.json"
    assert data.source == digest(proof) and digest(RULE) == FINGERPRINT
    assert LIMIT["entry"] == 15 and LIMIT["participation"] == 0.05
    blocks = {}
    rows = len(data.proposal["clock"])

    def opened(title, shape, dtype=np.float64):
        output = np.lib.format.open_memmap(folder / (title + ".npy"), mode="w+", shape=shape, dtype=dtype)
        blocks[title] = output
        return output

    minute = opened("minute", (rows, 20, 25, 5))
    exit_tape = opened("exit", (12, 20, 42, 2, 2))
    hour = opened("hour", (rows, 20, 7))
    lot = opened("lot", (12, 3, 20))
    past = opened("series", (12, 1704, 20, 15))
    span = opened("spans", (12, 2), np.int64)
    for index, (a, b, v, offset, left, right) in enumerate(data.months):
        assert offset == 960
        p = v.panel
        count = right - left
        assert 0 < count <= 744 and len(p.time) == count + 960
        assert np.array_equal(p.time[958:-2] + 7200, data.proposal["clock"][left:right])
        span[index] = [left, right]
        lot[index] = np.stack((v.step, v.minimum, v.min_amount))
        tick = np.broadcast_to(p.ticks, p.close.shape)
        hour[left:right] = np.stack(
            [
                p.open[960:],
                p.close[960:],
                p.funding[960:],
                v.volume[958:-2],
                tick[960:],
                v.live[960:],
                p.close[959:-1],
            ],
            axis=2,
        )
        prior = interest(SimpleNamespace(view=v), y)
        before = np.stack(
            (p.open, p.high, p.low, p.close, p.volume, p.buy, p.funding, v.volume, v.live), axis=2
        )
        past[index] = np.nan
        past[index, : count + 960, :, :9] = before
        past[index, : count + 960, :, 9:] = prior
        book = data.quotes(utc(a)[:7])
        for j, t in enumerate(p.symbols):
            records = book.markets[t]
            assert records.opening == a
            steps = len(records.bars) // 60
            if not (
                len(records.bars) % 60 == 0
                and steps == v.live[960:, j].sum()
                and v.live[960 : 960 + steps, j].all()
            ):
                raise ValueError((utc(a), t, len(records.bars), int(v.live[960:, j].sum())))
            dest = minute[left:right, j]
            dest[:] = 0.0
            dest[:, :, 0] = 1.0
            src = dest[:steps]
            src[:, :, 0] = records.bars[:, 0].reshape(steps, 60)[:, :25]
            src[:, :, 1:3] = records.quantity.reshape(steps, 60, 2)[:, :25]
            src[:, :, 3:5] = records.value.reshape(steps, 60, 2)[:, :25]
            if steps == count:
                exit_tape[index, j, :, :, 0] = records.quantity[-42:]
                exit_tape[index, j, :, :, 1] = records.value[-42:]
            else:
                exit_tape[index, j] = 0.0
        assert np.array_equal(np.asarray(p.symbols), data.proposal["symbols"][left])
    for name, item in blocks.items():
        if name != "series":
            assert np.isfinite(item).all(), name
        item.flush()
    files = {name + ".npy": digest(folder / (name + ".npy")) for name in blocks}
    frozen(
        receipt,
        dict(
            program=digest(Path(__file__)),
            rows=rows,
            rule=FINGERPRINT,
            source=data.source,
            route=read(proof)["sha"],
            files=files,
        ),
    )
    data.quotes.cache_clear()
    gc.collect()
    return folder.name, digest(receipt)


def create(workers):
    assert 1 <= workers <= 5
    entries = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        for x in as_completed([pool.submit(export, k) for k in CASES]):
            label, value = x.result()
            entries[label] = value
            print(label, value, flush=True)
    assert len(entries) == 5
    frozen(BASE / "verified.json", dict(receipts=entries, source=digest(Path(__file__)), rule=FINGERPRINT))
    print("已保存", digest(BASE / "verified.json"))


def load_data(y, o, verify):
    folder = BASE / f"{y}-{o}"
    ref = folder / "validated.json"
    meta = read(BASE / "verified.json")
    assert meta["source"] == digest(Path(__file__)) and meta["receipts"][folder.name] == digest(ref)
    check = read(ref)
    if verify:
        assert all(digest(folder / name) == sha for name, sha in check["files"].items())
    arrays = {k[:-4]: np.load(folder / k, mmap_mode="r", allow_pickle=False) for k in check["files"]}
    path = RAW / f"{y}-{o}.npz"
    assert digest(path) == check["route"]
    with np.load(path, allow_pickle=False) as source:
        arrays.update({k: source[k] for k in source.files})
    assert arrays["clock"].size == check["rows"]
    return SimpleNamespace(**arrays)


if __name__ == "__main__":
    create(int(sys.argv[1]))
