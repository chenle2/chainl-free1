from pathlib import Path
import numpy as np
import pandas as pd
from sim.basket import timestamp, utc
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from checking_tape_2022 import AUDIT, EVIDENCE, settings, FIELDS
from integrity_2022 import month_data, active, source, equal
from missing_2022 import decode
from luna_settlement import FOLDER, EVENT, SYMBOL, PLAN


def main():
    key = utc(EVENT)[:10]
    midnight = timestamp(key)
    minutes = (EVENT - midnight) // 60
    plan = FOLDER / "record.json"
    evidence = read(plan)
    assert evidence["scoped"] == PLAN and evidence["time"] == EVENT
    p = AUDIT / f"{key}-{SYMBOL}.npy"
    record = read(p.with_suffix(".json"))
    original = EVIDENCE / f"{SYMBOL}-trades-{key}.zip"
    assert digest(original) == record["source"] and digest(p) == record["rows"]
    job = next(row for row in active(2022) if row[0] == SYMBOL and row[2] == EVENT)
    monthly, _, receipt = month_data(job)
    minute = monthly[-minutes:]
    file, _ = source(job)
    data = decode(file)
    part = data[(data.open_time >= 1000 * midnight) & (data.open_time < 1000 * EVENT)]
    raw = np.load(p, allow_pickle=False)
    counts = np.asarray(record["counts"])
    assert np.array_equal(counts[:minutes], part["count"].to_numpy())
    assert equal(raw[:minutes], minute).all()
    assert minute[-1, 3] == evidence["archives"]["klines-1m"]["last"]
    post = []
    with pd.read_csv(original, **settings(original, FIELDS), chunksize=180000) as batches:
        for frame in batches:
            extra = frame.loc[frame.time >= EVENT * 1000, ["time", "price", "qty", "is_buyer_maker"]]
            if not extra.empty:
                post.append(extra.copy())
    remainder = pd.concat(post, ignore_index=True)
    assert len(remainder) == record["after"] == sum(counts[minutes:])
    bucket = (
        remainder.groupby("price")
        .agg(n=("price", "size"), quantity=("qty", "sum"), start=("time", "min"), end=("time", "max"))
        .sort_values("n", ascending=False)
    )
    prices = [
        [float(r.Index), int(r.n), float(r.quantity), int(r.start), int(r.end)] for r in bucket.itertuples()
    ]
    print(
        "截止前",
        int(counts[:minutes].sum()),
        "分钟",
        minutes,
        "截止后",
        len(remainder),
        "价位",
        len(prices),
        flush=True,
    )
    print(prices[:3])
    print("最后交易分钟", minute[-1].tolist())
    mark = dict(
        inputs={
            str(p): digest(p),
            str(original): record["source"],
            str(file): receipt,
            str(plan): digest(plan),
            str(p.with_suffix(".json")): digest(p.with_suffix(".json")),
        },
        deadline=EVENT,
        minutes=minutes,
        raw=int(counts[:minutes].sum()),
        jumps=len(record["sequence"]),
        unused=len(remainder),
        distribution=prices,
        last_bar=minute[-1].tolist(),
        code=digest(Path(__file__)),
    )
    frozen(FOLDER / "time-limit.json", mark)


if __name__ == "__main__":
    main()
