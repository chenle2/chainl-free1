from pathlib import Path
import numpy as np
import pandas as pd
from sim.basket import utc
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from checking_tape_2022 import EVIDENCE, settings, FIELDS, GROUP
from luna_settlement import FOLDER, EVENT, SYMBOL


def main():
    d = utc(EVENT)[:10]
    file = FOLDER / "time-limit.json"
    proof = read(file)
    assert proof["deadline"] == EVENT and all(digest(Path(k)) == v for k, v in proof["inputs"].items())
    path = EVIDENCE / f"{SYMBOL}-trades-{d}.zip"
    other = EVIDENCE / f"{SYMBOL}-aggTrades-{d}.zip"
    assert digest(other) == read(other.with_suffix(".json"))["digest"]
    extra = []
    with pd.read_csv(path, **settings(path, FIELDS), chunksize=180000) as records:
        for part in records:
            after = part[part.time >= EVENT * 1000]
            if not after.empty:
                extra.append(after)
    df = pd.concat(extra, ignore_index=True)
    seq = df.id.to_numpy()
    assert len(seq) == proof["unused"] and np.all(np.diff(seq) > 0)
    seen = np.zeros(len(seq), dtype=bool)
    with pd.read_csv(other, **settings(other, GROUP), chunksize=180000) as batches:
        for g in batches:
            final = g[g.last_trade_id >= seq[0]]
            for r in final.itertuples():
                a = seq.searchsorted(r.first_trade_id)
                b = seq.searchsorted(r.last_trade_id, side="right")
                assert not np.any(seen[a:b]) and a < b
                assert np.all(df.price.values[a:b] == r.price) and np.all(
                    df.is_buyer_maker.values[a:b] == r.is_buyer_maker
                )
                if int(r.first_trade_id) >= int(seq[0]):
                    assert abs(df.qty.values[a:b].sum() - r.quantity) < 1.0e-6
                seen[a:b] = True
    unused = df[~seen]
    values = unused.price.unique().tolist()
    long = float(unused.loc[~unused.is_buyer_maker, "qty"].sum())
    short = float(unused.loc[unused.is_buyer_maker, "qty"].sum())
    receipt = dict(
        source=digest(file),
        verification=digest(other),
        code=digest(Path(__file__)),
        count=len(df),
        in_groups=int(seen.sum()),
        unpaired=len(unused),
        price=values,
        buy=long,
        sell=short,
        first=int(unused.time.min()),
        last=int(unused.time.max()),
    )
    print(receipt)
    frozen(FOLDER / "independent.json", receipt)


if __name__ == "__main__":
    main()
