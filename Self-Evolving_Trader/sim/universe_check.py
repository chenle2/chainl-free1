from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import fields
import json
import os
from pathlib import Path

import numpy as np

from microstructure.funding import connect, refresh
from microstructure.history import synchronize
from microstructure.watch import atomic_json, listing
from .basket import Panel, load_panel, timestamp
from .continuation import alternatives, attainable_prices
from .exposure import lots
from .harvest import shift
from .minute_audit import audit


def replace_panel(main, extra, names):
    primary = {name: i for i, name in enumerate(main.symbols)}
    other = {name: i for i, name in enumerate(extra.symbols)}
    if not np.array_equal(main.time, extra.time) or main.seconds != extra.seconds:
        raise ValueError("对照行情时间不一致")
    values = dict(time=main.time, seconds=main.seconds, symbols=tuple(names))
    for field in fields(Panel):
        if field.name in values:
            continue
        a, b = getattr(main, field.name), getattr(extra, field.name)
        values[field.name] = np.stack(
            [a[..., primary[s]] if s in primary else b[..., other[s]] for s in names], axis=-1
        )
    return Panel(**values)


def supplement(state, start, stop, origin, missing):
    folder = state / "supplement"
    folder.mkdir(exist_ok=True)
    rules = listing("perp")
    atomic_json(folder / "quotes.json", dict(fixed={"perp": missing}, rules={s: rules[s] for s in missing}))
    for key, a in (("1h", origin), ("1m", start)):
        path = folder / f"bars-{key}.sqlite3"
        os.environ["TRADER_SNAPSHOT_DB"] = str(path)
        for s in missing:
            print(s, key, synchronize(path, "perp", s, key, a, stop), flush=True)
    with closing(connect(folder)) as db:
        refresh(db, missing, origin * 1000, stop * 1000)
    return folder


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--day", required=True)
    cli.add_argument("--end", type=timestamp, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    origin = timestamp("2025-11-15")
    start, stop = timestamp(args.day), args.end
    model = json.loads(args.model.read_text())
    ranking = json.loads((args.state / "ranks.json").read_text())
    names = ranking["comparisons"][args.day]["top"]
    current = model["spec"]["symbols"]
    new = sorted(set(names) - set(current))
    if not new or len(names) != len(current) or timestamp(model["fit_end"]) > start:
        raise ValueError("没有可替换的样本或拟合时段重叠")
    folder = supplement(args.state, start, stop, origin, new)
    model["spec"]["symbols"] = names
    p = replace_panel(load_panel(args.state, "1h", origin, stop), load_panel(folder, "1h", origin, stop), names)
    i = p.time.searchsorted(start)
    options = {key: shift(v, 2)[i:] for key, v in alternatives(p, model).items()}
    sample = p.cut(start, stop)
    bars = replace_panel(
        load_panel(args.state, "1m", start, stop, required_funding=False),
        load_panel(folder, "1m", start, stop, required_funding=False),
        names,
    )
    high, low = attainable_prices(bars, sample, 500.0)
    meta = json.loads((args.state / "quotes.json").read_text())["rules"]
    meta.update(json.loads((folder / "quotes.json").read_text())["rules"])
    results = audit((sample, options, high, low, lots(names, meta)), model["continuation"], bars.open[1::60])
    atomic_json(
        args.output,
        dict(
            first=args.day, symbols=names, removed=sorted(set(current) - set(names)), added=new, scenarios=results
        ),
    )


if __name__ == "__main__":
    main()
