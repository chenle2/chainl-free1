from __future__ import annotations

import argparse
from pathlib import Path

from pressure_audit import HOME

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.quote_recheck import book_window, replay
from sim.regime_observation import digest

OUTPUT = HOME / "book-fallback-159"
PLAN = OUTPUT.with_suffix(".json")
KEY = "dccfb5cd28e21fbde0e8cd4a77ff31181590d804bbae24e9b0d267e32e225b4a"
SPEC = read(PLAN)["design"]
PRIOR = HOME / "public-forecast-147.json"
LIVE = Path("evaluations/live/public-forecast-147")


def collect(state, proxy, t, folder, start, stop, symbols):
    import httpx
    from forward_public_evaluate import material
    from forward_public_inputs import now

    path = folder / "series.json"
    if not path.is_file():
        data = book_window(state / "quotes.sqlite3", symbols, (start + 900) * 1000, stop)
        frozen(path, {"time": now(), "rows": data, "due": start, "end": stop, "anchor": t})
    with httpx.Client(timeout=10, proxy=proxy, trust_env=False) as client:
        for name in sorted(symbols):
            material(folder, name, start, stop - 1, client)


def verify_material(folder, source, start, stop, symbols):
    unsynced = []
    series = {}
    for name in sorted(symbols):
        receipt = read(folder / "receipts" / (name + ".json"))
        require(
            receipt["start"] == start and receipt["finish"] == stop - 1 and receipt["symbol"] == name,
            "行情时间范围冲突",
        )
        series[name] = receipt["trade"], receipt["mark"], receipt["rates"]
        for minutes in SPEC["窗口"]:
            earlier = source / f"grade-{minutes}" / "receipts" / (name + ".json")
            if not earlier.exists():
                continue
            prior = read(earlier)
            for field in ("trade", "mark", "rates"):
                old = prior[field]
                if receipt[field][: len(old)] != old:
                    unsynced.append([name, minutes, field])
    return series, unsynced


def main(state, proxy):
    require(
        digest(PLAN) == KEY and all(digest(Path(k)) == h for k, h in read(PLAN)["inputs"].items()),
        "冻结输入变化",
    )
    plan = read(PRIOR)["design"]
    files = {}
    matches = []
    for t in SPEC["时间"]:
        folder = OUTPUT / str(t)
        owner = LIVE / str(t)
        initial = read(owner / "books-0.json")
        start = initial["start"]
        require(initial["paper"] and start == t + plan["执行分钟"] * 60, "起点错误")
        symbols = {v["symbol"] for a in initial["accounts"].values() for v in a["trades"]}
        stop = (start + 60 * max(SPEC["窗口"]) + SPEC["采集秒"]) * 1000
        if state is not None:
            collect(state, proxy, t, folder, start, stop, symbols)
        material, conflicts = verify_material(folder, owner, start, stop, symbols)
        rows = read(folder / "series.json")
        require(rows["anchor"] == t and rows["due"] == start and rows["end"] == stop, "报价截面范围变化")
        for n in SPEC["窗口"]:
            data = replay(initial, material, rows["rows"], start + n * 60, plan, SPEC["时效毫秒"])
            original = owner / f"grade-{n}" / "result.json"
            old = read(original)["accounts"] if original.exists() else {}
            check = {}
            if data["first"]:
                for label, v in old.items():
                    if not v["valid"]:
                        continue
                    estimate = data["first"]["accounts"][label]["net"]
                    check[label] = {
                        "formal": v["net"],
                        "difference": estimate - v["net"],
                        "signChange": estimate * v["net"] < 0,
                    }
            data["archiveChanges"] = conflicts
            data["comparison"] = check
            data["formalFile"] = digest(original) if original.exists() else None
            frozen(folder / f"diagnostic-{n}.json", data)
            matches.append([t, n, data["matched"], len(conflicts), len(check)])
        for f in sorted(folder.rglob("*")):
            if f.is_file():
                files[str(f.relative_to(OUTPUT))] = digest(f)
    frozen(
        OUTPUT / "proof.json",
        {
            "plan": KEY,
            "script": digest(Path(__file__)),
            "engine": digest(Path("sim/quote_recheck.py")),
            "files": files,
            "checks": matches,
            "formal": False,
        },
    )
    print("独立行情检查", matches)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path)
    cli.add_argument("--proxy")
    opts = cli.parse_args()
    main(opts.state, opts.proxy)
