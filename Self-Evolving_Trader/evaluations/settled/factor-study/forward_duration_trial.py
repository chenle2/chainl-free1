from __future__ import annotations

import sys
from pathlib import Path

import httpx
from forward_public_evaluate import material
from forward_public_inputs import now
from forward_top_context import HOME, ROOT
from forward_top_context import KEY as BASE
from forward_top_trial import ACTION, TERMS, observe_book

from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.holding_compare import check_legs, compare
from sim.observed_top import first_snapshot
from sim.public_marks import settle
from sim.quote_recheck import book_window
from sim.regime_observation import digest

OUTPUT = HOME / "forward-duration-165"
PLAN = OUTPUT.with_suffix(".json")
KEY = "37e2de5856fb5d4239b4c4c7664d04735888f5642dcee0727e352cc0c12095ab"
SPEC = read(PLAN)["design"]


def verify(state, proxy):
    meta = read(PLAN)
    require(
        digest(PLAN) == KEY and all(digest(Path(p)) == h for p, h in meta["inputs"].items()),
        "第165轮依据变化",
    )
    require(
        ACTION == SPEC["时点"] + SPEC["执行分钟"] * 60 and meta["issued_ms"] < ACTION * 1000, "登记时点错误"
    )
    require((ROOT / "books-0.json").exists(), "原始开仓记录不存在")
    initial = observe_book(state, 0, proxy)
    require(
        initial["plan"] == BASE and initial["paper"] is True and TERMS["预算"] == SPEC["资金"],
        "原始账户参数有误",
    )
    return initial


def baseline(state, proxy, initial):
    path = ROOT / "grade-60/result.json"
    outcome = read(path)
    require(
        outcome["plan"] == BASE
        and outcome["minutes"] == 60
        and outcome["start"] == ACTION
        and outcome["paper"] is True,
        "一小时记录不符",
    )
    require(all(digest(ROOT / f) == h for f, h in outcome["sources"].items()), "一小时来源记录发生变化")
    exit_quote = observe_book(state, 60, proxy)
    require(exit_quote["received"] == outcome["finish"], "一小时报价发生变化")
    with httpx.Client(proxy=proxy, timeout=8, trust_env=False) as client:
        prices = {
            n: material(path.parent, n, ACTION, outcome["finish"], client)[0] for n in exit_quote["names"]
        }
    for label, wallet in initial["accounts"].items():
        account = outcome["accounts"][label]
        if account["valid"]:
            replay = settle(wallet, ACTION, prices, exit_quote["books"], TERMS)
            require(
                replay["legs"] == account["legs"] and abs(replay["net"] - account["net"]) < 1e-7,
                "一小时结算未复现",
            )
    return outcome


def observe(minutes, state, names):
    due = ACTION + minutes * 60
    start = due * 1000
    length = SPEC["采集秒数"] * 1000
    require(minutes in SPEC["窗口"][1:] and now() >= start, "未到预定观察时点")
    path = OUTPUT / f"books-{minutes}.json"
    if not path.is_file():
        quotes = book_window(state / "quotes.sqlite3", names, start, start + length) if names else []
        at, _ = first_snapshot(quotes, names, start, SPEC["年龄"], length)
        require(at is not None or now() >= start + length, "尚无同步报价，仍处于观察期")
        records = quotes if at is None else [row for row in quotes if row[1] <= at]
        frozen(path, {"start": start, "received": at, "records": records, "saved": now(), "plan": KEY})
    saved = read(path)
    stamp, books = first_snapshot(saved["records"], names, start, SPEC["年龄"], length)
    require(
        saved["plan"] == KEY
        and saved["start"] == start
        and stamp == saved["received"]
        and (stamp is None or stamp <= saved["saved"]),
        "观察时点不符",
    )
    return stamp, books


def grade(initial, state, minutes, proxy):
    names = {r["symbol"] for wallet in initial["accounts"].values() for r in wallet["trades"]}
    finish, books = observe(minutes, state, names)
    path = OUTPUT / f"grade-{minutes}"
    records = {}
    refs = {}
    with httpx.Client(proxy=proxy, timeout=8, trust_env=False) as client:
        for name in sorted(books):
            records[name], receipt = material(path, name, ACTION, finish, client)
            refs[f"grade-{minutes}/receipts/{name}.json"] = receipt
    accounts = {}
    for label, wallet in initial["accounts"].items():
        if finish is None:
            accounts[label] = {"valid": False, "net": None, "error": "缺少同步报价"}
            continue
        try:
            value = settle(wallet, ACTION, records, books, TERMS)
        except ValueError as error:
            accounts[label] = {"valid": False, "net": None, "error": str(error)}
            continue
        check_legs(wallet, value)
        accounts[label] = value
    refs[f"books-{minutes}.json"] = digest(OUTPUT / f"books-{minutes}.json")
    result = {
        "paper": True,
        "plan": KEY,
        "start": ACTION,
        "minutes": minutes,
        "finish": finish,
        "sources": refs,
        "initial": digest(ROOT / "books-0.json"),
        "accounts": accounts,
        "primary": digest(ROOT / "grade-60/result.json"),
        "code": digest(Path(__file__)),
        "model": digest(Path("sim/holding_compare.py")),
    }
    frozen(path / "result.json", result)
    return result


def main(state, proxy, minutes):
    initial = verify(state, proxy)
    if minutes == 0:
        print("事前登记与原始开仓复核", initial["received"], len(initial["accounts"]))
        return
    root = baseline(state, proxy, initial)
    if minutes == 60:
        print("一小时原始净额", root["accounts"]["原版"]["net"])
        return
    require(minutes in SPEC["窗口"][1:], "观察时长异常")
    prior = grade(initial, state, 180, proxy)
    print(
        "三小时",
        prior["finish"],
        [(name, v["valid"], v["net"]) for name, v in prior["accounts"].items()],
        flush=True,
    )
    if minutes == 180:
        return
    last = grade(initial, state, 360, proxy)
    comparison = compare(
        initial["accounts"], [root, prior, last], ACTION, SPEC["窗口"], 1000 * SPEC["采集秒数"]
    )
    frozen(OUTPUT / "comparison.json", comparison)
    files = {"comparison.json": digest(OUTPUT / "comparison.json")}
    for n, record in ((180, prior), (360, last)):
        files.update(record["sources"])
        file = f"grade-{n}/result.json"
        files[file] = digest(OUTPUT / file)
    frozen(
        OUTPUT / "proof.json",
        {
            "plan": KEY,
            "files": files,
            "script": digest(Path(__file__)),
            "model": digest(Path("sim/holding_compare.py")),
            "primary": digest(ROOT / "grade-60/result.json"),
            "initial": digest(ROOT / "books-0.json"),
        },
    )
    print("持有对照", [(r["account"], r["net"], r["support"]) for r in comparison["rows"]])


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
