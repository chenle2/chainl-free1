from __future__ import annotations
import csv
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from sim.basket import utc
from interest_turnover import TurnoverPolicy, tilt_shorts
from pressure_audit import HOME
from pressure_forward_market import ROOT as EARLIER, FIRST, END, NAMES, SIGNAL, history
from pressure_forward_rotation import checks
from pressure_forward_account import initial, funding, market, verify_signal, settle_hour

PLAN = HOME / "forward-60.json"
KEY = "4616a576c2f018ad18e553a13b2233f8b1adde13ee39b8994fe12b46c53f7155"
assert digest(PLAN) == KEY
SETTINGS = read(PLAN)["design"]
LEVELS = SETTINGS["强度"]
METHODS = SETTINGS["方案"]
ROOT = Path("evaluations/live/ratio-paper")
RULES = Path("evaluations/settled/principle-snapshots/ratio-paper-60")


def register(create):
    from experiment_rules import verify

    sample = verify(RULES)
    assert all(digest(Path(f)) == v for f, v in read(PLAN)["inputs"].items())
    original = checks()
    assert original == SETTINGS["前期登记"] and FIRST == SETTINGS["起点"] and END == SETTINGS["截止"]
    record = dict(
        plan=KEY,
        source=digest(Path(__file__)),
        feature=digest(Path(__file__).with_name("interest_turnover.py")),
        snapshot=digest(RULES / "principles.json"),
        revision=sample["revision"],
        base=original,
        symbols=list(NAMES),
        start=FIRST,
        end=END,
        paper=True,
    )
    file = ROOT / "trial.json"
    if create and not file.exists():
        now = time.time_ns() // 1000000
        assert now < FIRST * 1000
        frozen(file, dict(**record, registered=now))
    existing = read(file)
    assert existing.pop("registered") < FIRST * 1000 and existing == record
    return digest(file)


def config(model, phase, lag, mode):
    return f"{model}-{SETTINGS['共同防护']}-{phase}-{lag}-{mode}"


def weights(t, row, baselines):
    volume = row["volume168"][-24:]
    oi = row["oi"][-1]
    start = np.arange(t - 25 * 3600, t - 3600, 3600)
    output = {}
    for model in METHODS:
        original = np.array(baselines[config(model, 0, 180, 0)]["weights"])
        versions = []
        for strength in LEVELS:
            policy = TurnoverPolicy(24, 16, 0.25, 2.0, strength)
            terms = tilt_shorts(original, start, volume, oi, t, policy)
            actual = terms.targets
            assert np.array_equal(original[original >= 0], actual[original >= 0])
            assert abs(np.sum(abs(actual)) - np.sum(abs(original))) < 1.0e-8
            versions.append(actual.tolist())
        output[str(model)] = versions
    return output


def proposal(t, trial, create):
    path = ROOT / "plans" / f"{t}.json"
    record, row, reference = verify_signal(t)
    targets = weights(t, row, record["targets"])
    issued = read(EARLIER / "witness" / f"{t}.json")["received"]
    if create and not path.exists():
        stamp = time.time_ns() // 1000000
        assert FIRST <= t < END and t - 480 <= time.time() < t and issued <= stamp < 1000 * t
        frozen(path, dict(plan=trial, at=t, issued=stamp, reference=reference, targets=targets))
    confirmed = read(path)
    assert (
        confirmed["plan"] == trial
        and confirmed["at"] == t
        and confirmed["reference"] == reference
        and issued <= confirmed["issued"] < t * 1000
    )
    for model in METHODS:
        np.testing.assert_allclose(
            confirmed["targets"][str(model)], targets[str(model)], atol=1.0e-12, rtol=0.0
        )
    return path, confirmed, record, row


def receipt(t, trial, create):
    path, confirmed, source, row = proposal(t, trial, False)
    target = ROOT / "witness" / f"{t}.json"
    if create and not target.exists():
        stamp = time.time_ns() // 1000000
        assert confirmed["issued"] <= stamp < t * 1000
        frozen(target, dict(boundary=t, registered=trial, plan=digest(path), seen=stamp))
    document = read(target)
    assert document["boundary"] == t and document["registered"] == trial and document["plan"] == digest(path)
    assert confirmed["issued"] <= document["seen"] < t * 1000
    return digest(target), confirmed["targets"], source, row


def execute(books, t, plans, quote, row, market_bars, options):
    rows = []
    symbols = []
    for model in METHODS:
        for lag in (180, 600):
            for capital in (0, 1):
                for phase in (0, 1):
                    label = config(model, phase, lag, capital)
                    parent = plans["targets"][label]
                    cap = np.array(plans["capacities"][str(lag)])
                    safety = plans["safety"][str(SETTINGS["共同防护"])]
                    reference = None
                    for i, strength in enumerate(LEVELS):
                        key = (label, i)
                        proposed = options[str(model)][i]
                        if i == 0:
                            np.testing.assert_array_equal(parent["weights"], proposed)
                        instruction = dict(parent, weights=proposed)
                        if key not in books:
                            books[key] = initial()
                        before = books[key]
                        final, log = settle_hour(t, before, instruction, quote, row, cap, safety, market_bars)
                        books[key] = final
                        if i == 0:
                            reference = log
                        header = [t, label, model, lag, capital, phase, strength]
                        for coin, values, regular in zip(NAMES, log, reference, strict=True):
                            symbols.append(
                                [
                                    *header,
                                    coin,
                                    values[0],
                                    values[3],
                                    values[4],
                                    values[5],
                                    *values[9:16],
                                    regular[15],
                                    values[15] - regular[15],
                                    int(values[18]),
                                    int(values[20]),
                                ]
                            )
                        net = final.cash - before.cash
                        gap = final.cash - books[label, 0].cash
                        assert abs(net - log[:, 15].sum()) < 1.0e-6
                        count = int(
                            np.count_nonzero(abs(log[:, 5] - reference[:, 5]) > row["lot"][0] * 1.0e-7)
                        )
                        changed = int(
                            np.count_nonzero(abs(log[:, 4] - reference[:, 4]) > row["lot"][0] * 1.0e-7)
                        )
                        rows.append(
                            [
                                *header,
                                before.cash,
                                final.cash,
                                net,
                                final.cash - 10000.0,
                                gap,
                                *(log[:, 9:15].sum(0)),
                                count,
                                changed,
                                int(log[:, 19].sum()),
                                int(log[:, 20].sum()),
                                int(parent["due"]),
                            ]
                        )
    assert len(rows) == 48 and len(symbols) == 960
    return rows, symbols


HEADER = "时刻 账户 方案 延迟 复投 相位 强度 "
COLUMNS = {
    "hours": HEADER
    + "期初 期末 本小时 累计净收益 相对累计 行情 执行时点 滑点 手续费 资金费 准备金变化 成交变化 持仓差异 成交数 未完成 调仓",
    "coins": HEADER
    + "合约 原数量 目标数量 现数量 成交量 行情 执行时点 滑点 手续费 资金费 准备金变化 净额 原方案 增量 风险限制 未完成",
    "summary": "方案 延迟 复投 强度 经过小时 平均净收益 每小时 相对累计 每小时增量 较差起点 较好起点 成交变化 持仓差异 最大改善合约 最大改善 最大损失合约 最大损失",
}


def summarize(hourly, coins, elapsed):
    metrics = []
    for model in METHODS:
        for lag in (180, 600):
            for capital in (0, 1):
                for strength in LEVELS:
                    group = [a for a in hourly if [*a[2:5], a[6]] == [model, lag, capital, strength]]
                    end = group[-2:]
                    assert len(group) == elapsed * 2 and end[0][5] == 0 and end[1][5] == 1
                    nm = [x for x in coins if [*x[2:5], x[6]] == [model, lag, capital, strength]]
                    cash = float(np.mean([x[10] for x in end]))
                    relative = float(np.mean([x[11] for x in end]))
                    selected = np.array([x[20] for x in nm]).reshape(-1, 20).sum(axis=0) / 2.0
                    assert abs(selected.sum() - relative) < 1.0e-6
                    low = int(np.argmin(selected))
                    high = int(np.argmax(selected))
                    count = sum(x[18] for x in group)
                    if not count:
                        assert abs(relative) < 1.0e-7
                    metrics.append(
                        [
                            model,
                            lag,
                            capital,
                            strength,
                            elapsed,
                            cash,
                            cash / elapsed,
                            relative,
                            relative / elapsed,
                            min(x[10] for x in end),
                            max(x[10] for x in end),
                            count,
                            sum(x[19] for x in end),
                            NAMES[high] if selected[high] > 1.0e-8 else "",
                            max(0.0, selected[high]),
                            NAMES[low] if selected[low] < -1.0e-8 else "",
                            min(0.0, selected[low]),
                        ]
                    )
    return dict(hours=hourly, coins=coins, summary=metrics)


def validate(folder, values, write):
    sha = {}
    for name, rows in values.items():
        dest = folder / (name + ".csv")
        titles = COLUMNS[name].split()
        assert all(len(x) == len(titles) for x in rows), name
        if write:
            write_csv(dest, titles, rows)
        with dest.open(encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            assert next(reader) == titles
            for stored, actual in zip(reader, rows, strict=True):
                for val, x in zip(stored, actual, strict=True):
                    if isinstance(x, str):
                        assert x == val
                    else:
                        assert abs(float(val) - float(x)) <= max(1.0e-8, abs(x) * 1.0e-11)
        sha[dest.name] = digest(dest)
    return sha


def grade(t, trial, write):
    assert FIRST < t <= END and time.time() >= t
    basis = EARLIER / "outcomes" / str(t)
    baseline = read(basis / "report.json")
    assert baseline["trial"] == SETTINGS["前期登记"] and baseline["through"] == t
    assert digest(basis / "hours.csv") == baseline["files"]["hours.csv"]
    with (basis / "hours.csv").open(encoding="utf-8-sig") as f:
        existing = {(int(x["整点"]), x["账户"]): float(x["期末"]) for x in csv.DictReader(f)}
    books = {}
    links = []
    accounts = []
    assets = []
    for k in range(FIRST, t, 3600):
        sealed, adjusted, source, row = receipt(k, trial, False)
        rate, signed = funding(k)
        tape = history(k + 3600)
        quote = market(k, row, tape, history(k)[-1, :, 3], rate)
        totals, parts = execute(books, k, source, quote, row, tape, adjusted)
        for item in totals:
            if item[6] == 0:
                assert abs(item[8] - existing[k, item[1]]) < 1.0e-7
        links.append([k, sealed, signed])
        accounts.extend(totals)
        assets.extend(parts)
    tables = summarize(accounts, assets, (t - FIRST) // 3600)
    folder = ROOT / "outcomes" / str(t)
    report = folder / "report.json"
    if write and not report.exists():
        folder.mkdir(exist_ok=True, parents=True)
        files = validate(folder, tables, True)
        frozen(
            report,
            dict(through=t, trial=trial, earlier=digest(basis / "report.json"), links=links, tables=files),
        )
    result = read(report)
    assert result["tables"] == validate(folder, tables, False)
    assert (
        result["through"] == t
        and result["trial"] == trial
        and result["links"] == links
        and result["earlier"] == digest(basis / "report.json")
    )
    print("周转比较", utc(t), len(accounts), len(assets), digest(report))
    print(
        [
            (row[0], row[3], round(row[5], 4), round(row[7], 4), row[11])
            for row in tables["summary"]
            if row[1] == 180 and not row[2]
        ]
    )


def test(state):
    from pressure_forward_rotation import features
    from pressure_forward_account import inspect
    from pressure_forward_rotation import entries

    data = history(SIGNAL)
    samples = []
    wallets = {}
    prior = {}
    all_hours = []
    all_coin = []
    for i, t in enumerate([SIGNAL - 7200, SIGNAL - 3600]):
        row, _, _ = features(state, t)
        samples.append(row)
        plans, risk, _ = entries(FIRST + i * 3600, samples)
        fixed = {str(t): np.full((20, 2), 1.0e8).tolist() for t in (180, 600)}
        source = dict(targets=plans, safety=risk, capacities=fixed)
        raw = weights(t, row, plans)
        offset = len(data) - 60 * (2 - i)
        tape = data[offset : offset + 60]
        quote = market(t, row, tape, data[offset - 1, :, 3], funding(t)[0])
        _, standard = inspect(t, source, quote, row, tape, prior)
        existing = {r[1]: r[9] for r in standard}
        account, coins = execute(wallets, t, source, quote, row, tape, raw)
        for r in account:
            if r[6] == 0:
                assert abs(r[8] - existing[r[1]]) < 1.0e-7
        all_hours.extend(account)
        all_coin.extend(coins)
    with TemporaryDirectory() as tmp:
        tables = summarize(all_hours, all_coin, len(samples))
        assert validate(Path(tmp), tables, True) == validate(Path(tmp), tables, False)
    print("历史行情一致性", len(wallets), len(all_hours), len(all_coin))


def run(cmd, parameter):
    if cmd == "test":
        test(Path(parameter))
        return
    trial = register(cmd == "register")
    if cmd in ("register", "check"):
        print("已登记", trial)
    elif cmd == "pre":
        t = int(parameter)
        path, _, _, _ = proposal(t, trial, True)
        print(utc(t), "权重已封存", digest(path))
    elif cmd == "witness":
        t = int(parameter)
        print(utc(t), receipt(t, trial, True)[0])
    elif cmd in ("after", "verify"):
        grade(int(parameter), trial, cmd == "after")
    else:
        raise ValueError(cmd)


if __name__ == "__main__":
    run(*sys.argv[1:])
