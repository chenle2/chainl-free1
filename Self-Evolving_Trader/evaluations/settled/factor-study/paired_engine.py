from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import math
import numpy as np
from sim.basket import utc
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from family_review import validated, SOURCE
from family_benchmark import TRIAL, TEMPLATE, costs
from route_features import HOME, GROUPS as GROUPS, RULE
from route_replay import panels
from family_coverage import restored, early_prices
from weekly_ordered import trace_schedule
from reserved_factors import Windowed


@dataclass(frozen=True)
class Evidence:
    years: tuple
    tier: str
    source: str
    proposal: dict
    months: list
    reference: dict
    quotes: object


def history(year, omit, tier, participants):
    key = year, omit
    stem = f"{year}-{int(omit)}"
    tag = HOME / (stem + ".json")
    file = tag.with_suffix(".npz")
    m = read(tag)
    assert (
        digest(file) == m["sha"] and m["rule"] == RULE and m["code"] == digest(SOURCE / "route_features.py")
    )
    with np.load(file, allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    assert tuple(m["strategies"]) == GROUPS and len(data["clock"]) == m["rows"]
    months = panels(key, data)
    for a, b, v, n, i, j in months:
        assert np.all(data["clock"][i:j] == v.panel.time[n:]) and n == 960
    assert digest(TRIAL / "trial.json") == TEMPLATE
    references = {}
    for kind in (tier, "direct"):
        a, _, paths, failed, proof = validated(year, omit, kind)
        assert not len(failed)
        active = a[(a.策略.isin(participants)) & (a.复投 == 0) & (a.启动 < 6) & (a.费用 == tier)]
        for i, r in active.iterrows():
            idx = (r.策略, int(r.启动), int(r.延迟秒))
            assert idx not in references
            references[idx] = (paths[i], int(r.成交笔数), float(r.综合交易成本), proof)
    assert len(references) == len(participants) * 6 * (3 if tier == "regular" else 2)
    return Evidence(
        key, tier, digest(tag), data, months, references, early_prices if year == 2023 else restored
    )


def config(name, tier):
    f = TRIAL / name / "model.json"
    assert digest(f) == read(TRIAL / "trial.json")["versions"][name]
    model = read(f)
    assert model["threshold"] == 0.005 and model["lag_hours"] == 1 and model["capital"] == 10000
    return dict(model, reinvest=False, scenario=dict(model["scenario"], costs=costs(model, tier)))


def planned(months, phase, matrix, available):
    orders = []
    assert (
        np.isfinite(matrix).all() and abs(matrix).sum(1).max() <= 1.000001 and abs(matrix).max() <= 0.250001
    )
    for a, b, v, n, i, j in months:
        signal = np.zeros_like(v.panel.close)
        signal[n - 2 : n - 2 + j - i] = matrix[i:j]
        scheduled = (np.arange(j - i) % 6 == phase) & available[i:j]
        orders.append((a, b, v, signal, scheduled))
    return orders


FIELDS = "小时 净收益 每小时 最大回撤 最差小时 最差日 调仓额 交易成本 资金费 平均持仓 成交数 部分 未成交 未成交额 最高敞口权益比 敞口超权益小时 同向增仓额 同向减仓额 建仓换向额 清仓额 同向调整次数 交易前损益"


def kinds(positions, trades):
    up = down = opened = closed = 0.0
    count = 0
    for order in trades:
        symbol, quantity, px = order[1:4]
        old = positions[symbol]
        new = old + quantity
        if abs(new) < 1.0e-8:
            new = 0.0
        positions[symbol] = new
        if old * new <= 0:
            closed += abs(old) * px
            opened += abs(new) * px
        elif abs(old) > abs(new):
            down += abs(quantity) * px
            count += 1
        else:
            up += abs(quantity) * px
            count += 1
    return up, down, opened, closed, count


def run(source, schedule, model, lag):
    fills = Windowed(lag, model["scenario"]["costs"], source.quotes)
    fills.ends = {utc(t)[:7]: b for t, b, v, n, i, j in source.months}
    capital = model["capital"]
    charges = 0.0
    ledger = []
    assets = defaultdict(float)
    amounts = np.zeros(5)
    turnover = 0.0
    closure = []
    overran = 0
    for begin, end, market, decision, active in schedule:
        rows, trades, net = trace_schedule(market, model, begin, end, decision, active, fills, 0, capital)
        assert len(rows) == (end - begin) // 3600
        capital = rows[-1][2]
        ledger.extend(rows)
        for s, profit in net.items():
            assets[s] += profit
        fees = math.fsum(r[4] for r in trades)
        charges += fees
        turnover += math.fsum(abs(r[2] * r[3]) for r in trades)
        inventory = defaultdict(float)
        amounts += kinds(inventory, trades)
        overran += int(any(abs(v) > 1.0e-6 for v in inventory.values()))
        closure.append([utc(begin), len(trades), fees, math.fsum(v[5] for v in rows)])
    assert not overran and fills.tally["estimated"] == 0
    gains = np.array([r[1] for r in ledger])
    assert len(gains) == len(source.proposal["clock"]) and np.isfinite(gains).all()
    nav = model["capital"] + np.r_[0.0, gains.cumsum()]
    np.testing.assert_allclose(nav[1:], [r[2] for r in ledger], atol=1.0e-6, rtol=0.0)
    assert abs(gains.sum() - math.fsum(assets.values())) < 1.0e-6 and nav.min() > 0
    assert math.isclose(turnover, amounts[:4].sum(), rel_tol=1.0e-9, abs_tol=0.01)
    gross = np.array([r[3] for r in ledger])
    paid = math.fsum(r[5] for r in ledger)
    missing = math.fsum(abs(r[3] - r[4]) * r[6] for r in fills.messages)
    draw = 100 * max(1 - nav / np.maximum.accumulate(nav))
    summary = [
        len(gains),
        gains.sum(),
        gains.mean(),
        draw,
        gains.min(),
        gains.reshape(-1, 24).sum(1).min(),
        turnover,
        charges,
        paid,
        gross.mean(),
        len(fills.records),
        fills.tally["部分"],
        fills.tally["未成交"],
        missing,
        max(gross / nav[1:]),
        int((gross > nav[1:]).sum()),
        *amounts[:4],
        int(amounts[-1]),
        gains.sum() + charges + paid,
    ]
    assert len(summary) == len(FIELDS.split())
    return summary, gains, assets, closure


def store(folder, source, method, program, keys, records, errors, assets, hourly, months):
    folder.mkdir(exist_ok=True, parents=True)
    files = {}
    for f, fields, rows in [
        ("summary", FIELDS, records),
        ("errors", "异常", errors),
        ("assets", "合约 净收益", assets),
        ("costs", "月 成交数 交易成本 资金费", months),
    ]:
        file = folder / (f + ".csv")
        titles = (keys + " " + fields).split()
        assert all(len(row) == len(titles) for row in rows)
        write_csv(file, titles, rows)
        files[file.name] = digest(file)
    out = folder / "paths.npz"
    np.savez_compressed(out, hourly=np.stack(hourly))
    files[out.name] = digest(out)
    frozen(
        folder / "verified.json",
        dict(
            plan=method,
            code=digest(program),
            engine=digest(Path(__file__)),
            rows=len(records),
            failed=len(errors),
            feature=source.source,
            evidence=sorted(set(q[3] for q in source.reference.values())),
            files=files,
        ),
    )
