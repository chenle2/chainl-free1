from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from dataclasses import dataclass
import hashlib
import numpy as np
from discretion_trials import RUN, STUDY
from sim.basket import utc, timestamp
from sim.group_ledger import read
from sim.regime_learning import summarize
from sim.regime_report import block_range
from sim.rate_audit import write_csv
from sim.strategy_replay import PRICE
from iteration_study import profiles


POLICIES = ("原规则", "按近况选择", "扣除误差后选择", "三种场景均改善", "仅复核剧烈逆向")
SAMPLES = read(RUN / "identity.json")
FOLDER = STUDY / "classification"


@dataclass(frozen=True)
class Sample:
    first: int
    end: int
    labels: tuple
    days: np.ndarray
    triggered: np.ndarray
    results: np.ndarray


def block(file, name):
    assert SAMPLES["hashes"][str(file.relative_to(RUN))] == hashlib.sha256(file.read_bytes()).hexdigest()
    with np.load(file, allow_pickle=False) as raw:
        assert name == str(raw["key"]) and SAMPLES["versions"][name] == str(raw["version"])
        return Sample(
            int(raw["start"]), int(raw["end"]), tuple(raw["labels"]), raw["days"], raw["hours"], raw["stats"]
        )


def update(historical, asof):
    prior = historical[-18:]
    assert all(x.end == y.first for x, y in zip(prior, prior[1:])) and prior[-1].end <= asof
    time = np.concatenate([np.arange(x.first, x.end, 86400) for x in prior])
    rewards = np.concatenate([x.days for x in prior], axis=2)
    ok = time + 2 * 86400 <= asof
    ends = time[ok] + 86400
    assert ends.max() <= asof - 86400
    delta = ((rewards - rewards[:, :1])[:, :, ok]) / 24.0
    arm = np.stack([s.triggered[0] for s in prior[:-1]]).sum(0)
    weeks = time[ok] // 604800
    w = 2 ** (-(asof - time[ok]) / (160 * 86400.0))
    expected = np.einsum("cad,d,c->da", delta, np.ones(len(w)), [0.6, 0.2, 0.2])
    gross, noise, blocks = summarize(expected, np.ones(len(w)), weeks, w)
    by_case = np.average(delta, axis=2, weights=w)
    active = np.sum(abs(expected) > 1.0e-7, axis=0)
    eligible = (active >= 24) & (arm >= 24)
    eligible[0] = True
    regular = np.where(eligible, gross, -np.inf)
    adjusted = np.where(eligible, gross - noise, -np.inf)
    guarded = np.where(eligible, by_case.min(0) - 1.28 * noise, -np.inf)
    best = prior[-1].labels.index("极端逆向 / 定期复核")
    shield = best if adjusted[best] > 0 and np.min(by_case[:, best]) > 0.0 else 0
    values = [0, int(regular.argmax()), int(adjusted.argmax()), int(guarded.argmax()), shield]
    return values, int(ends[-1]), gross, noise, by_case, active


def assess(name):
    current = profiles()[name]
    source = sorted(RUN.glob("*/" + name + ".npz"))
    records = [block(f, name) for f in source]
    warm = 4 if current.group == PRICE else 12
    assert len(records) == (12 if current.group == PRICE else 48)
    decisions = []
    recent = []
    for i in range(warm, len(records) + 1):
        start = records[i].first if i < len(records) else records[-1].end
        allocations, cutoff, major, errors, terms, number = update(records[:i], start)
        for version, j in enumerate(allocations):
            decisions.append(
                [
                    name,
                    utc(start),
                    utc(cutoff),
                    POLICIES[version],
                    records[-1].labels[j],
                    number[j],
                    major[j],
                    errors[j],
                    *terms[:, j].tolist(),
                ]
            )
        if i < len(records):
            recent.append(allocations)
    active = records[warm:]
    profile = np.asarray(recent)
    stats = np.stack([m.results for m in active])
    span = np.array([(m.end - m.first) // 3600 for m in active])
    rows = []
    for number in range(1, len(POLICIES)):
        sequence = profile[:, number]
        chosen = stats[np.arange(len(active)), :, sequence, :]
        original = stats[:, :, 0, :]
        assert chosen.shape == original.shape
        folds = ("全程", "年内", "近85天") if warm == 12 else ("全程", "近85天")
        for fold in folds:
            keep = np.array(
                [
                    r.first
                    >= timestamp({"全程": "2024-01-01", "年内": "2026-01-01", "近85天": "2026-10-01"}[fold])
                    for r in active
                ]
            )
            y = chosen[keep]
            x = original[keep]
            hours = span[keep]
            total = hours.sum()
            paired = y[:, :, 0] - x[:, :, 0]
            gain, extra, lag = paired.sum(0) / total
            active_months = sequence[keep] != 0
            lo, hi = block_range(paired[:, 0], hours, 4000, 17532)
            results = y[:, 0, 0].sum() / total
            baseline = x[:, 0, 0].sum() / total
            fee = (x[:, 0, 2] - y[:, 0, 2]).sum() / total
            funding = (x[:, 0, 3] - y[:, 0, 3]).sum() / total
            lose = (y[:, 0, 8] - x[:, 0, 8]).sum() / total
            miss = (x[:, 0, 9] - y[:, 0, 9]).sum() / total
            assert abs(gain - lose + miss) < 1.0e-6
            rows.append(
                [
                    name,
                    fold,
                    POLICIES[number],
                    len(hours),
                    sum(active_months),
                    (paired[:, 0] > 1.0e-7).sum(),
                    baseline,
                    results,
                    gain,
                    extra,
                    lag,
                    lo,
                    hi,
                    fee,
                    funding,
                    lose,
                    miss,
                    100 * x[:, 0, 1].max(),
                    100 * y[:, 0, 1].max(),
                    int((y[:, :, 6] >= 0).sum()),
                ]
            )
    return rows, decisions


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=6, mp_context=get_context("spawn")) as pool:
        output = list(pool.map(assess, sorted(SAMPLES["versions"])))
    rows = sum((v for v, d in output), [])
    changes = sum((d for v, d in output), [])
    write_csv(
        FOLDER / "revisions.csv",
        [
            "账户",
            "生效 UTC",
            "训练截至 UTC",
            "迭代方式",
            "采用规则",
            "产生差异的天数",
            "拟合增量",
            "周分组标准误",
            "普通情景",
            "高成本",
            "信号晚一小时",
        ],
        changes,
    )
    write_csv(
        FOLDER / "risk-iteration.csv",
        [
            "账户",
            "窗口",
            "迭代方式",
            "月份",
            "干预月份",
            "改善月份",
            "原每小时",
            "候选每小时",
            "增量",
            "高成本增量",
            "信息滞后增量",
            "下界",
            "上界",
            "交易成本节省",
            "资金费节省",
            "减亏",
            "放弃盈利",
            "原最大月内回撤%",
            "最大月内回撤%",
            "耗尽次数",
        ],
        rows,
    )
    print(len(output), len(rows), len(changes))
    for tag in POLICIES[1:]:
        selected = np.array([r[3:] for r in rows if r[1] == "全程" and r[2] == tag])
        win = selected[:, 5] > 1.0e-7
        robust = win & (selected[:, 6] > 0) & (selected[:, 7] > 0)
        print(
            tag,
            len(selected),
            sum(win),
            sum(robust),
            sum(robust & (selected[:, 8] > 0)),
            round(np.median(selected[:, 5]), 5),
            round(np.max(selected[:, 5]), 5),
        )
