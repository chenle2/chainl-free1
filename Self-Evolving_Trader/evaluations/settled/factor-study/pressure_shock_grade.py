from __future__ import annotations
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from sim.regime_observation import digest
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from pressure_audit import HOME, tab
from pressure_shock_study import DIR, KEY
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

DEST = DIR / "evaluation"
SOURCE = HOME / "impact-30"
INDEX = ["策略", "参与率", "复投", "动作", "连续", "递补"]
DATES = pd.date_range("2023-01-01", "2026-12-24")
SHOCK = np.asarray((DATES >= "2025-10-10") & (DATES <= "2025-10-11"))


def load(item):
    label, ref = item
    folder = DIR / "accounts" / label
    assert digest(folder / "evidence.json") == ref
    registry = read(folder / "evidence.json")
    assert registry["plan"] == KEY and all(digest(folder / n) == v for n, v in registry["files"].items())
    assert registry["program"] == digest(Path(__file__).with_name("pressure_shock_study.py"))
    with np.load(folder / "days.npz", allow_pickle=False) as z:
        history = z["data"]
    frame = tab(folder / "paths.csv")
    annual = tab(folder / "annual.csv")
    control = tab(folder / "controls.csv")
    events = tab(folder / "events.csv")
    missing = tab(folder / "issues.csv")
    assert len(control) == 10 and control.期末偏差.max() < 1.0e-5
    assert len(annual) + len(missing) == 100
    np.testing.assert_allclose(frame.净收益, history.sum(1), rtol=0.0, atol=1.0e-5)
    np.testing.assert_allclose(frame.每小时, history.mean(1) / 24.0, rtol=0.0, atol=1.0e-7)
    event_rows = events[(events.整点 >= 1760054400) & (events.整点 < 1760227200)]
    chunks = []
    for (follow, alt), table in frame.groupby(["连续", "递补"]):
        orig = table[table.动作 == 0]
        assert len(orig) == 1
        diff = history[table.index] - history[orig.index]
        sub = table.copy()
        sub["差额"] = diff.sum(axis=1)
        sub["事件两日"] = diff[:, SHOCK].sum(axis=1)
        sub["其他时段"] = diff[:, ~SHOCK].sum(axis=1)
        sub["延续部分"] = sub.差额 - sub.当时点净增量
        sub["完整小时"] = diff.mean(axis=1) / 24.0
        assert np.isfinite(diff).all()
        np.testing.assert_allclose(sub.差额, sub.净收益 - orig.净收益.iloc[0], atol=1.0e-5, rtol=0.0)
        chunks.append(sub)
    return pd.concat(chunks).sort_index(), annual, control, event_rows, missing, history


def main(n):
    started = time.time()
    registry = read(DIR / "verified.json")
    assert registry["plan"] == KEY and registry["engine"] == digest(
        HOME.parents[2] / "pressure_shock_engine.py"
    )
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        packages = list(pool.map(load, sorted(registry["groups"].items())))
    frame, annual, control, events, missing = [
        pd.concat([x[i] for x in packages], ignore_index=True) for i in range(5)
    ]
    assert len(annual) + len(missing) == 28800 and len(control) == 2880
    history = np.vstack([x[5] for x in packages])
    original = tab(SOURCE / "paths.csv")
    ref = original[
        (original.退出 == 19)
        & (original.费用 == "压力")
        & (original.仓位上限 == 10000)
        & original.策略.isin(frame.策略.unique())
        & original.参与率.isin(frame.参与率.unique())
    ]
    keys = ["策略", "参与率", "复投", "起点", "延迟", "连续", "递补"]
    b = frame[frame.动作 == 0].set_index(keys).sort_index()
    r = ref.set_index(keys).sort_index()
    assert b.index.equals(r.index)
    np.testing.assert_allclose(b.净收益, r.净收益, atol=1.0e-5, rtol=0.0)
    reference = tab(HOME / "profit-35/evaluation/accounts.csv")
    aligned = frame[frame.动作.isin([0, 1, 4, 7])].copy()
    aligned.动作 = aligned.动作.map({0: 0, 1: 1, 4: 7, 7: 13})
    keys2 = ["策略", "参与率", "起点", "延迟", "复投", "动作", "连续", "递补"]
    left = aligned.set_index(keys2).sort_index()
    right = reference[reference.动作.isin([0, 1, 7, 13])].set_index(keys2).sort_index()
    assert left.index.equals(right.index)
    np.testing.assert_allclose(left.净收益, right.净收益, rtol=0.0, atol=1e-5)
    print("核对两轮收益", len(left), abs(left.净收益 - right.净收益).max())
    profiles = read(DIR.parent / "shock-36.json")["design"]["预设"]
    rows = []
    day_records = []
    for key, segment in frame.groupby(INDEX):
        strategy, participation, wealth, case, carry, omit = key
        if len(segment) != 12:
            continue
        comp = frame[
            (frame.策略 == strategy)
            & (frame.参与率 == participation)
            & (frame.复投 == wealth)
            & (frame.连续 == carry)
            & (frame.递补 == omit)
            & (frame.动作 == 0)
        ]
        baseline = comp.sort_values(["起点", "延迟"])
        variant = segment.sort_values(["起点", "延迟"])
        delta = (history[variant.index] - history[baseline.index]).mean(0)
        np.testing.assert_allclose(delta.sum(), variant.差额.mean(), atol=1.0e-5, rtol=0)
        a = (delta.sum() - np.sort(delta)[-10:].sum()) / 34896.0
        years = [delta[DATES.year == y].mean() / 24.0 for y in range(2023, 2027)]
        rows.append(
            [
                *key,
                *profiles[case],
                variant.每小时.mean(),
                variant.完整小时.mean(),
                baseline.每小时.mean(),
                variant.回撤.max(),
                variant.日跌幅.min(),
                variant.小时跌幅.min(),
                variant.几何基点.mean(),
                variant.触发数.mean(),
                variant.成交次数.mean(),
                variant.订单数.mean(),
                variant.执行支出.mean(),
                variant.当时点净增量.mean(),
                variant.延续部分.mean(),
                variant.事件两日.mean(),
                variant.其他时段.mean(),
                int((variant.差额 > 1e-6).sum()),
                int(sum(v > 1.0e-9 for v in years)),
                a,
                *years,
            ]
        )
        if strategy == 41 and participation == 0.01 and carry == 1 and omit == 0:
            for k in np.argsort(abs(delta))[-5:]:
                day_records.append([*key, str(DATES[k])[:10], delta[k]])
    DEST.mkdir(exist_ok=True, parents=True)
    files = {}
    for name, fields, records in [
        (
            "strategy",
            INDEX
            + "方式 触发幅度 回吐幅度 减仓比例 每小时 增量 基准 最大回撤 最差日 最差小时 几何基点 平均触发 平均成交 平均订单 首次执行支出 首小时增量 后续部分 事件两日 其他时段 改进路径 改善年 去十天 增量23 增量24 增量25 增量26".split(),
            rows,
        ),
        ("material_days", INDEX + ["日期", "差额"], day_records),
        ("cases", events.columns.tolist(), events.values.tolist()),
        ("invalid", missing.columns.tolist(), missing.values.tolist()),
        ("control", control.columns.tolist(), control.values.tolist()),
        ("accounts", frame.columns.tolist(), frame.values.tolist()),
    ]:
        out = DEST / (name + ".csv")
        assert all(len(q) == len(fields) for q in records)
        write_csv(out, fields, records)
        files[out.name] = digest(out)
    frozen(
        DEST / "verified.json",
        dict(
            code=digest(Path(__file__)),
            input=digest(DIR / "verified.json"),
            files=files,
            controls=len(control),
            elapsed=time.time() - started,
            complete=len(rows),
            partial=len(missing),
        ),
    )
    value = tab(DEST / "strategy.csv")
    for wealth in (0, 1):
        primary = value[
            (value.复投 == wealth)
            & (value.策略 == 41)
            & (value.参与率 == 0.01)
            & (value.连续 == 1)
            & (value.递补 == 0)
        ]
        print(
            wealth,
            primary.nlargest(3, "每小时")[["动作", "每小时", "增量", "其他时段", "去十天"]]
            .round(4)
            .values.tolist(),
        )
    print(len(rows), len(missing), len(control), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
