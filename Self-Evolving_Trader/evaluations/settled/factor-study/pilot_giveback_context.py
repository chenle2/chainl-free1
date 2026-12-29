from __future__ import annotations

import sys
import time
from collections import defaultdict
from heapq import heappop, heappush
from pathlib import Path

import numpy as np
from pilot_minute_archive import OUTPUT as CACHE
from pilot_minute_archive import load_verified
from pilot_profit_protection import OUTPUT as PRIOR
from pressure_audit import HOME, tab

from sim.feedback import require
from sim.giveback_review import Evidence, History, cross_section, guard_actions
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "giveback-context-210"
PLAN = OUTPUT.with_suffix(".json")
KEY = "43661a39d0fa3d6dd41aa247b0c920f7a9d176d3d9265f0369446eecaab40dd3"
SPEC = read(PLAN)["design"]
POLICY = read(PRIOR.with_suffix(".json"))["design"]["配置"][SPEC["保护方案"]]


def minute_context(record, data, lookup):
    stamp = int(record.首次触发)
    key, h = lookup[record.名单, stamp // 3600]
    market = data[key]
    minute = stamp // 60 % 60
    columns = np.flatnonzero(market["symbols"][h] == record.标的)
    require(len(columns) == 1, "持仓与市场标的不符")
    column = int(columns[0])
    start = int(record.开仓)
    left, first = lookup[record.名单, start // 3600]
    require(
        left == key and (market["symbols"][first : h + 1, column] == record.标的).all(), "跨月交易连续性错误"
    )
    raw = market["mark"][first : h + 1, :, column, 3].reshape(-1)
    path = raw[start // 60 % 60 : (h - first) * 60 + minute + 1]
    move = record.方向 * (path / record.入场价 - 1.0)
    require(
        len(move) > 0 and np.isfinite(move).all() and abs(stamp - start - (len(move) - 1) * 60) == 0,
        "观察窗口过短",
    )
    _, floor, _, _ = POLICY
    require(move[-1] <= floor + 1e-10 and move.max() >= 0.02 - 1e-10, "复原的保护时刻未越线")
    inputs = [
        cross_section(market, h, minute, column, record.方向, period, SPEC["最低覆盖"])
        for period in SPEC["时间"]
    ]
    return inputs[0], inputs[1], float(move.max())


def review(job, records, data, lookup):
    pool = defaultdict(History)
    pending = []
    rows = []
    timeline = []
    details = []

    def settle(cutoff):
        while pending and pending[0][0] <= cutoff:
            known, tag, bucket, item = heappop(pending)
            history = pool[bucket]
            admitted = history.admit(item)
            verdict, mean = history.status(SPEC)
            timeline.append(
                [
                    *job,
                    bucket,
                    tag,
                    known,
                    int(admitted),
                    history.support,
                    history.against,
                    len(history.basis),
                    mean,
                    verdict,
                ]
            )

    for r in sorted(records, key=lambda v: (int(v.首次触发), v.标的, v.开仓)):
        short, long, high = minute_context(r, data, lookup)
        trigger = int(r.首次触发)
        decision = trigger + 60
        settle(decision - 1)
        label = f"{r.开仓}-{r.标的}-{r.方向}"
        duration = (decision - int(r.开仓)) // 60
        category = "缺失"
        status = "缺失"
        baseline = 0
        votes = (0, 0, 0)
        take = False
        if short is not None:
            group = "短" if duration < 60 * SPEC["持有小时"] else "长"
            category = group + "-" + "".join(str(int(v < 0)) for v in short[1:4])
            book = pool[category]
            status, baseline = book.status(SPEC)
            votes = book.support, book.against, len(book.basis)
            take = status == "候选"
        if not np.isnan(r.实际成交):
            require(r.实际成交 >= decision and r.实际成交 < r.原结束, "成交与触发时间不符")
        else:
            require(abs(r.增量) < 1e-7, "未改变成交却有收益")
        choices = guard_actions(short, long) + [take]
        require(len(choices) == len(SPEC["效应"]), "规则数量不符")
        normalized = 1e4 * r.增量 / (r.数量 * r.入场价)
        rows.append(
            [
                *job,
                label,
                r.开仓,
                decision,
                r.原结束,
                duration,
                category,
                status,
                *votes,
                baseline,
                r.原净额,
                r.增量,
                normalized,
                int(r.提前数量 > 0),
                high,
                *(short or [None] * 5),
                *(long or [None] * 5),
                *map(int, choices),
            ]
        )
        details.append([r.原净额, r.增量, *map(int, choices)])
        if short is not None:
            end = int(r.原结束) + 60
            item = Evidence(decision, end, end, normalized, label)
            heappush(pending, (end, label, category, item))
    settle(10**12)
    return rows, timeline, np.asarray(details)


def main():
    started = time.monotonic()
    sources = read(PLAN)["inputs"]
    require(digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in sources.items()), "来源发生变化")
    cert = {"plan": KEY, "script": digest(Path(__file__)), "engine": digest(Path("sim/giveback_review.py"))}
    proof = OUTPUT / "proof.json"
    if proof.exists():
        old = read(proof)
        require(
            all(old[k] == v for k, v in cert.items())
            and all(digest(OUTPUT / k) == v for k, v in old["files"].items()),
            "结果变化",
        )
        return
    data = load_verified(sources[str(CACHE / "proof.json")], 4)
    lookup = {}
    for key, s in data.items():
        for i, t in enumerate(s["clock"]):
            lookup[key[1], int(t) // 3600] = key, i
            if key[0] < 2026:
                lookup[1, int(t) // 3600] = key, i
    corpus = tab(PRIOR / "effects.csv")
    groups = defaultdict(list)
    for r in corpus.itertuples():
        if r.方案 == SPEC["保护方案"] and not np.isnan(r.首次触发):
            groups[r.环境, r.剔除, r.候选, r.名单].append(r)
    events = []
    snapshots = []
    metrics = []
    for job, items in groups.items():
        records, revisions, observed = review(job, items, data, lookup)
        events.extend(records)
        snapshots.extend(revisions)
        for i, label in enumerate(SPEC["效应"]):
            old = observed[:, 0]
            delta = observed[:, i + 2] * observed[:, 1]
            new = old + delta
            metrics.append(
                [
                    *job,
                    i,
                    label,
                    len(old),
                    int(observed[:, i + 2].sum()),
                    int((abs(delta) > 1e-7).sum()),
                    int((delta > 1e-7).sum()),
                    delta[delta > 0].sum(),
                    delta[delta < 0].sum(),
                    delta.sum(),
                    old.min(),
                    new.min(),
                ]
            )
    require(len(groups) == 16 and len(metrics) == 16 * len(SPEC["效应"]), "账户数目不符")
    header = ["环境", "剔除", "候选", "名单"]
    info = [
        "案例",
        "开仓",
        "决策",
        "原结束",
        "时长分钟",
        "情况",
        "事前状态",
        "支持",
        "反对",
        "历史数",
        "平均基点",
        "原始净额",
        "主规则增量",
        "基点",
        "改变",
        "峰值",
    ]
    columns = [f"{n}分{k}" for n in SPEC["时间"] for k in ("方向", "整体", "相对", "主动", "放量")]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, fields, examples in [
        ("events", info + columns + SPEC["效应"], events),
        (
            "updates",
            ["情况", "案例", "到期", "采纳", "支持", "反对", "独立数", "平均基点", "状态"],
            snapshots,
        ),
        (
            "effects",
            ["规则", "方案", "触发", "接受", "变动", "改善", "减亏", "错失", "总增量", "原最差", "新最差"],
            metrics,
        ),
    ]:
        require(all(len(v) == len(fields) + len(header) for v in examples), "字段缺失")
        write_csv(OUTPUT / (name + ".csv"), header + fields, examples)
    files = {k: digest(OUTPUT / k) for k in ("effects.csv", "updates.csv", "events.csv")}
    frozen(
        proof,
        {
            **cert,
            "files": files,
            "count": len(events),
            "updates": len(snapshots),
            "elapsed": time.monotonic() - started,
        },
    )
    print("事前状态与后续经验", len(events), len(snapshots), time.monotonic() - started)


if __name__ == "__main__":
    require(len(sys.argv) == 2, "调用参数有误")
    main()
