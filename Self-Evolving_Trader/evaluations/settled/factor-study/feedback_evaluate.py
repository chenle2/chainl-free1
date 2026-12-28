from __future__ import annotations
from pathlib import Path
import time
import sys
from collections import Counter, defaultdict
from sim.feedback import require, signal_effect, agreement
from sim.demo_feedback import session
from sim.rate_audit import write_csv
from sim.group_ledger import frozen, read
from sim.regime_observation import digest
from feedback_accounts import originals, rotations
from feedback_streams import small, indicative, timing, conditional
from feedback_market_sources import restored, DEST, KEY, SPEC, HOME

VENUE = HOME / "demo-return-131.json"
EXPECTED = "de2f80dc0500fef03d5b1cffafd1367af95051daf236858f29c281ad4cb1073f"


def completed(key, series, observed):
    interval = next(iter(series.values())).end - next(iter(series.values())).start
    last = max(v.end for v in series.values())
    rows = []
    advice = []
    for t, v in sorted(series.items()):
        rows.append(
            [
                *key,
                t,
                v.end,
                v.net if v.valid else None,
                v.fees,
                v.funding,
                v.count,
                v.exposure,
                int(v.valid),
                v.outcome(),
                v.cause,
                v.observed,
            ]
        )
    for w in SPEC["窗口"]:
        n = w * 3600 // interval
        h = signal_effect(series, last, n, interval, observed)
        if h is None:
            advice.append([*key, last, w, None, None, None, None, None, None, "不改变", "缺口或尚未成熟"])
            continue
        next_action = "保留"
        if h["gain"] < 0:
            next_action = "检查交易成本" if h["fees"] + h["funding"] + h["gain"] >= 0 else "检验逆向或减仓"
        if h["actions"] == 0 and h["gain"] == 0:
            next_action = "检查未交易机会"
        if observed - last > 2 * 3600:
            next_action = "仅作历史复核"
        advice.append(
            [
                *key,
                last,
                w,
                h["gain"],
                h["gain"] / w,
                h["fees"],
                h["funding"],
                h["positive"],
                h["negative"],
                next_action,
                h["factor"],
            ]
        )
    return rows, advice


def diagnose(key, series):
    interval = next(iter(series.values())).end - next(iter(series.values())).start
    acts = []
    for n in SPEC["窗口"]:
        take = n * 3600 // interval
        for start, value in sorted(series.items()):
            if not value.valid:
                continue
            earlier = [series.get(start - (j + 2) * interval) for j in range(take)]
            if not all(x and x.valid and x.end <= start - interval for x in earlier):
                continue
            pnl = sum(x.net for x in earlier)
            friction = sum(x.fees + x.funding for x in earlier)
            reduce = pnl < 0
            loss = max(0.0, -value.net) if reduce else 0.0
            miss = max(0.0, value.net) if reduce else 0.0
            acts.append(
                [
                    *key,
                    n,
                    earlier[-1].start,
                    earlier[0].end,
                    start,
                    value.end,
                    pnl,
                    friction,
                    value.net,
                    int(reduce),
                    loss,
                    miss,
                    loss - miss,
                ]
            )
    return acts


def ballot(series, forecasts, through, observed):
    opinions = defaultdict(lambda: defaultdict(list))
    for key, signals in forecasts.items():
        group, trial = key
        if key not in series or through not in signals:
            continue
        v = signals[through]
        active = (v.get("allocation") or {}).get("weights") or v.get("side") or {}
        if not isinstance(active, dict):
            continue
        effects = signal_effect(series[key], through, 6, 3600, observed)
        for asset, q in active.items():
            if q is None or abs(float(q)) < 0.000001:
                continue
            direction = 1 if q > 0 else -1
            cohort = (
                group
                + "-"
                + (
                    "pair"
                    if trial.startswith("paired")
                    else "hour"
                    if trial.startswith("hour-")
                    else trial.split("-")[0]
                )
            )
            opinions[asset][cohort].append((trial, direction, effects))
    return {
        asset: {str(direction): agreement(items, direction, 2) for direction in (1, -1)}
        for asset, items in opinions.items()
    }


def build(label, stop):
    started = time.monotonic()
    base = DEST / label
    record, issued = restored(label)
    require(digest(VENUE) == EXPECTED, "收入归属方案发生变动")
    terms = read(VENUE)["design"]
    seen = (issued + 999) // 1000
    require(stop % 900 == 0 and stop * 1000 <= issued, "可见时点异常")
    cutoff = stop // 3600 * 3600
    demo = session(record["venue"], terms["期初"], min(issued, terms["期末"] * 1000), set(terms["信号"]))
    series, predictions, refs, assets, executions, audit = originals(label, cutoff)
    route, stocks, raw = rotations(cutoff, seen)
    pilot, new_orders, balances, books = small(stop, seen)
    hypotheticals = conditional(cutoff, seen)
    ballots = ballot(series, predictions, cutoff, seen)
    channels = series | route | pilot
    all_hours = []
    actions = []
    diagnostics = []
    groups = Counter()
    for key, v in sorted(channels.items()):
        r, d = completed(key, v, seen)
        all_hours.extend(r)
        actions.extend(d)
        diagnostics.extend(diagnose(key, v))
        groups[key[0]] += 1
    analog = []
    for key, v in sorted(hypotheticals.items()):
        r, _ = completed(key, v, seen)
        analog.extend(r)
    exposures = indicative(stop)
    slippage = timing(stop)
    hours = "来源 账户 开始 结束 净收益 手续费 资金费 成交数 可得成交额 有效 结果 证据 可用时间"
    tables = [
        ("windows", hours, all_hours),
        ("other", hours, analog),
        ("recommendations", "来源 账户 截止 小时 净收益 每小时 手续费 资金费 正期 负期 行动 依据", actions),
        (
            "prior",
            "来源 账户 回看小时 依据开始 依据结束 开始 结束 既有净额 既有成本 随后净额 拟暂停 避损 错失 未计换仓差",
            diagnostics,
        ),
        ("raw_sources", "来源 账户 文件 摘要 模型 首次 截止 小时 缺失 笔数", refs),
        ("positions", "来源 账户 时刻 合约 数量 笔数 手续费 资金费 收益 信号 事前", assets),
        ("fills", "来源 账户 区间 时间 合约 数量 价格 手续费 已实现金额 观察", executions + new_orders),
        ("instruments", "来源 账户 时刻 合约 净额 行情 执行时点 滑点 手续费 资金费 变化量 未成交", stocks),
        ("small", "来源 账户 时刻 权益 准备 持仓 仓位数 错过 待复核 暂停", balances),
        ("quotes", "时间 方案 市场 合约 数量 参考价 机会净额 毛额 费用 状态", exposures),
        (
            "timing",
            "时间 合约 延迟 生成毫秒 接收毫秒 预估价 随后报价 变动基点 价差基点 初始跳过原因 复核",
            slippage,
        ),
    ]
    for n, cols, rows in tables:
        require(all(len(r) == len(cols.split()) for r in rows), "列数错误 " + n)
    folder = base / "results"
    require(not (folder / "proof.json").exists(), "只能复验此前结果，禁止重写")
    folder.mkdir(exist_ok=True)
    files = {}
    for n, cols, rows in tables:
        file = folder / (n + ".csv")
        write_csv(file, cols.split(), rows)
        files[file.name] = digest(file)
    for name, q in [("demo", demo), ("opinions", ballots)]:
        file = folder / (name + ".json")
        frozen(file, q)
        files[file.name] = digest(file)
    lab = Path(__file__).parent
    code = [*sorted(lab.glob("feedback_*.py")), Path("sim/feedback.py"), Path("sim/demo_feedback.py")]
    data = dict(
        plan=KEY,
        realized=EXPECTED,
        source=digest(base / "collected.json"),
        through=stop,
        available=issued,
        closed=time.time_ns() // 1000000,
        catalog={str(f): digest(f) for f in code},
        audit=audit,
        counts=groups,
        tables={n: len(rows) for n, _, rows in tables},
        settlement=raw,
        pilot=books,
        files=files,
        elapsed=time.monotonic() - started,
    )
    frozen(folder / "proof.json", data)
    print("策略反馈", data["counts"], data["tables"], data["elapsed"])


if __name__ == "__main__":
    build(sys.argv[1], int(sys.argv[2]))
