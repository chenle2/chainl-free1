from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from feedback_market_sources import DEST, restored
from pressure_audit import HOME

from sim.entry_review import RULES, compare, performance, review
from sim.feedback import classify, require, stable_sum
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "paper-entry-138"
PLAN = OUTPUT.with_suffix(".json")
KEY = "d1a024d63608e1b51b7d5901619906a8d7ad815ef305327f29392eeed4ca476e"


def accounts(spec):
    before, previous = restored(spec["快照"])
    after, stamp = restored(spec["新快照"])
    require(previous < spec["起点"] * 1000 and stamp >= spec["终点"] * 1000, "复核时点无效")
    old, new = [
        {r["name"]: r["account"] for r in data["accounts"] if r["group"] == "single"}
        for data in (before, after)
    ]
    require(sorted(old) == sorted(new) == spec["名单"], "持续模拟账户范围变化")
    for name, wallet in new.items():
        for k in ("model", "first", "capital", "scenario"):
            require(wallet.get(k) == old[name].get(k), "原始策略或环境发生变化")
        for k in ("hours", "trades", "charges", "forecasts"):
            require(wallet[k][: len(old[name][k])] == old[name][k], "原有记录发生变化")
        if "capital" not in wallet:
            nominal = wallet["scenario"]["notional"]
            sizes = {len(h["pnl"]) for h in wallet["hours"] if not h["invalid"]}
            require(sizes == {20} and nominal == 500, "早期等额账户名义资金不匹配")
            wallet["capital"] = nominal * 20
    require({w["capital"] for w in new.values()} == {10000.0}, "账户资金不一致")
    return new, stamp // 1000


def evaluate(wallets, spec, received):
    count = len(wallets)
    ticks = list(range(spec["起点"], spec["终点"], spec["间隔"]))
    cases = {name: review(wallet, spec["起点"], spec["终点"], received) for name, wallet in wallets.items()}
    details = []
    rows = []
    hourly = []
    exposure = Counter()
    symbols = Counter()
    for name, (_, slices) in cases.items():
        for s in slices:
            origin = "新开仓" if s.entry else "原持仓"
            side = "多头" if s.position > 1e-9 else "空头" if s.position < -1e-9 else "已平仓"
            category = "有成交" if s.executions else "无成交"
            exposure[origin + category + side] += s.net / count
            symbols[s.asset] += s.net / count
            e = s.entry
            details.append(
                [
                    name,
                    s.start,
                    s.asset,
                    s.position,
                    s.executions,
                    s.fees,
                    s.funding,
                    s.net,
                    origin,
                    e.start if e else None,
                    e.recent if e else None,
                    e.longer if e else None,
                    int(e.timely) if e else None,
                    int(bool(e and e.omit(RULES[1]))),
                    classify(s.net, s.fees, s.funding, None, None, True),
                ]
            )
    profiles = {}
    for rule in RULES:
        assets = Counter()
        starts = Counter()
        path = defaultdict(list)
        episodes = Counter()
        omitted = []
        settled = 0
        for name, (base, slices) in cases.items():
            paired, dropped = compare(base, slices, rule)
            omitted.extend(dropped)
            for s in dropped:
                assets[s.asset] -= s.net / count
                starts[s.entry.start] -= s.net / count
                episodes[name, s.entry] -= s.net / count
                settled += int(abs(s.position) < 1e-9)
            for t in ticks:
                path[t].append(paired[t] / count)
                hourly.append([rule, name, t, base[t], paired[t], paired[t] - base[t]])
            summary = performance(list(paired.values()), wallets[name]["capital"])
            rows.append(
                [
                    rule,
                    name,
                    *summary.values(),
                    summary["net"] - stable_sum(base.values()),
                    len({s.entry for s in dropped}),
                    sum(s.executions for s in dropped),
                ]
            )
        capital = next(iter(wallets.values()))["capital"]
        stats = performance([stable_sum(path[t]) for t in ticks], capital)
        profiles[rule] = stats
        diff = stats["net"] - profiles[RULES[0]]["net"]
        require(abs(diff - stable_sum(episodes.values())) < 1e-7, "持仓路径与账户收益差不一致")
        stats.update(
            delta=diff,
            deltaRate=diff / len(ticks),
            entries=len(episodes),
            closed=settled,
            uniqueStarts=len(starts),
            uniqueAssets=len(assets),
            fills=sum(s.executions for s in omitted),
            savedFee=stable_sum(s.fees for s in omitted) / count,
            savedFunding=stable_sum(s.funding for s in omitted) / count,
            avoided=stable_sum(v for v in episodes.values() if v > 0),
            missed=stable_sum(-v for v in episodes.values() if v < 0),
            withoutBestAsset=diff - max([0.0, *assets.values()]),
            withoutBestStart=diff - max([0.0, *starts.values()]),
        )
    base, main, _, _, all_new = profiles.values()
    decision = {
        "每小时增量为正": main["deltaRate"] > 0,
        "不低于全部暂停": main["rate"] >= all_new["rate"],
        "回撤未增加": main["drawdownPct"] <= base["drawdownPct"],
        "最差小时未恶化": main["worst"] >= base["worst"],
        "去掉最大贡献币种": main["withoutBestAsset"] > 0,
        "去掉最大贡献开仓小时": main["withoutBestStart"] > 0,
    }
    require(abs(stable_sum(exposure.values()) - base["net"]) < 1e-7, "持仓分组未对齐")
    fields = {
        "accounts": ("规则 账户 净收益 每小时 最差小时 回撤百分比 增量 跳过仓位 跳过成交", rows),
        "paired": ("规则 账户 开始 原净额 调整净额 差额", hourly),
        "assets": (
            "账户 开始 币种 数量 成交数 手续费 资金费 净额 来源 新仓时点 一小时前净额 六小时净额 及时预测 主项暂停 分类",
            details,
        ),
    }
    result = {
        "profiles": profiles,
        "disposition": "独立复核" if all(decision.values()) else "保留原版",
        "decision": decision,
        "exposure": dict(exposure),
        "symbols": dict(symbols),
        "hours": len(ticks),
        "accounts": count,
    }
    return result, fields


def main():
    plan = read(PLAN)
    require(digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in plan["inputs"].items()), "输入变化")
    spec = plan["design"]
    require(tuple(spec["规则"]) == RULES and spec["间隔"] == 3600, "规则不匹配")
    wallets, received = accounts(spec)
    source = DEST / spec["新快照"] / "collected.json"
    require(read(source)["issued"] > plan["issued_ms"], "新快照在设计之前已采集")
    result, fields = evaluate(wallets, spec, received)
    destination = OUTPUT
    original = OUTPUT / "proof.json"
    if original.exists():
        prior = read(original)
        require(prior["result"] == result and prior["plan"] == KEY, "与前次计算结果不一致")
        require(all(digest(OUTPUT / f) == v for f, v in prior["files"].items()), "原始明细变化")
        destination = OUTPUT / "recheck"
    destination.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, (header, rows) in fields.items():
        path = destination / (name + ".csv")
        write_csv(path, header.split(), rows)
        files[path.name] = digest(path)
    proof = {
        "plan": KEY,
        "source": digest(source),
        "script": digest(Path(__file__)),
        "engine": digest(Path("sim/entry_review.py")),
        "files": files,
        "start": spec["起点"],
        "end": spec["终点"],
        "received": received,
        "result": result,
    }
    if original.exists():
        require(files == prior["files"], "复核的逐行结果发生变化")
    frozen(destination / "proof.json", proof)
    print(result["disposition"], result["decision"])


if __name__ == "__main__":
    main()
