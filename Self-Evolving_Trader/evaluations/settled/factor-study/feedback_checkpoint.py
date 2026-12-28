from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone, timedelta
from collections import Counter
import csv
import io
import sys
from sim.group_ledger import read, frozen
from sim.feedback import require
from sim.regime_observation import digest
from sim.study_snapshot import table
from microstructure.watch import atomic_json
from feedback_market_sources import HOME, DEST

ROOT = Path("evaluations/live")
OUT = ROOT / "continuation"
ZONE = timezone(timedelta(hours=8))


def local(t):
    return datetime.fromtimestamp(t, ZONE).isoformat(timespec="seconds")


def checked(path, names):
    receipts = read(path / "proof.json")
    require(all(digest(path / k) == receipts["files"][k] for k in names), "压力表未核对")
    return receipts["files"]


def cash_accounts(base, at):
    raw = {}
    for folder, file in [("pilot-controlled", "account"), ("pilot-arrival", "ledger")]:
        snapshots = sorted((ROOT / folder / file).glob("*.json"))
        if not snapshots:
            continue
        path = snapshots[-1]
        info = read(path)
        when = int(path.stem)
        require(info["paper"] and info.get("through", info.get("time")) == when, "账本时刻错误")
        for wallet in info["accounts"]:
            current = wallet["curve"][-1]
            charges = sum(v["fee"] for v in wallet["actions"])
            paid = sum(v["paid"] for v in wallet["payments"])
            realized = sum(v["realized"] for v in wallet["actions"])
            require(
                abs(wallet["original"] - charges - paid + realized - wallet["cash"]) < 1.0e-6,
                "持仓损益不一致",
            )
            key = (
                folder
                + "/"
                + (
                    str(wallet["name"])
                    if folder == "pilot-controlled"
                    else f"{wallet['delay']}-{wallet['scale']}"
                )
            )
            hours = (when - info["start"]) / 3600
            valid = not wallet["issues"] and current["at"] == when
            net = current["net"] - wallet["original"] if valid else None
            raw[key] = dict(
                source=str(path.relative_to(base)),
                sha256=digest(path),
                through=when,
                end=local(when),
                start=info["start"],
                hours=hours,
                net=net,
                rate=net / hours if valid and hours else None,
                equity=current["net"] if valid else None,
                fee=charges,
                earnings=realized,
                funding=-paid,
                reserve=current["reserve"],
                positions=sorted(wallet["positions"]),
                trades=len(wallet["actions"]),
                rejections=len(wallet["misses"]),
                unresolved=len(wallet["issues"]),
            )
    return raw


def selected_studies():
    result = []
    for n in (132, 135):
        folder = HOME / ("observed-cost-132" if n == 132 else "gain-concentration-135")
        file = "profiles.csv" if n == 132 else "accounts.csv"
        if not (folder / file).is_file():
            continue
        rows = table(folder, file, checked(folder, [file]))
        for r in rows:
            if n == 132:
                if any(
                    float(r[k]) != v
                    for k, v in {
                        "起始年": 2023,
                        "入场": 15,
                        "递补": 0,
                        "剔除": 0,
                        "止损等待": 1,
                        "参与": 0.01,
                        "追加成本": 0,
                        "费用标志": 0,
                    }.items()
                ):
                    continue
                result.append(
                    dict(
                        study=132,
                        size=float(r["上限"]),
                        rule=int(r["规则"]),
                        net=float(r["净收益"]),
                        rate=float(r["每小时"]),
                        drawdownPct=float(r["回撤"]),
                        dayLoss=float(r["最大日损"]),
                        afterDrop10=float(r["去十日"]),
                    )
                )
            elif all(float(r[k]) == v for k, v in {"四年": 1, "入场": 15, "高费": 0, "递补": 0}.items()):
                result.append(
                    dict(
                        study=135,
                        size=float(r["规模"]),
                        net=float(r["新利润"]),
                        rate=float(r["新时均"]),
                        delta=float(r["净增量"]),
                        drawdownPct=float(r["新回撤"]),
                        dayLoss=float(r["新日损"]),
                        incrementAfterDrop10=float(r["去十"]),
                    )
                )
    return result


def losses(folder, proof):
    per = {}
    signals = table(folder, "positions.csv", proof)
    for row in signals:
        if not row["收益"]:
            continue
        key = row["来源"], row["账户"], int(row["时刻"])
        if key not in per or float(row["收益"]) < per[key][1]:
            per[key] = row["合约"], float(row["收益"])
    for row in table(folder, "instruments.csv", proof):
        key = row["来源"], row["账户"], int(row["时刻"])
        if key not in per or float(row["净额"]) < per[key][1]:
            per[key] = row["合约"], float(row["净额"])
    cases = []
    for r in table(folder, "windows.csv", proof):
        if r["结果"] not in ("亏损", "待核对"):
            continue
        t = int(r["开始"])
        s = r["来源"], r["账户"], t
        worst = per.get(s, ("", None))
        category = r["证据"]
        if category == "价格与执行尚待分解":
            category = "原持仓估值下行" if int(r["成交数"]) == 0 else "成交与持仓因素待分解"
        action = {
            "原持仓估值下行": "检验保留和提前退出",
            "计入手续费后转亏": "对照同量延迟或减少换手",
            "资料未齐": "隔离并补充行情",
        }.get(category, "对照持有、减少仓位及成交时点")
        cases.append(
            [
                s[0],
                s[1],
                local(t),
                local(int(r["结束"])),
                r["净收益"],
                r["手续费"],
                r["资金费"],
                r["成交数"],
                worst[0],
                worst[1],
                category,
                action,
            ]
        )
    return cases


def table_bytes(header, records):
    payload = io.StringIO()
    writer = csv.writer(payload)
    writer.writerow(header.split())
    writer.writerows(records)
    return payload.getvalue().encode("utf-8-sig")


def append_once(f, body):
    if not f.exists():
        with f.open("xb") as out:
            out.write(body)
    require(f.read_bytes() == body, "输出冲突，不覆盖")


def capture(label):
    if not label.replace("-", "").isalnum():
        raise ValueError("批次名称不合规")
    root = DEST / label / "results"
    verified = read(root / "proof.json")
    require(all(digest(root / k) == h for k, h in verified["files"].items()), "反馈数据变动")
    venue = read(root / "demo.json")
    require(abs(venue["settled"] - sum(venue["contributions"].values())) < 1.0e-7, "模拟成交分项不符")
    losses_list = losses(root, verified["files"])
    folder = OUT / label
    folder.mkdir(exist_ok=True, parents=True)
    bad = folder / "losses.csv"
    append_once(
        bad,
        table_bytes(
            "来源 账户 开始北京时间 结束北京时间 净收益 手续费 资金费 成交笔数 最弱合约 最弱合约净收益 观察原因 复核方案",
            losses_list,
        ),
    )
    ledger = cash_accounts(Path("evaluations"), verified["through"])
    fixed = selected_studies()
    active = verified["through"]
    frames = []
    for f in sorted(
        [*(ROOT / "recheck-quotes").glob("*/grade-*.json"), *(ROOT / "feedback-step").glob("grade-*.json")]
    ):
        v = read(f)
        if v.get("through", v.get("end")) > active:
            continue
        frames.append(
            dict(
                file=str(f),
                sha256=digest(f),
                at=v["at"],
                until=v.get("through", v.get("end")),
                rows=[
                    dict(
                        rule=r["name"],
                        net=r["net"],
                        perHour=r["rate"],
                        changed=r.get("changed"),
                        increment=r.get("increment"),
                        issues=len(r["issues"]),
                    )
                    for r in v["profiles"]
                ],
            )
        )
    venue_alerts = [
        i for i in venue["checks"] if i["kind"] in ("放弃", "信号拒绝", "保护检查中止", "停止新增")
    ]
    plan = [
        dict(
            state="验证",
            rule="仅使用成交回执中的均价、计价额或成交明细",
            evidence="启动测试曾缺少均价，已完成交易所复查与保护单复测",
            test="下单后复核保护数量、保护价和仓位，状态未知不重发",
        ),
        dict(
            state="研究",
            rule="盘口不满足时不追价",
            evidence=venue_alerts,
            test="比较跳过、限定一次复核和保留原意向的同一时点净增量，检查与模拟盘差额",
        ),
        dict(
            state="保留对照",
            rule="过去二十四小时亏损后不机械减仓",
            evidence="按真实成交路径比较后，固定数量占优",
            test="复核持仓期利润回吐和不同波动状态，排除关键交易后再检验",
        ),
        dict(
            state="待验证",
            rule="盈利后暂停新开一轮",
            evidence=[r for r in fixed if r["study"] == 135],
            test="不能直接采用。剔除最佳增量日后收益反号，优先增加不重叠窗口",
        ),
        dict(
            state="不启动实盘",
            rule="真实资金必须另外明确授权",
            evidence="模拟盘权限仅限本次约定的合约、时间、额度",
            test="先核对成交成本、按实际资金的风险、所有未结头寸和独立期结果",
        ),
    ]
    peak = HOME / "holding-return-137"
    if (peak / "proof.json").is_file():
        test = table(peak, "profiles.csv", checked(peak, ["profiles.csv"]))
        for r in test:
            if r["名单"] != "0" or r["开始年"] != "2023" or r["高费"] != "0" or r["递补机会"] != "1":
                continue
            if (float(r["规模"]), int(r["动作"]), float(r["盈幅"])) not in (
                (1.0, 2, 0.02),
                (1.0, 2, 0.04),
                (2.0, 3, 0.12),
            ):
                continue
            fixed.append(
                dict(
                    study=137,
                    size=float(r["规模"]),
                    mode=int(r["动作"]),
                    move=float(r["盈幅"]),
                    net=float(r["净收益"]),
                    rate=float(r["每小时"]),
                    delta=float(r["增量"]),
                    drawdownPct=float(r["回撤"]),
                    dayLoss=float(r["日损"]),
                    triggered=int(float(r["触发"])),
                )
            )
        plan.append(
            dict(
                state="待验证",
                rule="浮盈回吐与主动买卖量变化",
                evidence=[r for r in fixed if r["study"] == 137],
                test="2%后回吐一半的规则已淘汰。4%和12%版本需严格检查2022年、正收益集中度、同一资金上限和补仓影响。",
            )
        )
    ids = [
        str(root / f)
        for f in (
            "proof.json",
            "windows.csv",
            "recommendations.csv",
            "timing.csv",
            "fills.csv",
            "positions.csv",
            "quotes.csv",
            "instruments.csv",
            "prior.csv",
            "demo.json",
            "opinions.json",
        )
    ]
    report = dict(
        label=label,
        at=active,
        asOf=local(active),
        source=digest(root / "proof.json"),
        venue=venue,
        accounts=ledger,
        studies=fixed,
        comparisons=frames,
        strategies=sum(verified["counts"].values()),
        intervals=verified["tables"]["windows"],
        losses=Counter(r[-2] for r in losses_list),
        files=ids,
        authorizedUntil=local(1798440300),
        realTrading=False,
    )
    frozen(folder / "review.json", report)
    frozen(folder / "next.json", plan)
    hashes = {p.name: digest(p) for p in [bad, folder / "review.json", folder / "next.json"]}
    frozen(
        folder / "verified.json", dict(label=label, at=active, files=hashes, script=digest(Path(__file__)))
    )
    current = OUT / "LATEST.json"
    if not current.exists() or read(current)["through"] <= active:
        atomic_json(
            current,
            dict(
                through=active,
                asOf=local(active),
                label=label,
                folder=str(folder),
                review=str(folder / "review.json"),
                losses=str(bad),
                next=str(folder / "next.json"),
                index=digest(folder / "verified.json"),
                source=str(root),
            ),
        )
    print(
        "归档", label, report["strategies"], report["intervals"], len(losses_list), len(frames), venue["net"]
    )


if __name__ == "__main__":
    capture(sys.argv[1])
