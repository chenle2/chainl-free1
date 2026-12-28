from __future__ import annotations

import argparse
import csv
import hashlib
import io
from contextlib import closing
from functools import lru_cache
import json
import math
from pathlib import Path
import sqlite3
import time

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, Response
import uvicorn

from sim.paper import liquidation
from sim.basket import utc
from sim.valuation_intervals import combined_periods, daily_records, totals
from .forward_diagnosis import attach as attach_diagnosis
from .forward_view import attach as attach_forward
from .fund_comparison import attach as attach_funds
from .history_view import attach as attach_history
from .loss_review import attach as attach_loss_review
from .recent import attach as attach_recent
from .replay_export import attach as attach_replay_export
from .research_view import attach as attach_research
from .validation_board import attach as attach_validation
from .risk_board import attach as attach_risk
from .pilot_board import attach as attach_pilot


def read(path):
    return json.loads(path.read_text("utf-8"))


def curves(root, stamp):
    path = root / "quotes.sqlite3"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=3)) as db:
        rows = db.execute(
            """SELECT symbol,ts/300000 AS bucket,avg(price) FROM quotes
                          WHERE ts>=? GROUP BY symbol,bucket ORDER BY bucket""",
            (stamp - 21600000,),
        )
        out = {}
        for symbol, _, px in rows:
            out.setdefault(symbol, []).append(px)
    return out


@lru_cache(maxsize=32)
def historical_summary(path, modified):
    raw = read(path)
    if "positive_days" in raw:
        raw["daily_positive"] = raw["positive_days"]
    return {
        k: raw[k]
        for k in (
            "first_utc",
            "end_utc",
            "net_pct",
            "drawdown_pct",
            "daily_positive",
            "days",
            "usdt_per_hour",
        )
        if k in raw
    }


@lru_cache(maxsize=16)
def holdout_summary(path, modified):
    report = read(path)
    fields = ("net_pct", "drawdown_pct", "daily_positive", "days", "best_five_hours", "five_hour_hits")
    return dict(
        first_utc=report["first_utc"],
        end_utc=report["end_utc"],
        model=report["model"],
        cases={k: {field: row[field] for field in fields} for k, row in report["scenarios"].items()},
    )


def ranked_prices(root, live, prices):
    stamp = live["asof_ms"]
    cutoff = stamp - 3600000
    path = root / "quotes.sqlite3"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=3)) as db:
        prior = dict(
            db.execute(
                "SELECT symbol, price FROM quotes WHERE ts = (SELECT MAX(ts) FROM quotes WHERE ts BETWEEN ? AND ?)",
                (cutoff - 45000, cutoff),
            )
        )
    rows = []
    for rank, name in enumerate(live["ranked"]["perp"], 1):
        if name not in live["quotes"]:
            continue
        px, bid, ask, *_ = live["quotes"][name]
        tick = live["rules"][name]["tick"]
        rows.append(
            dict(
                rank=rank,
                symbol=name,
                price=px,
                tick=tick,
                bid=bid,
                ask=ask,
                change=100 * (px / prior[name] - 1) if prior.get(name) else None,
                spread=10000 * (ask - bid) / px,
                trend=prices.get(name, []),
            )
        )
    return rows


@lru_cache(maxsize=64)
def strategy_parameters(path, digest, modified):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        return None
    model = json.loads(raw)
    rules = model.get("spec", {})
    if rules.get("kind") != "rate":
        return None
    direction = model.get("direction")
    signal = None
    if direction:
        signal = dict(
            threshold=direction["threshold"],
            net_short=direction["net_short"],
            check=direction["config"]["stride"],
            horizon=direction["config"]["horizon"],
            first=bool(direction.get("before_selloff")),
        )
    return dict(
        reinvest=bool(model.get("reinvest")),
        check=rules["members"][0].get("entry_hours"),
        neutral=model.get("neutral", {}).get("share"),
        adaptive=model.get("neutral", {}).get("adaptive"),
        neutral_stride=model.get("neutral", {}).get("stride"),
        relative_share=model.get("relative_share"),
        cycle=model.get("market_cycle"),
        limits=model.get("short_guard"),
        selloff=model.get("selloff"),
        signal=signal,
    )


def status(root, group):
    live = read(root / "quotes.json")
    path = root / group / "paper.json"
    paper = read(path)
    model = path.with_name("model.json")
    policy = strategy_parameters(model, paper["model"], model.stat().st_mtime_ns) if model.is_file() else None
    names = list(paper["positions"])
    quotes = live["quotes"]
    prices = curves(root, live["asof_ms"])
    now = time.time_ns() // 1000000
    hours = paper["hours"]
    combined = combined_periods(root / group, paper)
    covered = sum(not item["invalid"] for item in hours) + 2 * len(combined)
    costs = paper["scenario"]["costs"]
    positions = paper["positions"]
    last = (paper.get("mark") or {}).get("nav", {})
    rows = []
    for s in names:
        tick = quotes.get(s)
        pos = positions[s]
        valid = not pos["qty"] or (tick and now - live["asof_ms"] < 45000 and now - tick[5] <= 240000)
        nav = liquidation(pos, tick, costs) if valid else None
        current = nav - last[s] if nav is not None and last.get(s) is not None else None
        rows.append(
            dict(
                symbol=s,
                price=tick[0] if tick else None,
                tick=live["rules"][s]["tick"] if s in live["rules"] else None,
                direction=pos["qty"],
                nav=nav,
                current=current,
                spread=round((tick[2] - tick[1]) / tick[0] * 10000, 2) if tick else None,
                realized=pos["realized"],
                per_hour=(
                    (
                        sum(h["pnl"][s] for h in hours if not h["invalid"])
                        + math.fsum(block["by_symbol"][s] for block in combined)
                    )
                    / len(hours)
                    if hours and covered == len(hours)
                    else None
                ),
                fills=pos["fills"],
                recent=[h["pnl"].get(s) for h in hours[-5:]],
                trend=prices.get(s, []),
                quote_age=round((now - tick[5]) / 1000) if tick else None,
            )
        )
    active = [r for r in rows if r["direction"]]
    nominal = [r["price"] * r["direction"] for r in active if r["price"] and r["nav"] is not None]
    gross = sum(abs(v) for v in nominal) if len(nominal) == len(active) else None
    exposure = sum(nominal) if len(nominal) == len(active) else None
    reports = {}
    for category in ("test", "stress", "minutes", "later"):
        report = root / group / (category + ".json")
        if report.is_file():
            reports[category] = historical_summary(report, report.stat().st_mtime_ns)
    holdout = None
    report = root / group / "holdout.json"
    if report.is_file():
        data = holdout_summary(report, report.stat().st_mtime_ns)
        if data["model"] == paper["model"]:
            holdout = data
    evidence = root / group / "audit.json"
    audit = read(evidence) if evidence.is_file() else None
    if audit and audit["model"] != paper["model"]:
        audit = None
    lag = (paper.get("pending") or {}).get("lag", 0)
    return dict(
        holdout=holdout,
        policy=policy,
        audit=audit,
        group=group,
        reports=reports,
        stale_engine=now // 1000 > paper["next"] + lag + 120,
        hourly_totals=[
            dict(
                end=h["end"],
                net=sum(h["pnl"].values()) if not h["invalid"] else None,
                positive=sum(v > 1e-9 for v in h["pnl"].values()),
                five=h["five"],
                realized=sum(h["realized"].values()) if not h["invalid"] else None,
            )
            for h in hours[-48:]
        ],
        version=paper["model"][:10],
        asof=live["asof_ms"],
        age=(now - live["asof_ms"]) / 1000,
        first=paper["first"],
        next=paper["next"],
        fixed_since=live["fixed_since_ms"],
        ranked=live["ranked"]["perp"],
        price_rank=ranked_prices(root, live, prices),
        gross=gross,
        exposure=exposure,
        universe="liquidity" if paper.get("rate") else "price",
        rows=rows,
        completed=len(hours),
        combined=[{k: v for k, v in block.items() if k != "by_symbol"} for block in combined],
        valuation_sources=paper.get("valuation_sources", {}),
        valid=sum(not h["invalid"] for h in hours),
        period_ends=[h["end"] for h in hours[-5:]],
        capital=paper.get("capital", 10000.0),
        fees=sum(p["fees"] for p in positions.values()),
        funding=sum(p["funding"] for p in positions.values()),
        days=daily_records(paper, combined)[-31:],
        scenario=paper["scenario"],
        pending_funding=paper.get("deferred") is not None,
        trades=paper["trades"][-40:],
    )


def hour_metrics(state):
    pnl, peak, dd = 0.0, 0.0, 0.0
    rows = {}
    valid = 0
    dollars = state.get("capital", 10000.0)
    for i, h in enumerate(state["hours"]):
        if h["start"] != state["first"] + 3600 * i or h["end"] != h["start"] + 3600:
            continue
        if h["invalid"] or set(h["pnl"]) != set(state["positions"]):
            continue
        value = sum(h["pnl"].values())
        if not math.isfinite(value):
            continue
        pnl += value
        peak = max(peak, pnl)
        dd = max(dd, (peak - pnl) / (dollars + peak))
        rows[h["start"]] = value
        valid += 1
    length = len(state["hours"])
    complete = length > 0 and valid == length
    latest = state["first"] + (length - 1) * 3600
    return dict(
        complete=valid,
        missing=length - valid,
        last=rows.get(latest),
        sum=pnl if complete else None,
        rate=pnl / length if complete else None,
        bps=10000 * pnl / dollars / length if complete else None,
        drawdown=100 * dd if complete else None,
        positions=sum(bool(p["qty"]) for p in state["positions"].values()),
        series=rows,
    )


def comparisons(root, groups):
    summaries = []
    for name in groups:
        state = read(root / name / "paper.json")
        end = state["first"] + len(state["hours"]) * 3600
        summaries.append(
            dict(
                group=name,
                begin=state["first"],
                end=end,
                capital=state.get("capital", state["scenario"]["notional"] * len(state["positions"])),
                **hour_metrics(state),
                combined=combined_periods(root / name, state),
            )
        )
    participating = [row for row in summaries if row["end"] > row["begin"]]
    first = max((s["begin"] for s in participating), default=0)
    stop = min((s["end"] for s in participating), default=0)
    common = range(first, stop, 3600)
    for row in summaries:
        points = row.pop("series")
        matched = bool(common) and all(t in points for t in common)
        row["shared"] = len(common) if matched else 0
        row["shared_start"] = first if matched else None
        row["shared_end"] = stop if matched else None
        row["shared_rate"] = sum(points[t] for t in common) / len(common) if matched else None
        periods = row.pop("combined")
        row["combined_count"] = len(periods)
        if not periods or len(periods) * 2 != row["missing"]:
            continue
        durations = range(row["begin"], row["end"], 3600)
        pnl = [points.get(t) for t in durations]
        capital = row["capital"]
        net, rate, dd = totals(pnl, periods, 0, len(pnl), capital)
        row.update(sum=net, rate=rate, drawdown=dd, bps=rate * 10000 / capital)
        if not common or any(b["start"] < first < b["end"] or b["start"] < stop < b["end"] for b in periods):
            continue
        offset = (first - row["begin"]) // 3600
        _, shared_rate, _ = totals(pnl, periods, offset, len(common), capital)
        row.update(shared_rate=shared_rate, shared=len(common), shared_start=first, shared_end=stop)
    return sorted(
        summaries, key=lambda x: (x["shared_rate"] is not None, x["shared_rate"] or 0), reverse=True
    )


def comparison_csv(rows):
    out = io.StringIO(newline="")
    table = csv.writer(out)
    table.writerow(
        [
            "账户",
            "起始本金 USDT",
            "开始 UTC",
            "结算至 UTC",
            "有效小时",
            "缺失小时",
            "持仓数",
            "上小时净收益 USDT",
            "累计净收益 USDT",
            "每小时净收益 USDT",
            "每小时净收益 基点",
            "最大回撤 %",
            "共同起点 UTC",
            "共同终点 UTC",
            "共同小时数",
            "同期每小时 USDT",
        ]
    )
    for item in rows:
        table.writerow(
            [
                item["group"],
                item["capital"],
                utc(item["begin"]),
                utc(item["end"]) if item["end"] > item["begin"] else "",
                item["complete"],
                item["missing"],
                item["positions"],
                item["last"],
                item["sum"],
                item["rate"],
                item["bps"],
                item["drawdown"],
                utc(item["shared_start"]) if item["shared"] else "",
                utc(item["shared_end"]) if item["shared"] else "",
                item["shared"],
                item["shared_rate"],
            ]
        )
    return out.getvalue().encode("utf-8-sig")


def hourly_csv(state):
    return interval_csv(state, [])


def interval_csv(state, periods):
    out = io.StringIO(newline="")
    table = csv.writer(out)
    table.writerow(
        [
            "开始时间 UTC",
            "结束时间 UTC",
            "数据完整",
            "合约",
            "小时净收益 USDT",
            "已实现收益变化 USDT",
            "该合约累计净收益 USDT",
            "该合约每小时平均净收益 USDT",
            "两小时合计起点 UTC",
            "两小时合计净收益 USDT",
        ]
    )
    total = dict.fromkeys(state["positions"], 0.0)
    endings = {p["end"]: p for p in periods}
    missing = 0
    for i, h in enumerate(state["hours"], 1):
        block = endings.get(h["end"])
        missing += int(h["invalid"]) - (2 if block else 0)
        for s in total:
            value = h["pnl"].get(s) if not h["invalid"] else None
            joint = block["by_symbol"][s] if block else None
            total[s] += (value or 0.0) + (joint or 0.0)
            table.writerow(
                [
                    utc(h["start"]),
                    utc(h["end"]),
                    "否" if h["invalid"] else "是",
                    s,
                    value,
                    h["realized"].get(s),
                    total[s] if not missing else None,
                    total[s] / i if not missing else None,
                    utc(block["start"]) if block else None,
                    joint,
                ]
            )
    return out.getvalue().encode("utf-8-sig")


def export_intervals(folder):
    state = read(folder / "paper.json")
    return interval_csv(state, combined_periods(folder, state))


def default_group(groups):
    return next((name for name in ("rate-short", "rate", "hour-v5", "hour-v1") if name in groups), "")


def create_app(root):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    attach_research(app, root)
    attach_forward(app, root)
    attach_diagnosis(app, root)
    attach_funds(app, root)
    attach_history(app, root)
    attach_loss_review(app, root)
    attach_validation(app, root)
    attach_risk(app, root)
    attach_pilot(app, root)
    attach_recent(app, root)
    attach_replay_export(app, root)

    @app.get("/api/studies")
    def studies():
        summary = root / "studies.json"
        if not summary.is_file():
            return Response(status_code=204, headers={"Cache-Control": "no-store"})
        return Response(
            summary.read_bytes(), media_type="application/json", headers={"Cache-Control": "no-store"}
        )

    @app.get("/")
    def index():
        return FileResponse(
            Path(__file__).with_name("static") / "monitor.html", headers={"Cache-Control": "no-store"}
        )

    paired = root / "synchronized"

    def trial_file(name):
        path = paired / name
        if not path.is_file() or not (paired / "status.json").is_file():
            return JSONResponse(dict(error="同步模拟尚未生成结果"), status_code=404)
        return FileResponse(
            path,
            media_type="text/csv",
            filename="synchronized-" + name,
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/synchronized.csv")
    def synchronized():
        return trial_file("summary.csv")

    @app.get("/api/synchronized-hours.csv")
    def synchronized_hours():
        return trial_file("hourly.csv")

    @app.get("/api/watch")
    def watch(group: str = ""):
        groups = sorted(p.parent.name for p in root.glob("*/paper.json"))
        if not group:
            group = default_group(groups)
        if group not in groups:
            return JSONResponse(dict(error="无此模拟账户", groups=groups), status_code=404)
        result = status(root, group)
        result["groups"] = groups
        result["comparisons"] = comparisons(root, groups)
        if (paired / "status.json").is_file():
            result["synchronized"] = read(paired / "status.json")
        return JSONResponse(result, headers={"Cache-Control": "no-store"})

    @app.get("/api/summary.csv")
    def summary():
        groups = sorted(p.parent.name for p in root.glob("*/paper.json"))
        return Response(
            comparison_csv(comparisons(root, groups)),
            media_type="text/csv",
            headers={
                "Content-Disposition": 'attachment; filename="chainl-accounts.csv"',
                "Cache-Control": "no-store",
            },
        )

    @app.get("/api/costs.csv")
    def costs(group: str = "", aligned: bool = False):
        from sim.attribution import FIELDS, compare

        directory = paired if aligned else root
        groups = sorted(p.parent.name for p in directory.glob("*/paper.json"))
        if group and group not in groups:
            return JSONResponse(dict(error="无此模拟账户"), status_code=404)
        try:
            overview, detail = compare(directory, groups, None, None)
        except (ValueError, FileNotFoundError):
            return JSONResponse(dict(error="共同结算时段或成本记录不完整"), status_code=409)
        output = io.StringIO(newline="")
        writer = csv.writer(output)
        if group:
            writer.writerow(["账户", "合约", *FIELDS])
            writer.writerows(row for row in detail if row[0] == group)
        else:
            writer.writerow(["账户", *FIELDS])
            writer.writerows(overview)
        filename = f"{group}-costs.csv" if group else "chainl-costs.csv"
        if aligned:
            filename = "synchronized-" + filename
        return Response(
            output.getvalue().encode("utf-8-sig"),
            media_type="text/csv",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Cache-Control": "no-store",
            },
        )

    @app.get("/api/hourly.csv")
    def export(group: str = ""):
        if not group:
            group = default_group({p.parent.name for p in root.glob("*/paper.json")})
        if group not in {path.parent.name for path in root.glob("*/paper.json")}:
            return JSONResponse(dict(error="无此模拟账户"), status_code=404)
        return Response(
            export_intervals(root / group),
            media_type="text/csv",
            headers={
                "Content-Disposition": f'attachment; filename="{group}-hourly.csv"',
                "Cache-Control": "no-store",
            },
        )

    @app.get("/healthz")
    def health():
        live = read(root / "quotes.json")
        age = time.time() - live["asof_ms"] / 1000
        good = age < 45 and not live["missing"]
        return JSONResponse(
            dict(healthy=good, age=age, missing=live["missing"]), status_code=200 if good else 503
        )

    return app


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, required=True)
    cli.add_argument("--port", type=int, default=8777)
    args = cli.parse_args()
    uvicorn.run(create_app(args.state), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
