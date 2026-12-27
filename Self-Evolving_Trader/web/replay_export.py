from __future__ import annotations
import csv
import io
import json

from fastapi import HTTPException
from fastapi.responses import Response

NAMES = {
    "relative": "相对收益调仓 · 6 小时",
    "adaptive": "动态多空比例 · 6 小时",
    "schedule": "多空组合 · 48 小时",
}
TABLE = "策略 年度 起始日UTC 结束日UTC（不含） 币池 资金 规则 延迟 自然小时 组合数 平均净收益USDT/小时 配对增量USDT/小时 改善 下降 最低每小时 最高每小时 平均最大回撤% 最差最大回撤% 回撤口径 最差单日 每小时交易成本 每小时资金费净支出 平均名义持仓 平均每小时调仓额 每小时未成交额 成交次数合计 部分成交合计 未成交合计 到期结算合计 最常见的首位贡献合约 首位次数 收益为正月数均值 成交口径 试验摘要".split()
EFFECTS = "策略 年度 起始日UTC 结束日UTC（不含） 币池 费用与延迟 采用持仓信号的环节 组合数 平均净收益USDT/小时 配对增量USDT/小时 28日分块下界 28日分块上界 改善 下降 改善月数 平均最大回撤% 回撤变化（百分点） 最差日 试验摘要".split()


def dates(r):
    y = r["year"]
    end = "2026-12-25" if y == 2026 else f"{y + 1}-01-01"
    return y, f"{y}-01-01", end, "排除 LAB 后递补" if r["excluded"] else "流动性前 20"


def path_row(r):
    weekly = r["kind"] == "schedule"
    cash = "每月重置" if weekly else ("盈利复投" if r["capital"] else "固定上限")
    lag = "全部" if r["lag"] == -1 else f"{r['lag']} 秒"
    return [
        NAMES[r["kind"]],
        *dates(r),
        cash,
        r["name"],
        lag,
        r["hours"],
        r["count"],
        r["rate"],
        r["change"],
        r["better"],
        r["worse"],
        r["low"],
        r["high"],
        r["dd"],
        r["worst_dd"],
        "各组合最差月内回撤" if weekly else "各年独立核算",
        r["day"],
        r["debit"],
        r["funding"],
        r["gross"],
        r["turnover"],
        r["missed_value"],
        r["orders"],
        r["partial"],
        r["missed"],
        r["expired"],
        r["leader"],
        r["leading"],
        r["positive"],
        "同向主动成交量上限为每分钟5%，期末提前42分钟平仓",
    ]


def arm_row(r):
    fee = "常规费率 · 三种延迟" if r["mode"] == "常规" else f"高费用 · {r['mode']} 秒"
    return [
        "固定上限 · 相对收益调仓",
        *dates(r),
        fee,
        r["name"],
        r["count"],
        r["rate"],
        r["change"],
        r["lo"],
        r["hi"],
        r["better"],
        r["worse"],
        r["months"],
        r["dd"],
        r["drift"],
        r["day"],
    ]


PACE = "年度 起始日UTC 结束日UTC（不含） 币池 延迟 规则 模型 周期小时 自然小时 组合数 每小时净收益 最低每小时 最高每小时 盈利组合 盈利月 平均最大回撤% 最差最大回撤% 最差日 每小时交易成本 每小时资金费净支出 平均名义持仓 每小时调仓额 暂缓批次 有效调仓 首位合约 首位净收益 扣除首位后每小时 最佳三日归零后每小时 试验摘要".split()
LIMITS = "年度 起始日UTC 结束日UTC（不含） 币池 费用与延迟 规则 组合数 每小时净收益 配对增量 改善组合 平均最大回撤% 回撤变化（百分点） 最差日 通过跨年检查 试验摘要".split()


def pace_row(r):
    delay = "全部" if r["lag"] == -1 else f"{r['lag']} 秒"
    return [
        *dates(r),
        delay,
        *(
            r[k]
            for k in (
                "name",
                "id",
                "stride",
                "hours",
                "count",
                "rate",
                "low",
                "high",
                "positive",
                "months",
                "dd",
                "worst",
                "day",
                "debit",
                "funding",
                "exposure",
                "turnover",
                "blocked",
                "placed",
                "leader",
                "profit",
                "stripped",
                "trimmed",
            )
        ),
    ]


def limit_row(r):
    delay = "常规费率 · 三种延迟" if r["mode"] == "常规" else f"高费用 · {r['mode']} 秒"
    result = "对照" if r["admitted"] is None else "通过" if r["admitted"] else "未通过"
    return [
        *dates(r),
        delay,
        r["name"],
        r["count"],
        r["rate"],
        r["change"],
        r["better"],
        r["dd"],
        r["drift"],
        r["day"],
        result,
    ]


def attach(app, root):
    def export(part, name, columns, encode):
        path = root / "studies.json"
        data = json.loads(path.read_text(encoding="utf-8")).get("replay") if path.is_file() else None
        if not data or not data.get(part):
            raise HTTPException(status_code=404, detail="此项历史复核尚未完成")
        out = io.StringIO(newline="")
        writer = csv.writer(out)
        writer.writerow(columns)
        packet = data[part]
        nested = isinstance(packet, dict)
        stamp = packet["digest"] if nested else data["digest"]
        for record in packet["rows"] if nested else packet:
            values = [*encode(record), stamp]
            if len(values) != len(columns):
                raise ValueError("复核字段未对齐")
            writer.writerow(values)
        return Response(
            out.getvalue().encode("utf-8-sig"),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{name}"', "Cache-Control": "no-store"},
        )

    @app.get("/api/replay.csv")
    def compare():
        return export("tables", "chainl-replay.csv", TABLE, path_row)

    @app.get("/api/signal-effects.csv")
    def signals():
        return export("arms", "chainl-signal-effects.csv", EFFECTS, arm_row)

    @app.get("/api/position-pace.csv")
    def pace():
        return export("pace", "chainl-position-pace.csv", PACE, pace_row)

    @app.get("/api/weight-limits.csv")
    def limits():
        return export("limits", "chainl-weight-limits.csv", LIMITS, limit_row)
