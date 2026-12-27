from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
from typing import Literal

from fastapi import HTTPException
from fastapi.responses import FileResponse, Response

from .forward_view import snapshot

HEADERS = {"Cache-Control": "no-store"}
FIELDS = (
    ("策略编号", "id"),
    ("策略", "name"),
    ("小时", "hours"),
    ("路径数", "count"),
    ("盈利路径", "positive"),
    ("盈利月", "months"),
    ("每小时净收益", "rate"),
    ("最差起点每小时净收益", "low"),
    ("平均最大回撤%", "draw"),
    ("最差最大回撤%", "tail"),
    ("最差日", "day"),
    ("最差小时", "hour"),
    ("平均持仓", "exposure"),
    ("每小时调仓额", "turnover"),
    ("每小时综合交易成本", "cost"),
    ("每小时资金费净支出", "funding"),
    ("扣除各年首要合约后每小时净收益", "without_top"),
    ("扣除各年最佳三日后每小时净收益", "without_days"),
)


def content(root):
    marker = root / "strategy-history.sha256.json"
    if not marker.is_file():
        return None
    try:
        meta = json.loads(marker.read_bytes())
        payload = (root / "strategy-history.json").read_bytes()
        if hashlib.sha256(payload).hexdigest() != meta["sha256"]:
            raise ValueError("历史结果摘要不同")
        source = json.loads(payload)
        active = snapshot(root / "forward-review")
        if source["trial"] != meta["trial"] or active and active[0]["trial"] != source["trial"]:
            raise ValueError("历史数据与模拟模板不同")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise HTTPException(status_code=503, detail="历史结果校验未通过") from exc
    return payload, source


def export(rows, annual):
    buffer = io.StringIO(newline="")
    table = csv.writer(buffer)
    ending = (
        [("首要合约", "leader"), ("该合约净收益", "contribution"), ("最佳起点每小时净收益", "high")]
        if annual
        else [("盈利年", "positive_years"), ("最弱年每小时净收益", "weakest")]
    )
    columns = (*FIELDS, *ending)
    table.writerow(
        ["年度与币池" if annual else "区间", "成交情景", "资金规则", "原配置", *[k for k, _ in columns]]
    )
    for row in rows:
        text = str(row["year"]) + (" 剔除LAB并递补" if row["omit"] else "") if annual else row["scope"]
        table.writerow(
            [
                text,
                "常规" if row["tier"] == "regular" else "压力",
                "盈利复投" if row["invest"] else "固定本金上限",
                "是" if row["official"] else "否",
                *[row[k] for _, k in columns],
            ]
        )
    return buffer.getvalue().encode("utf-8-sig")


def attach(app, root):
    @app.get("/strategy-history.js")
    def script():
        return FileResponse(
            Path(__file__).with_name("static") / "strategy-history.js",
            media_type="text/javascript",
            headers=HEADERS,
        )

    @app.get("/api/strategy-history")
    def result():
        data = content(root)
        if data is None:
            return Response(status_code=204, headers=HEADERS)
        return Response(content=data[0], media_type="application/json", headers=HEADERS)

    @app.get("/api/strategy-history.csv")
    def history_file(phases: Literal["common", "full"], table: Literal["years", "total"], evidence: str):
        data = content(root)
        if data is None:
            raise HTTPException(status_code=404, detail="历史对照尚未发布")
        report = data[1]
        if report["evidence"] != evidence:
            raise HTTPException(status_code=409, detail="历史对照已更新，请刷新后导出")
        payload = export(report[phases][table], table == "years")
        name = f"chainl-history-{phases}-{table}.csv"
        return Response(
            content=payload,
            media_type="text/csv",
            headers={**HEADERS, "Content-Disposition": f'attachment; filename="{name}"'},
        )
