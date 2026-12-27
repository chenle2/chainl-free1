from __future__ import annotations

import csv
import io
import hashlib
import json
from pathlib import Path

from fastapi import HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, Response

from sim.basket import utc
from sim.recent import standings

HEADERS = {"Cache-Control": "no-store"}
COLUMNS = (
    "group",
    "capital",
    "net",
    "rate",
    "drawdown",
    "last",
    "positions",
    "orders",
    "fees",
    "funding",
    "leader",
    "positive",
    "laggard",
    "negative",
    "combined",
)
LABELS = (
    "账户",
    "本金 USDT",
    "净收益 USDT",
    "每小时净收益 USDT",
    "最大回撤 %",
    "最后一小时净收益",
    "期初持仓数",
    "成交笔数",
    "手续费",
    "资金费净支出",
    "正贡献最大合约",
    "正贡献",
    "负贡献最大合约",
    "负贡献",
    "两小时合计段数",
)


def export(data):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(
        ["开始 UTC", "结束 UTC", "自然小时", *LABELS, "相同持仓成交与损益的账户", "缺少排名的原因"]
    )
    period = [utc(data["first"]), utc(data["through"]), data["hours"]]
    for row in data["rows"]:
        others = [v for v in row["same"] if v != row["group"]]
        writer.writerow([*period, *(row[k] for k in COLUMNS), " ".join(others), None])
    for item in data["missing"]:
        writer.writerow([*period, item["group"], *([None] * len(COLUMNS)), item["reason"]])
    return stream.getvalue().encode("utf-8-sig")


def load(root, hours):
    try:
        data = standings(root, hours)
        if not data:
            return None
        body = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
        return dict(data, revision=hashlib.sha256(body).hexdigest())
    except (KeyError, ValueError, TypeError, OverflowError, OSError) as error:
        raise HTTPException(
            status_code=409, detail="账户结算数据不完整，请在更新后重试", headers=HEADERS
        ) from error


def attach(app, root):
    @app.get("/recent.js")
    def script():
        return FileResponse(
            Path(__file__).with_name("static") / "recent.js",
            media_type="application/javascript",
            headers=HEADERS,
        )

    @app.get("/api/recent")
    def current(hours: int = Query(24, ge=1, le=168)):
        data = load(root, hours)
        if data is None:
            return Response(status_code=204, headers=HEADERS)
        return JSONResponse(content=data, headers=HEADERS)

    @app.get("/api/recent.csv")
    def download(hours: int = Query(24, ge=1, le=168), revision: str | None = None):
        data = load(root, hours)
        if data is None:
            raise HTTPException(status_code=404, detail="尚无已结算数据", headers=HEADERS)
        if revision is not None and revision != data["revision"]:
            raise HTTPException(status_code=409, detail="数据已更新，请刷新排名后再导出", headers=HEADERS)
        name = f"chainl-recent-{data['through']}-{hours}h.csv"
        return Response(
            content=export(data),
            media_type="text/csv",
            headers={**HEADERS, "Content-Disposition": f'attachment; filename="{name}"'},
        )
