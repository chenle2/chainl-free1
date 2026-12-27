from __future__ import annotations
from hashlib import sha256
import json
from pathlib import Path
from fastapi import HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response

from .validation_board import HEADERS, records
from sim.risk_snapshot import AMOUNTS, LAGS, STRATEGIES


def payload_at(path, through):
    envelope = json.loads(path.read_bytes())
    data = envelope["data"]
    if not isinstance(data, str) or sha256(data.encode()).hexdigest() != envelope["checksum"]:
        raise ValueError("风险资料摘要不符")
    body = json.loads(data)
    if body["through"] != through:
        raise ValueError("截止时间不符")
    portion = body["forward"]
    live = portion["accounts"]
    hours = portion["hours"]
    if not (
        0 <= hours <= 6
        and portion["stop"] == portion["start"] + 21600
        and portion["start"] + hours * 3600 == through
    ):
        raise ValueError("跟踪时间与模拟记录不符")
    needed = {(i, d, re) for i in STRATEGIES for d in (0, 180, 600) for re in (0, 1)} if hours else set()
    active = {(r["code"], r["delay"], r["reinvest"]) for r in live}
    if active != needed or len(live) != len(needed) or any(len(r["series"]) != hours for r in live):
        raise ValueError("账户或小时数据不全")
    targets = {(a, d) for a in AMOUNTS for d in LAGS}
    rows = body["history"]["accounts"]
    if (
        {(r["cap"], r["delay"]) for r in rows} != targets
        or len(rows) != len(targets)
        or any(len(r["rolling"]) != 36 for r in rows)
    ):
        raise ValueError("仓位上限与历史记录不全")
    if not body["history"]["daily"] or len(body["incident"]) != 24 or len(body["protection"]) != 52:
        raise ValueError("复盘资料不全")
    incidents = {(r["cap"], r["delay"], r["start"]) for r in body["incident"] if len(r["legs"]) == 20}
    if incidents != {
        (c, d, k) for c in (1000, 2500, 5000, 10000) for d in LAGS for k in ("2023-01", "2025-07", "2025-10")
    }:
        raise ValueError("事件样本不完整")
    guards = {
        (r["cap"], r["delay"], r["action"], r["wait"]) for r in body["protection"] if len(r["path"]) == 20
    }
    if guards != {
        (c, d, a, w)
        for c in (2500, 10000)
        for d in LAGS
        for a in (0, 1, 2, 7, 10)
        for w in (1, 3, 10)
        if a or w == 1
    }:
        raise ValueError("保护方案不完整")
    json.dumps(body, allow_nan=False)
    return body


def attach(app, root):
    directory = root / "pressure-review" / "risk-board"
    static = Path(__file__).with_name("static")

    @app.get("/risk")
    def page():
        return FileResponse(static / "risk.html", media_type="text/html", headers=HEADERS)

    @app.get("/risk.js")
    def script():
        return FileResponse(static / "risk.js", media_type="application/javascript", headers=HEADERS)

    @app.get("/api/risk")
    def current(through: int | None = None, download: bool = False):
        try:
            stamps = records(directory)
            if not stamps:
                raise HTTPException(status_code=503, detail="尚无已核验的风险复盘")
            stamp = stamps[-1] if through is None else through
            if stamp not in stamps:
                raise HTTPException(status_code=404, detail="复核时点不存在")
            payload = payload_at(directory / f"{stamp}.json", stamp)
            if download:
                return Response(
                    content=json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2),
                    media_type="application/json",
                    headers={
                        **HEADERS,
                        "Content-Disposition": f'attachment; filename="chainl-risk-{stamp}.json"',
                    },
                )
            return JSONResponse(content=dict(**payload, times=stamps), headers=HEADERS)
        except (OSError, TypeError, KeyError, ValueError, OverflowError) as exc:
            raise HTTPException(status_code=503, detail="风险复盘未通过完整性检查") from exc
