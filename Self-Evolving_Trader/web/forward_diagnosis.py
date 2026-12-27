from __future__ import annotations

import json
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse, Response

from .forward_view import content, snapshot

EXPORTS = ("effects.csv", "reviews.csv")
HEADERS = {"Cache-Control": "no-store"}


def current(root):
    directory = root / "forward-diagnosis"
    marker = directory / "latest.json"
    if not marker.is_file():
        return None
    try:
        link = json.loads(marker.read_bytes())
        t = link["through"]
        if type(t) is not int or t <= 0 or t % 3600:
            raise ValueError("无效时点")
        store = directory / "snapshots" / str(t)
        raw = content(store / "summary.json", link["sha256"])
        result = json.loads(raw)
        active = snapshot(root / "forward-review")
        if not active or result["trial"] != active[0]["trial"] or result["first"] != active[0]["first"]:
            raise ValueError("来源不同")
        if (
            result["through"] != t
            or t > active[0]["through"]
            or t - result["first"] != result["hours"] * 3600
        ):
            raise ValueError("数据时点有误")
        expected = {
            (row["id"], start) for row in active[0]["rows"] for start in range(result["first"], t, 3600)
        }
        keys = {(r["account"], r["start"]) for r in result["rows"]}
        if keys != expected or len(keys) != len(result["rows"]) or set(result["files"]) != set(EXPORTS):
            raise ValueError("数据未对齐")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise HTTPException(status_code=503, detail="本轮复盘与模拟记录不一致") from exc
    return raw, result, store


def attach(app, root):
    @app.get("/forward-diagnosis.js")
    def script():
        return FileResponse(
            Path(__file__).with_name("static") / "forward-diagnosis.js",
            media_type="text/javascript",
            headers=HEADERS,
        )

    @app.get("/api/forward-diagnosis")
    def report():
        view = current(root)
        if not view:
            return Response(status_code=204, headers=HEADERS)
        return Response(content=view[0], media_type="application/json", headers=HEADERS)

    @app.get("/api/forward-diagnosis/{file}")
    def download(file: str, through: int):
        if file not in EXPORTS:
            raise HTTPException(status_code=404, detail="没有对应附件")
        data = current(root)
        if not data:
            raise HTTPException(status_code=404, detail="尚未发布复盘")
        _, view, folder = data
        if through != view["through"]:
            raise HTTPException(status_code=409, detail="复盘有更新，请刷新后下载")
        body = content(folder / file, view["files"][file])
        name = f"chainl-attribution-{through}-{file}"
        return Response(
            content=body,
            media_type="text/csv",
            headers={**HEADERS, "Content-Disposition": f'attachment; filename="{name}"'},
        )
