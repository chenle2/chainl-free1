from __future__ import annotations

import json
import math
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse, Response

from .forward_view import content

ARTIFACTS = ("history.csv", "early.csv", "simulation.csv", "coverage.csv")
HEADERS = {"Cache-Control": "no-store"}
STRATEGIES = ("regime-half", "relative-ratio-buffer")
LIMITS = (500, 1000, 2500, 5000, 10000)


def verify(data, stamp):
    if data["through"] != stamp or data["paper"] is not True or data["initial"] != 10000:
        raise ValueError("模拟标识或本金异常")
    clock = data["period"]
    if type(clock) is not int or not 0 <= clock <= 6 or data["first"] + clock * 3600 != stamp:
        raise ValueError("结算时段未对齐")
    if set(data["files"]) != set(ARTIFACTS):
        raise ValueError("缺失对应的结果文件")
    profiles = {
        (s, t, n, k) for s in STRATEGIES for t in ("regular", "pressure") for k in LIMITS for n in (k, 10000)
    }
    current = {(s, k) for s in STRATEGIES for k in LIMITS[-3:]}
    for r in data["history"]:
        profiles.remove((r["id"], r["tier"], r["initial"], r["limit"]))
        for key in (
            "rate",
            "worst",
            "restarted",
            "draw",
            "annual",
            "day",
            "month",
            "below",
            "blocked",
            "gap",
        ):
            if not math.isfinite(r[key]):
                raise ValueError("历史指标无效")
        if r["initial"] == 10000:
            if not math.isfinite(r["early"]) or not 0 <= r["early_risk"] <= 100:
                raise ValueError("早期样本无效")
        elif r["early"] is not None or r["early_risk"] is not None:
            raise ValueError("低本金对照没有早期复核")
        if not 0 <= r["draw"] <= 100 or not 0 <= r["annual"] <= 100:
            raise ValueError("回撤无效")
    for r in data["rows"]:
        current.remove((r["id"], r["limit"]))
        if not 0 <= abs(r["direction"]) <= r["gross"] + 1e-6 or not 0 <= r["count"] <= 20 or r["trades"] < 0:
            raise ValueError("持仓和成交记录不一致")
        if not clock:
            if any(r[k] is not None for k in ("net", "rate", "draw", "expenses")):
                raise ValueError("首小时尚未结算")
            continue
        if (
            not math.isclose(r["rate"] * clock, r["net"], abs_tol=1e-6)
            or not math.isfinite(r["expenses"])
            or not 0 <= r["draw"] <= 100
        ):
            raise ValueError("收益和回撤记录不一致")
    if profiles or current:
        raise ValueError("缺少对照组")


def current(root):
    folder = root / "funds"
    if not (folder / "latest.json").is_file():
        return None
    try:
        link = json.loads((folder / "latest.json").read_bytes())
        stamp = link["through"]
        if type(stamp) is not int or stamp <= 0 or stamp % 3600:
            raise ValueError("无效时点")
        place = folder / "snapshots" / str(stamp)
        raw = content(place / "summary.json", link["sha256"])
        details = json.loads(raw)
        verify(details, stamp)
        return details, place, raw
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
        raise HTTPException(status_code=503, detail="资金规模对照尚未完成核验", headers=HEADERS) from error


def attach(app, root):
    @app.get("/funds.js")
    def script():
        return FileResponse(
            Path(__file__).with_name("static") / "funds.js",
            media_type="application/javascript",
            headers=HEADERS,
        )

    @app.get("/api/funds")
    def data():
        value = current(root)
        if value is None:
            return Response(status_code=204, headers=HEADERS)
        return Response(value[2], media_type="application/json", headers=HEADERS)

    @app.get("/api/funds/{file}")
    def download(file: str, through: int):
        if file not in ARTIFACTS:
            raise HTTPException(status_code=404, detail="没有该文件")
        value = current(root)
        if value is None:
            raise HTTPException(status_code=404, detail="暂无结果")
        details, folder, _ = value
        if through != details["through"]:
            raise HTTPException(status_code=409, detail="结果已更新，请先刷新页面")
        body = content(folder / file, details["files"][file])
        return Response(
            body,
            media_type="text/csv",
            headers={
                **HEADERS,
                "Content-Disposition": f'attachment; filename="chainl-funds-{through}-{file}"',
            },
        )
