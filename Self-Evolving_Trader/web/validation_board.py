from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response

HEADERS = {"Cache-Control": "no-store"}


def records(folder):
    return sorted(
        int(p.stem)
        for p in folder.glob("*.json")
        if p.stem.isascii()
        and p.stem.isdigit()
        and len(p.stem) == 10
        and int(p.stem) % 3600 == 0
        and not p.is_symlink()
    )


def result(file, stamp):
    envelope = json.loads(file.read_bytes())
    text = envelope["data"]
    if not isinstance(text, str) or sha256(text.encode()).hexdigest() != envelope["checksum"]:
        raise ValueError("研究记录校验失败")
    payload = json.loads(text)
    if payload["through"] != stamp or len(payload["simulations"]) != 4:
        raise ValueError("研究数据与截止时间不符")
    for group in payload["simulations"]:
        if group["through"] != stamp or not group["start"] <= stamp <= group["finish"]:
            raise ValueError("账户范围与快照不一致")
        if not group["records"] and group["start"] != stamp:
            raise ValueError("模拟记录缺失")
    if not payload["histories"] or not payload["ledger"] or not payload["checks"]:
        raise ValueError("历史核验数据不全")
    json.dumps(payload, allow_nan=False)
    return payload


def attach(app, root):
    folder = root / "pressure-review" / "strategy-board"
    static = Path(__file__).with_name("static")

    @app.get("/validation")
    def summary():
        return FileResponse(static / "validation.html", media_type="text/html", headers=HEADERS)

    @app.get("/validation.js")
    def script():
        return FileResponse(static / "validation.js", media_type="application/javascript", headers=HEADERS)

    @app.get("/validation.css")
    def css():
        return FileResponse(static / "validation.css", media_type="text/css", headers=HEADERS)

    @app.get("/api/validation")
    def current(through: int | None = None, download: bool = False):
        try:
            times = records(folder)
            if not times:
                raise HTTPException(status_code=503, detail="暂无已核验的研究快照")
            cutoff = times[-1] if through is None else through
            if cutoff not in times:
                raise HTTPException(status_code=404, detail="指定的研究时段不存在")
            payload = result(folder / f"{cutoff}.json", cutoff)
            if download:
                name = f"chainl-validation-{cutoff}.json"
                return Response(
                    content=json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2),
                    media_type="application/json",
                    headers={**HEADERS, "Content-Disposition": f'attachment; filename="{name}"'},
                )
            return JSONResponse(content={**payload, "times": times}, headers=HEADERS)
        except (OSError, TypeError, KeyError, ValueError, OverflowError) as error:
            raise HTTPException(status_code=503, detail="研究记录未通过完整性核验") from error
