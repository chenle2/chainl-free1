from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

from fastapi import HTTPException
from fastapi.responses import FileResponse, Response

from sim.research_snapshot import TABLES


@lru_cache(maxsize=4)
def verified(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise HTTPException(status_code=503, detail="归因摘要不一致")
    return raw, json.loads(raw)


def attach(app, root):
    folder = root / "research-review"
    headers = {"Cache-Control": "no-store"}

    @app.get("/research.js")
    def client():
        return FileResponse(Path(__file__).with_name("static") / "research.js", headers=headers)

    def snapshot():
        mark = folder / "latest.json"
        if not mark.is_file():
            return None
        active = json.loads(mark.read_text(encoding="utf-8"))
        name = active["identity"]
        if not re.fullmatch("[a-f0-9]{64}", name):
            raise HTTPException(status_code=503, detail="研究快照编号错误")
        raw, index = verified(folder / name / "index.json", active["summary"])
        if index["identity"] != name or index["through"] != active["through"]:
            raise HTTPException(status_code=503, detail="数据时点不一致")
        return index, raw

    @app.get("/api/research")
    def overview():
        current = snapshot()
        if not current:
            return Response(status_code=204, headers=headers)
        return Response(current[1], media_type="application/json", headers=headers)

    @app.get("/api/research/{file}")
    def evidence(file: str, identity: str):
        current = snapshot()
        if not current:
            raise HTTPException(status_code=404, detail="暂无研究记录")
        index = current[0]
        if identity != index["identity"]:
            raise HTTPException(status_code=409, detail="研究数据已更新，请重新载入")
        if file not in index["versions"] or not re.fullmatch(r"[a-z0-9.-]+", file):
            raise HTTPException(status_code=404, detail="记录不存在")
        data = (folder / identity / file).read_bytes()
        if hashlib.sha256(data).hexdigest() != index["versions"][file]:
            raise HTTPException(status_code=503, detail="研究文件与登记摘要不符")
        if file in TABLES:
            return Response(
                data,
                media_type="text/csv",
                headers={**headers, "Content-Disposition": f'attachment; filename="{file}"'},
            )
        return Response(data, media_type="application/json", headers=headers)
