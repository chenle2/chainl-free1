from __future__ import annotations
from fastapi import HTTPException
from fastapi.responses import Response
import hashlib
import json

FILES = ("ranking.csv", "periods.csv", "instruments.csv", "signals.csv")


def content(path, code):
    if not path.is_file():
        raise HTTPException(status_code=503, detail="前瞻模拟记录尚未完成同步")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != code:
        raise HTTPException(status_code=503, detail="前瞻模拟数据摘要不同")
    return data


def snapshot(root):
    marker = root / "latest.json"
    if not marker.is_file():
        return None
    info = json.loads(marker.read_text(encoding="utf-8"))
    t = info["through"]
    if type(t) is not int or t <= 0 or t % 3600:
        raise HTTPException(status_code=503, detail="前瞻模拟时点无效")
    folder = root / "snapshots" / str(t)
    raw = content(folder / "summary.json", info["sha256"])
    view = json.loads(raw)
    if view["through"] != t or set(view["files"]) != set(FILES):
        raise HTTPException(status_code=503, detail="前瞻记录和附件未能对齐")
    return view, folder, raw


def attach(app, root):
    directory = root / "forward-review"
    headers = {"Cache-Control": "no-store"}

    @app.get("/api/forward")
    def current():
        data = snapshot(directory)
        if not data:
            return Response(status_code=204, headers=headers)
        return Response(content=data[2], media_type="application/json", headers=headers)

    @app.get("/api/forward/{file}")
    def history(file: str, through: int | None = None):
        if file not in FILES:
            raise HTTPException(status_code=404, detail="没有对应的导出文件")
        data = snapshot(directory)
        if not data:
            raise HTTPException(status_code=404, detail="尚无前瞻模拟快照")
        details, path, _ = data
        if through is not None and through != details["through"]:
            raise HTTPException(status_code=409, detail="面板已更新，请刷新后再导出")
        payload = content(path / file, details["files"][file])
        name = f"chainl-forward-{details['through']}-{file}"
        return Response(
            content=payload,
            media_type="text/csv",
            headers={**headers, "Content-Disposition": f'attachment; filename="{name}"'},
        )
