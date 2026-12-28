from __future__ import annotations
from hashlib import sha256
from pathlib import Path
import json
import time
import math
from fastapi import HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from .prompt_board import arrivals
from sim.feedback_snapshot import inspect_board
from .validation_board import HEADERS
from sim.study_snapshot import require, number


def snapshots(root):
    return sorted(
        int(f.stem)
        for f in root.glob("*.json")
        if f.is_file()
        and not f.is_symlink()
        and f.stem.isascii()
        and len(f.stem) == 10
        and f.stem.isdigit()
        and int(f.stem) % 900 == 0
    )


def read_packet(file, cutoff):
    raw = json.loads(file.read_bytes())
    encoded = raw["data"]
    require(
        isinstance(encoded, str) and sha256(encoded.encode()).hexdigest() == raw["checksum"], "数据校验失败"
    )
    packet = json.loads(encoded)
    require(
        packet["paper"] is True
        and packet["through"] == cutoff
        and packet["start"] <= cutoff <= packet["end"],
        "实测时间不符",
    )
    require([a["id"] for a in packet["profiles"]] == list(range(4)), "模拟分组缺失")
    require(packet["plans"] and packet["plans"][-1]["at"] <= cutoff, "观察计划尚未完成")
    for row in packet["profiles"]:
        require(
            row["series"][-1][0] == cutoff
            and len(row["positions"]) <= 2
            and abs(row["nav"] - row["net"] - 80.0) <= 1.0e-6,
            "估值记录无效",
        )
        require(
            abs(row["cash"] - 80.0 - row["realized"] + row["commission"] - row["funding"]) <= 1.0e-6,
            "交易分解不符",
        )
    plan = packet["plans"][-1]
    require(plan["received"] < plan["at"] * 1000 and len(plan["orders"]) <= 2, "计划超出时限")
    for leg in plan["orders"]:
        v = number(leg["entry"])
        size = number(leg["qty"])
        require(
            leg["side"] in (-1, 1)
            and v > 0.0
            and size > 0.0
            and v * size <= 6.0000001
            and leg["side"] * (v - number(leg["stop"])) > 0.0,
            "仓位或价格超出范围",
        )
    history = packet["history"]
    require(
        len(history["years"]) == 5
        and len(history["months"]) == 48
        and len(history["sizes"]) == 54
        and len(history["recent"]) == 2,
        "历史区间不完整",
    )
    json.dumps(packet, allow_nan=False)
    return packet


def quote_valuation(root, packet, now):
    state = packet["profiles"][0]
    blocked = (
        bool(state["issues"])
        or state["frozen"]
        or now < packet["through"] * 1000
        or now - packet["through"] * 1000 > 1200000
    )
    val = number(state["cash"])
    output = []
    if not state["positions"]:
        return dict(usable=not blocked, items=output, nav=val if not blocked else None)
    try:
        tick = json.loads((root / "quotes.json").read_bytes())
        for item in state["positions"]:
            symbol = item["name"]
            _, bid, ask, buy_size, sell_size, stamp = tick["quotes"][symbol][:6]
            quantity = number(item["qty"])
            age = now - int(stamp)
            require(
                0.0 < bid < ask and -1000 <= age <= 30000 and 0 <= now - int(tick["asof_ms"]) <= 30000,
                "报价缺失或已过期",
            )
            price = bid if quantity > 0 else ask
            visible = buy_size if quantity > 0 else sell_size
            if abs(quantity) > visible:
                blocked = True
            entry = number(item["entry"])
            estimated = price * (1.0 - math.copysign(0.0002, quantity))
            amount = quantity * (estimated - entry) - abs(quantity) * estimated * 0.00075
            val += amount
            output.append(
                dict(
                    name=symbol,
                    bid=bid,
                    ask=ask,
                    visible=visible,
                    ageMs=age,
                    time=stamp,
                    mark=price,
                    unrealized=amount,
                    adequate=abs(quantity) <= visible,
                )
            )
    except (OSError, KeyError, IndexError, ValueError, OverflowError, TypeError):
        return dict(usable=False, items=[], nav=None)
    return dict(usable=not blocked, items=output, nav=val if not blocked else None)


def attach(app, root):
    base = root / "pressure-review" / "pilot-board"
    static = Path(__file__).with_name("static")

    @app.get("/api/pilot/feedback")
    def feedback(download: bool = False):
        folder = base.parent / "feedback-board"
        try:
            files = sorted(
                f
                for f in folder.glob("*.json")
                if len(f.stem) == 13 and f.stem.isascii() and f.stem.isdigit() and f.is_file()
            )
            if not files:
                raise HTTPException(status_code=503, detail="尚未发布策略反馈")
            data = inspect_board(files[-1])
            headers = dict(HEADERS)
            if download:
                headers["Content-Disposition"] = (
                    f'attachment; filename="chainl-feedback-{files[-1].stem}.json"'
                )
            return JSONResponse(content=data, headers=headers)
        except (OSError, KeyError, IndexError, ValueError, TypeError, OverflowError) as error:
            raise HTTPException(status_code=503, detail="复盘记录未通过校验") from error

    @app.get("/pilot")
    def display():
        return FileResponse(static / "pilot.html", media_type="text/html", headers=HEADERS)

    @app.get("/pilot.js")
    def browser_script():
        return FileResponse(static / "pilot.js", media_type="application/javascript", headers=HEADERS)

    @app.get("/api/pilot")
    def selected(through: int | None = None, download: bool = False):
        try:
            stamps = snapshots(base)
            if not stamps:
                raise HTTPException(status_code=503, detail="尚无已复核的模拟账本")
            t = stamps[-1] if through is None else through
            if t not in stamps:
                raise HTTPException(status_code=404, detail="没有指定时刻的模拟数据")
            payload = read_packet(base / f"{t}.json", t)
            if download:
                return Response(
                    content=json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2),
                    media_type="application/json",
                    headers={
                        **HEADERS,
                        "Content-Disposition": f'attachment; filename="chainl-pilot-{t}.json"',
                    },
                )
            now = time.time_ns() // 1000000
            observed = quote_valuation(root, payload, now) if t == stamps[-1] else None
            prompt = None
            if t == stamps[-1]:
                try:
                    prompt = arrivals(base, payload, now)
                except (
                    OSError,
                    KeyError,
                    TypeError,
                    ValueError,
                    IndexError,
                    OverflowError,
                    ZeroDivisionError,
                ):
                    prompt = dict(records=[], current=None, validUntil=0, error="意向核验失败，暂停新增")
            return JSONResponse(
                content=dict(**payload, stamps=stamps, asof=now, live=observed, prompt=prompt),
                headers=HEADERS,
            )
        except (OSError, KeyError, IndexError, ValueError, TypeError, OverflowError) as error:
            raise HTTPException(status_code=503, detail="模拟资料未通过完整性核验") from error
