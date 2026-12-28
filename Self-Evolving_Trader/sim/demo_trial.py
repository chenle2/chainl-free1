from __future__ import annotations
import json
import sys
import os
import time
from pathlib import Path
from dataclasses import dataclass
from decimal import Decimal as D
from .demo_execution import absolute, connect
from .demo_preflight import decimal, require, stamp, ProbeError
from .demo_roundtrip import (
    PROBE,
    RECHECK,
    RATE,
    SLIP,
    token,
    active_stop,
    market,
    settle,
    place,
    report,
    signed_qty,
)
from .demo_signal import audited


@dataclass(frozen=True)
class Holding:
    name: str
    tag: str
    qty: D
    price: D
    stop: D
    side: str
    start: int


def holdings(api):
    result = []
    for tag in api.history.active():
        events = [v for v in api.history.rows if v.get("tag") == tag and v["kind"] == "持仓保护"]
        require(len(events) == 1, "没有确认保护单的待处理仓位")
        r = events[0]
        result.append(
            Holding(
                r["name"],
                tag,
                decimal(r["quantity"]),
                decimal(r["price"]),
                decimal(r["stop"]),
                r["side"],
                r["time"],
            )
        )
    return result


def registered(api):
    require(not api.history.pending(), "存在待复核记录")
    entries = [
        r
        for r in api.history.rows
        if r["kind"] == "已结算" and r["tag"] in [token(PROBE, "ENAUSDT"), token(RECHECK, "ENAUSDT")]
    ]
    require(
        any(r["reason"] == "往返检查" and len(r["fills"]) == 2 for r in entries), "没有已核对的保护及平仓结果"
    )
    require(not any(r["kind"] == "停止新增" for r in api.history.rows), "当日风控已停止新增")


def attest(api):
    registered(api)
    table = api.portfolio()
    owned = {h.name: h for h in holdings(api)}
    for n, row in table.items():
        require(row["isolated"] and row["leverage"] == 1 and row["pending"] == 0, "保证金或委托状态变化")
        if n not in owned:
            require(
                decimal(row["position"]) == 0 and row["protection"] == 0, "检测到未归属的模拟仓位或保护单"
            )
            continue
        h = owned[n]
        require(
            decimal(row["position"]) == signed_qty(h.side, h.qty) and row["protection"] == 1, "持仓核验失败"
        )
        active_stop(api, n, h.tag, h.qty, h.stop, h.side)
    api.history.write("核验就绪", names=list(api.terms.symbols), positions=len(owned))


def end_positions(api, reason):
    for tag in api.history.active():
        settle(api, tag, reason)


def check_holding(api, h):
    amount = api.position(h.name)
    if not amount:
        settle(api, h.tag, "已触发保护，核对平仓")
        return
    require(amount == signed_qty(h.side, h.qty), "原持仓已变动，暂停复核")
    active_stop(api, h.name, h.tag, h.qty, h.stop, h.side)


def latest_quote(api, h):
    mark = api.venue.public("/fapi/v1/premiumIndex", dict(symbol=h.name))
    book = api.venue.public("/fapi/v1/ticker/bookTicker", dict(symbol=h.name))
    now = stamp() + api.venue.offset
    require(
        -500 <= now - int(book["time"]) <= 7000 and -500 <= now - int(mark["time"]) <= 10000,
        "止损观察行情滞后",
    )
    price = decimal(book["bidPrice" if h.side == "BUY" else "askPrice"])
    mid = decimal(mark["markPrice"])
    require(min(price, mid) > 0 and book["symbol"] == h.name and mark["symbol"] == h.name, "盘口无效")
    return price, mid


def funding(api, h):
    current = stamp() + api.venue.offset
    key = f"funding:{h.tag}"
    rows = [r for r in api.history.rows if r["kind"] == key]
    if rows and stamp() - rows[-1]["time"] < 60000:
        return decimal(rows[-1]["amount"])
    start = next(v["time"] for v in api.history.rows if v.get("tag") == h.tag and v["kind"] == "入场意向")
    payments = api.read(
        "/fapi/v1/income", symbol=h.name, incomeType="FUNDING_FEE", startTime=start, endTime=current
    )
    require(
        all(
            v["symbol"] == h.name and v["asset"] == "USDT" and v["incomeType"] == "FUNDING_FEE"
            for v in payments
        ),
        "资金费归属异常",
    )
    amount = sum((decimal(v["income"]) for v in payments), D(0))
    api.history.write(key, amount=absolute(amount))
    return amount


def capital(api, full):
    api.sync()
    if full:
        for h in holdings(api):
            check_holding(api, h)
    active = holdings(api)
    snapshot = report(api)
    total = decimal(snapshot["settled"])
    opened = []
    stop = False
    for h in active:
        price, mark = latest_quote(api, h)
        q = signed_qty(h.side, h.qty)
        risk = q * (mark - h.stop)
        stop = stop or risk <= 0
        charges = RATE * h.price * h.qty + price * h.qty * (RATE + SLIP)
        estimate = q * (price - h.price) - charges + funding(api, h)
        total += estimate
        opened.append(
            dict(
                name=h.name,
                mark=absolute(mark),
                exit=absolute(price),
                stop=absolute(h.stop),
                qty=absolute(q),
                estimate=absolute(estimate),
            )
        )
    return total, opened, stop


def store_state(api, why, equity, open_now):
    item = dict(
        time=stamp(),
        paper=True,
        reason=why,
        equity=absolute(equity),
        positions=open_now,
        **{k: v for k, v in report(api).items() if k != "paper"},
    )
    folder = api.history.file.parent
    file = folder / "status.json"
    temp = folder / "status.part"
    with temp.open("w") as f:
        json.dump(item, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(file)
    api.history.write("观察", why=why, equity=absolute(equity), positions=open_now)


def inspect(api, full):
    equity, opened, hit = capital(api, full)
    if equity <= api.terms.original - api.terms.daily:
        api.history.write("停止新增", reason="触及单日保护")
        end_positions(api, "日损退出")
        raise ProbeError("已触及单日保护")
    if hit:
        end_positions(api, "标记价格保护退出")
        equity, opened, _ = capital(api, True)
    store_state(api, "行情核对", equity, opened)


def wait_window(api, until):
    last_full = 0
    while stamp() < until:
        left = until - stamp()
        if left > 8500 and api.history.active():
            full = stamp() - last_full > 18000
            try:
                inspect(api, full)
            except ProbeError as err:
                api.history.write("观察异常", reason=str(err))
                if not api.history.active():
                    raise
                inspect(api, True)
            if full:
                last_full = stamp()
        time.sleep(max(0.01, min(3.0, (until - stamp()) / 1000.0)))


def signal(api, root, at):
    require(at in api.terms.windows, "非授权交易时点")
    receipt = root / "prompt-orders" / str(at) / "receipt.json"
    require(not any(r["kind"] == "本期意向" and r["slot"] == at for r in api.history.rows), "本时刻已经处理")
    if stamp() >= at * 1000:
        api.history.write("放弃", reason="错过预检时间", slot=at)
        return
    wait_window(api, at * 1000 - 24500)
    inspect(api, True)
    attest(api)
    lookup = {name: market(api, name) for name in api.terms.symbols}
    wait_window(api, at * 1000 - 5000)
    api.venue.sync()
    while not receipt.is_file() and stamp() < (at + 60) * 1000:
        time.sleep(0.05)
    if not receipt.is_file():
        api.history.write("放弃", reason="未收到报价凭证", slot=at)
        end_positions(api, "无有效市场记录")
        return
    target, intents, key, published, events, skipped = audited(root, at, api.terms)
    now = stamp()
    require(published <= now and now < (at + 60) * 1000, "执行凭证已经过期")
    active = holdings(api)
    api.history.write(
        "本期意向",
        slot=at,
        source=key,
        published=published,
        targets=target,
        possible=list(intents),
        skipped=skipped,
    )
    departed = False
    for h in active:
        if signed_qty(h.side, h.qty) * target.get(h.name, 0) <= 0:
            settle(api, h.tag, "信号退出")
            departed = True
    if not departed:
        for name, intent in intents.items():
            if name in {p.name for p in active}:
                api.history.write("维持", name=name, slot=at)
                continue
            opening = min(events[name][0], events[name][1])
            if stamp() - opening > 2500:
                api.history.write("信号拒绝", name=name, reason="报价超过时限", slot=at)
                continue
            side = "BUY" if intent["side"] > 0 else "SELL"
            try:
                place(api, lookup[name], side, at, intent)
            except ProbeError as err:
                if token(at, name) in api.history.active() or api.history.pending():
                    raise
                if any(
                    r.get("tag") == token(at, name) and r["kind"] == "保护检查中止" for r in api.history.rows
                ):
                    raise
                api.history.write("信号拒绝", name=name, reason=str(err), slot=at)
    inspect(api, True)
    print("时点已核验", at, list(intents), len(api.history.active()), len(api.history.pending()), flush=True)


def finish(api, reason):
    end_positions(api, reason)
    require(not api.history.pending() and not api.history.active(), "存在未决操作，请复核")
    for name in api.terms.symbols:
        api.flat(name)
    api.history.write("结束", reason=reason)
    store_state(api, reason, decimal(report(api)["settled"]), [])


def trial(api, root):
    require(stamp() < (api.terms.finish - 30) * 1000, "本期实验已过期")
    registered(api)
    require(not any(r["kind"] == "结束" for r in api.history.rows), "试验已结束")
    print("模拟盘会话已确认", api.terms.windows, flush=True)
    reason = "试验到期"
    try:
        for at in api.terms.windows:
            if any(r["kind"] == "本期意向" and r["slot"] == at for r in api.history.rows):
                continue
            try:
                signal(api, root, at)
            except ProbeError as error:
                if (
                    api.history.pending()
                    or api.history.active()
                    or api.history.sent(token(at, "ENAUSDT") + "-o0")
                    or api.history.sent(token(at, "AKEUSDT") + "-o0")
                ):
                    raise
                api.history.write("放弃", reason=str(error), slot=at)
        wait_window(api, (api.terms.finish - 18) * 1000)
    except BaseException as error:
        reason = "异常退出"
        api.history.write("停止新增", reason=reason, exception=type(error).__name__)
        raise
    finally:
        finish(api, reason)
    print("模拟盘结束", report(api)["net"], flush=True)


if __name__ == "__main__":
    require(sys.argv[1:] == ["--confirmed-paper-80"], "仅限已确认的本期模拟盘验证")
    os.umask(0o077)
    with connect(Path.home() / ".config/chainl-free/demo", "http://127.0.0.1:7890") as session:
        trial(session, Path("evaluations/live"))
