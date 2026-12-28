from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager
from decimal import Decimal as D, ROUND_FLOOR, ROUND_CEILING
import fcntl
import json
import os
import re
import time
from urllib.parse import urlencode, quote
import httpx
from .demo_preflight import DEMO, Demo, DemoRsa, ProbeError, decimal, require, settings, stamp

READ = frozenset(
    (
        "/fapi/v1/algoOrder",
        "/fapi/v1/order",
        "/fapi/v3/balance",
        "/fapi/v3/positionRisk",
        "/fapi/v1/openOrders",
        "/fapi/v1/openAlgoOrders",
        "/fapi/v1/symbolConfig",
        "/fapi/v1/accountConfig",
        "/fapi/v1/income",
        "/fapi/v1/userTrades",
        "/fapi/v1/commissionRate",
    )
)
TERMINAL = frozenset(("FILLED", "EXPIRED", "EXPIRED_IN_MATCH", "CANCELED", "REJECTED"))
ORDER = "/fapi/v1/order"
PROTECT = "/fapi/v1/algoOrder"
LEVERAGE = "/fapi/v1/leverage"
MARGIN = "/fapi/v1/marginType"
DIRECTIONS = {"BUY": "SELL", "SELL": "BUY"}
CUT = D(".06")


class Uncertain(ProbeError):
    pass


class Declined(ProbeError):
    pass


@dataclass(frozen=True)
class Terms:
    symbols: tuple[str, ...]
    original: D
    daily: D
    limit: D
    total: D
    finish: int
    windows: tuple[int, ...]


def confirmed():
    return Terms(("AKEUSDT", "ENAUSDT"), D(80), D(".80"), D(6), D(12), 1798440300, (1798434900, 1798438500))


def round_units(x, step, up):
    require(x > 0 and step > 0, "精度或金额无效")
    return (x / step).to_integral_value(rounding=ROUND_CEILING if up else ROUND_FLOOR) * step


def absolute(x):
    return format(x, "f")


def other(side):
    require(side in DIRECTIONS, "方向不符")
    return DIRECTIONS[side]


def client_id(s):
    return isinstance(s, str) and bool(re.fullmatch(r"cp80-[0-9]{10}-[ae]-[oxs][0-9]", s))


def verify_action(method, path, params, terms, now):
    symbol = params.get("symbol")
    require(terms == confirmed(), "超出本期模拟条件")
    require(method == "GET" and path in READ or method in ("POST", "DELETE"), "模拟盘接口未登记")
    if path == "/fapi/v1/accountConfig" or path == "/fapi/v3/balance":
        require(method == "GET" and not params, "只允许读取模拟盘设置或可用资金")
        return
    if method == "DELETE" and path == PROTECT:
        require(
            set(params) == {"clientAlgoId"}
            and client_id(params["clientAlgoId"])
            and "-s" in params["clientAlgoId"],
            "不能撤销未登记的保护单",
        )
        return
    if method == "GET" and path == PROTECT:
        require(set(params) == {"clientAlgoId"} and client_id(params["clientAlgoId"]), "未登记保护单查询")
        return
    require(symbol in terms.symbols, "模拟合约不在范围内")
    if method == "GET":
        return
    require(method == "POST", "未许可交易操作")
    if path in (MARGIN, LEVERAGE):
        expected = {"marginType": "ISOLATED"} if path == MARGIN else {"leverage": 1}
        require(params == dict(symbol=symbol, **expected) and now < terms.finish, "只允许逐仓一倍")
        return
    require(
        path in (ORDER, PROTECT)
        and params.get("positionSide") == "BOTH"
        and params.get("side") in DIRECTIONS,
        "交易目标不符",
    )
    qty = decimal(params["quantity"])
    require(qty > 0, "数量不符")
    if path == PROTECT:
        require(
            set(params)
            == {
                "symbol",
                "side",
                "positionSide",
                "algoType",
                "type",
                "quantity",
                "triggerPrice",
                "workingType",
                "reduceOnly",
                "clientAlgoId",
            },
            "保护单字段不符",
        )
        require(
            params["reduceOnly"] == "true"
            and params["type"] == "STOP_MARKET"
            and params["workingType"] == "MARK_PRICE"
            and params["algoType"] == "CONDITIONAL"
            and decimal(params["triggerPrice"]) > 0
            and client_id(params["clientAlgoId"])
            and "-s" in params["clientAlgoId"],
            "保护单必须按标记价格只减仓",
        )
        return
    base = {"symbol", "side", "positionSide", "type", "quantity", "newClientOrderId", "newOrderRespType"}
    token = params["newClientOrderId"]
    require(client_id(token) and params["newOrderRespType"] == "RESULT", "订单标识错误")
    if params.get("reduceOnly") == "true":
        require(
            set(params) == base | {"reduceOnly"} and params["type"] == "MARKET" and "-x" in token,
            "退出订单必须只减仓",
        )
        return
    require(
        now < terms.finish
        and set(params) == base | {"price", "timeInForce"}
        and params["type"] == "LIMIT"
        and params["timeInForce"] == "IOC"
        and "-o" in token,
        "开仓必须使用限价即时成交或取消",
    )
    require(D(5) <= qty * decimal(params["price"]) <= terms.limit, "委托金额不符合本轮上限")


@contextmanager
def locked(folder):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(
        folder.resolve() == folder
        and folder.stat().st_uid == os.geteuid()
        and not folder.stat().st_mode & 0o077,
        "模拟台账目录不安全",
    )
    with (folder / "running.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class Evidence:
    def __init__(self, folder):
        self.file = folder / "events.jsonl"
        self.rows = []
        if self.file.is_file():
            require(not self.file.is_symlink() and self.file.stat().st_uid == os.geteuid(), "台账路径无效")
            self.rows = [json.loads(s) for s in self.file.read_text().splitlines()]
        require(all(r["seq"] == i for i, r in enumerate(self.rows)), "执行事件次序不符")

    def write(self, kind, **meta):
        row = dict(seq=len(self.rows), time=stamp(), kind=kind, **meta)
        with self.file.open("a", encoding="utf8") as f:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.rows.append(row)

    def sent(self, token):
        return any(r["kind"] == "发出" and r["request"] == token for r in self.rows)

    def pending(self):
        return {v["request"] for v in self.rows if v["kind"] == "发出"} - {
            v["request"] for v in self.rows if v["kind"] in ("确认", "拒绝", "复核已生效")
        }

    def active(self):
        return sorted(
            {v["tag"] for v in self.rows if v["kind"] == "入场意向"}
            - {v["tag"] for v in self.rows if v["kind"] == "已结算"}
        )


class Exchange:
    def __init__(self, venue, access, terms, history):
        require(
            DEMO == "https://demo-fapi.binance.com"
            and str(venue.client.base_url).rstrip("/") == DEMO
            and isinstance(access, DemoRsa),
            "仅可用模拟盘专用 RSA 配置",
        )
        self.venue = venue
        self.access = access
        self.terms = terms
        self.history = history

    def sync(self):
        if not 0 <= stamp() - self.venue.synced < 15000:
            self.venue.sync()

    def call(self, method, path, fields, reference):
        verify_action(method, path, fields, self.terms, stamp() // 1000)
        require(not set(fields) & {"timestamp", "signature", "recvWindow", "apiKey"}, "时间参数异常")
        self.sync()
        ms = stamp() + self.venue.offset
        payload = urlencode([*fields.items(), ("recvWindow", 5000), ("timestamp", ms)])
        data = payload + "&signature=" + quote(self.access.sign(payload.encode()), safe="")
        headers = {"X-MBX-APIKEY": self.access.key}
        client = self.venue.client
        write = method != "GET"
        if write:
            require(reference and not self.history.sent(reference), "存在本次提交记录，禁止重复")
            self.history.write(
                "发出", request=reference, method=method, path=path, parameters=fields, serverTime=ms
            )
        try:
            if method == "POST":
                headers["Content-Type"] = "application/x-www-form-urlencoded"
                reply = client.post(path, content=data, headers=headers)
            else:
                reply = client.request(method, path + "?" + data, headers=headers)
            value = reply.json()
        except (httpx.HTTPError, ValueError):
            raise Uncertain("模拟盘通信异常，需核对交易所状态") from None
        code = value.get("code") if isinstance(value, dict) else None
        if reply.status_code >= 500 or reply.status_code in (408, 429) or code in (-1006, -1007):
            raise Uncertain("交易所响应状态待查")
        if reply.status_code != 200 or (isinstance(code, int) and code < 0):
            if write:
                self.history.write("拒绝", request=reference, status=reply.status_code, code=code)
            err = Declined(
                "模拟请求未通过，HTTP "
                + str(reply.status_code)
                + "，业务码 "
                + str(code if isinstance(code, int) else "未知")
            )
            err.code = code
            raise err
        if write:
            require(isinstance(value, dict), "返回记录形式不符")
            details = {
                k: value[k]
                for k in (
                    "code",
                    "leverage",
                    "orderId",
                    "clientOrderId",
                    "algoId",
                    "clientAlgoId",
                    "status",
                    "algoStatus",
                    "avgPrice",
                    "cumQuote",
                    "executedQty",
                    "updateTime",
                    "triggerPrice",
                    "reduceOnly",
                )
                if k in value
            }
            self.history.write(
                "确认", request=reference, elapsed=stamp() + self.venue.offset - ms, data=details
            )
        return value

    def read(self, path, **fields):
        for i in range(3):
            try:
                return self.call("GET", path, fields, None)
            except Uncertain:
                if i == 2:
                    raise
                time.sleep(0.35 * (i + 1))
        raise ProbeError("查询中断")

    def position(self, name):
        rows = self.read("/fapi/v3/positionRisk", symbol=name)
        require(
            isinstance(rows, list) and all(p["symbol"] == name and p["positionSide"] == "BOTH" for p in rows),
            "模拟仓位模式不符",
        )
        return sum((decimal(p["positionAmt"]) for p in rows), D(0))

    def working(self, name):
        regular = self.read("/fapi/v1/openOrders", symbol=name)
        algo = self.read("/fapi/v1/openAlgoOrders", symbol=name)
        require(isinstance(regular, list) and isinstance(algo, list), "挂单记录格式不符")
        return regular, algo

    def config(self, name):
        rows = self.read("/fapi/v1/symbolConfig", symbol=name)
        (row,) = [r for r in rows if r["symbol"] == name]
        return dict(isolated=row["marginType"].upper() == "ISOLATED", leverage=int(row["leverage"]))

    def portfolio(self):
        account = self.read("/fapi/v1/accountConfig")
        require(
            account["canTrade"] is True
            and not account["dualSidePosition"]
            and not account["multiAssetsMargin"],
            "需要单资产单向模拟盘",
        )
        available = next(v for v in self.read("/fapi/v3/balance") if v["asset"] == "USDT")
        require(decimal(available["availableBalance"]) >= self.terms.original, "模拟可用资金不足")
        out = {}
        for n in self.terms.symbols:
            cfg = self.config(n)
            position = self.position(n)
            plain, algo = self.working(n)
            out[n] = dict(**cfg, position=absolute(position), pending=len(plain), protection=len(algo))
        return out

    def flat(self, name):
        require(self.position(name) == 0 and not any(self.working(name)), "已有仓位或委托，暂停操作")

    def prepare(self):
        before = self.portfolio()
        require(
            not self.history.active()
            and not self.history.pending()
            and all(
                decimal(r["position"]) == 0 and not r["pending"] and not r["protection"]
                for r in before.values()
            ),
            "先核对模拟盘持仓和挂单",
        )
        self.history.write("设置前", details=before)
        for n, cfg in before.items():
            for action, needed, params in [
                (MARGIN, not cfg["isolated"], dict(symbol=n, marginType="ISOLATED")),
                (LEVERAGE, cfg["leverage"] != 1, dict(symbol=n, leverage=1)),
            ]:
                if not needed:
                    continue
                self.flat(n)
                ref = n + "-" + action.rsplit("/", 1)[-1]
                self.call("POST", action, params, ref)
                checked = self.config(n)
                require(
                    checked["isolated"] if action == MARGIN else checked["leverage"] == 1,
                    "交易所尚未确认模拟设置",
                )
        after = self.portfolio()
        require(
            all(
                r["isolated"]
                and r["leverage"] == 1
                and decimal(r["position"]) == 0
                and not r["pending"]
                and not r["protection"]
                for r in after.values()
            ),
            "设置后状态未通过",
        )
        self.history.write("已核对设置", details=after)
        return after


@contextmanager
def connect(folder, proxy):
    require(proxy == "http://127.0.0.1:7890", "模拟请求使用指定的 cl-pve 本机代理")
    access = settings(folder / "binance-usdm.json", ("CHAINL_DEMO_KEY", "CHAINL_DEMO_SECRET"))
    with locked(folder / "pilot80"), Demo(proxy) as desk:
        yield Exchange(desk, access, confirmed(), Evidence(folder / "pilot80"))
