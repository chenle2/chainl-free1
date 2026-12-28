from __future__ import annotations
import argparse
from base64 import b64encode
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_FLOOR, InvalidOperation
import hashlib
import hmac
import json
import os
import re
import stat
import subprocess
import time
from urllib.parse import quote, urlencode
from pathlib import Path

import httpx

DEMO = "https://demo-fapi.binance.com"
READ_ONLY = frozenset(
    (
        "/fapi/v1/accountConfig",
        "/fapi/v1/symbolConfig",
        "/fapi/v1/openOrders",
        "/fapi/v1/openAlgoOrders",
        "/fapi/v3/positionRisk",
        "/fapi/v1/order",
        "/fapi/v1/userTrades",
        "/fapi/v1/leverageBracket",
        "/fapi/v1/commissionRate",
    )
)
TEST = "/fapi/v1/order/test"


class ProbeError(RuntimeError):
    pass


class PublicReadError(ProbeError):
    pass


def read_preflight(client, path, params):
    require(path in ("/fapi/v1/time", "/fapi/v1/exchangeInfo"), "只允许时钟和合约信息重试")
    deadline = time.monotonic() + 4.5
    for attempt in range(2):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        before = stamp()
        try:
            response = client.get(path, params=params, timeout=min(remaining, 2.1))
        except httpx.TransportError:
            if not attempt:
                time.sleep(0.12)
            continue
        after = stamp()
        if time.monotonic() <= deadline and 0 <= after - before < 2500:
            return response, before, after
    raise PublicReadError(f"模拟盘只读预检未及时返回 {path}")


@dataclass(frozen=True)
class DemoAccess:
    key: str = field(repr=False)
    secret: str = field(repr=False)

    def __post_init__(self):
        if not all(
            v and v.isascii() and v.isprintable() and not re.search(r"\s", v) for v in (self.key, self.secret)
        ):
            raise ProbeError("需要独立的币安模拟盘 HMAC 配置")

    def sign(self, payload):
        return hmac.new(self.secret.encode(), payload, hashlib.sha256).hexdigest()


def require(ok, message):
    if not ok:
        raise ProbeError(message)


def protected(path):
    info = path.lstat()
    require(
        stat.S_ISREG(info.st_mode)
        and info.st_uid == os.geteuid()
        and info.st_nlink == 1
        and info.st_mode & 0o077 == 0,
        "模拟盘凭据需要独立的私有文件",
    )


@dataclass(frozen=True)
class DemoRsa:
    key: str = field(repr=False)
    private_key: Path = field(repr=False)

    def __post_init__(self):
        require(
            isinstance(self.key, str) and re.fullmatch(r"[a-zA-Z0-9_-]{24,160}", self.key),
            "模拟盘 API 标识无效",
        )
        protected(self.private_key)

    def sign(self, payload):
        protected(self.private_key)
        try:
            result = subprocess.run(
                ["/usr/bin/openssl", "dgst", "-sha256", "-sign", str(self.private_key), "-passin", "pass:"],
                input=payload,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
        except (OSError, subprocess.TimeoutExpired):
            raise ProbeError("模拟盘签名工具不可用") from None
        require(result.returncode == 0 and len(result.stdout) in (256, 512), "模拟盘 RSA 签名失败")
        return b64encode(result.stdout).decode("ascii")


def stamp():
    return time.time_ns() // 1000000


def symbol_code(value):
    require(
        isinstance(value, str) and re.fullmatch("[A-Z0-9]{2,24}USDT", value) is not None, "无效的 USDT 合约名"
    )
    return value


def decimal(value):
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ProbeError("无效的金额") from None
    require(parsed.is_finite(), "无效的金额")
    return parsed


def signed_request(access, method, path, values, ms):
    require(
        (method == "GET" and path in READ_ONLY) or (method == "POST" and path == TEST),
        "只允许模拟盘只读查询和不撮合的订单校验",
    )
    require(not set(values).intersection(("timestamp", "recvWindow", "signature", "apiKey")), "请求参数重复")
    body = urlencode([*values.items(), ("recvWindow", 5000), ("timestamp", int(ms))])
    return body + "&signature=" + quote(access.sign(body.encode()), safe="")


class Demo:
    def __init__(self, proxy):
        self.client = httpx.Client(
            base_url=DEMO, trust_env=False, timeout=8.0, follow_redirects=False, proxy=proxy
        )
        self.offset = None
        self.synced = 0

    def __enter__(self):
        return self

    def __exit__(self, kind, value, backtrace):
        self.client.close()

    def query(self, method, path, values, access):
        try:
            if access is None:
                require(
                    method == "GET"
                    and path
                    in (
                        "/fapi/v1/time",
                        "/fapi/v1/exchangeInfo",
                        "/fapi/v1/ticker/bookTicker",
                        "/fapi/v1/premiumIndex",
                    ),
                    "未支持的公开查询",
                )
                response = self.client.get(path, params=values)
            else:
                require(self.offset is not None and 0 <= stamp() - self.synced <= 25000, "服务器时间未同步")
                data = signed_request(access, method, path, values, stamp() + self.offset)
                headers = {"X-MBX-APIKEY": access.key}
                if method == "GET":
                    response = self.client.get(path + "?" + data, headers=headers)
                else:
                    headers["Content-Type"] = "application/x-www-form-urlencoded"
                    response = self.client.post(path, content=data, headers=headers)
        except httpx.HTTPError:
            raise ProbeError("模拟盘通信中断，未重试写入") from None
        return self.decode(response)

    @staticmethod
    def decode(response):
        try:
            answer = response.json()
        except ValueError:
            raise ProbeError(f"模拟盘返回非 JSON，HTTP {response.status_code}") from None
        code = answer.get("code") if isinstance(answer, dict) else None
        if response.status_code != 200 or (isinstance(code, int) and code < 0):
            value = code if isinstance(code, int) else "未返回"
            raise ProbeError(f"模拟盘返回 HTTP {response.status_code}，业务码 {value}")
        return answer

    def public(self, path, params):
        if path == "/fapi/v1/exchangeInfo":
            reply, _, _ = read_preflight(self.client, path, params)
            return self.decode(reply)
        return self.query("GET", path, params, None)

    def sync(self):
        response, started, now = read_preflight(self.client, "/fapi/v1/time", {})
        reply = self.decode(response)
        delay = now - started
        require(0 <= delay < 2500, "模拟盘时间同步耗时过高")
        self.offset = int(reply["serverTime"]) - (started + now) // 2
        self.synced = now
        return delay

    def account(self, access, name):
        config = self.query("GET", "/fapi/v1/accountConfig", {}, access)
        rules = self.query("GET", "/fapi/v1/symbolConfig", {"symbol": name}, access)
        position = self.query("GET", "/fapi/v3/positionRisk", {"symbol": name}, access)
        pending = self.query("GET", "/fapi/v1/openOrders", {"symbol": name}, access)
        pending_algo = self.query("GET", "/fapi/v1/openAlgoOrders", {"symbol": name}, access)
        limit = self.query("GET", "/fapi/v1/leverageBracket", {"symbol": name}, access)
        fee = self.query("GET", "/fapi/v1/commissionRate", {"symbol": name}, access)
        rows = [v for v in rules if v["symbol"] == name]
        require(len(rows) == 1, "模拟盘合约设置缺失")
        rows_margin = [v for v in limit if v["symbol"] == name]
        require(len(rows_margin) == 1 and rows_margin[0]["brackets"], "缺少模拟盘保证金分档")
        bracket = rows_margin[0]["brackets"][0]
        return dict(
            trade=config["canTrade"] is True,
            oneway=config["dualSidePosition"] is False,
            single_asset=config["multiAssetsMargin"] is False,
            isolated=rows[0]["marginType"].upper() == "ISOLATED",
            leverage=int(rows[0]["leverage"]),
            flat=all(decimal(p["positionAmt"]) == 0 for p in position),
            pending=len(pending) + len(pending_algo),
            maintenance=str(decimal(bracket["maintMarginRatio"])),
            taker=str(decimal(fee["takerCommissionRate"])),
        )

    def test(self, access, ticket):
        params = dict(
            symbol=symbol_code(ticket["symbol"]),
            side=ticket["side"],
            type="LIMIT",
            positionSide="BOTH",
            timeInForce="IOC",
            quantity=ticket["quantity"],
            price=ticket["price"],
        )
        require(
            params["side"] in ("BUY", "SELL")
            and decimal(params["quantity"]) > 0
            and decimal(params["price"]) > 0,
            "模拟委托无效",
        )
        reply = self.query("POST", TEST, params, access)
        require(isinstance(reply, dict) and reply.get("code", 200) in (0, 200), "测试接口响应不是成功回执")
        return dict(test=True, matched=False, endpoint=TEST)


def preview(venue, markets, name, side, nominal):
    info = markets[name]
    require(
        info["status"] == "TRADING" and info["contractType"] == "PERPETUAL" and "IOC" in info["timeInForce"],
        "合约状态不允许 IOC",
    )
    filters = {m["filterType"]: m for m in info["filters"]}
    qty_step = decimal(filters["LOT_SIZE"]["stepSize"])
    tick = decimal(filters["PRICE_FILTER"]["tickSize"])
    floor = decimal(filters["MIN_NOTIONAL"]["notional"])
    quote = venue.public("/fapi/v1/ticker/bookTicker", dict(symbol=name))
    qty_price = decimal(quote["askPrice"] if side == "BUY" else quote["bidPrice"])
    require(qty_price > 0 and tick > 0 and qty_step > 0, "模拟盘价格无效")
    rate = (qty_price / tick).to_integral_value(rounding=ROUND_FLOOR) * tick
    qty = (nominal / (rate * qty_step)).to_integral_value(rounding=ROUND_FLOOR) * qty_step
    if qty < decimal(filters["LOT_SIZE"]["minQty"]) or qty * rate < floor or qty * rate > nominal:
        return None
    return dict(
        symbol=name,
        side=side,
        quantity=format(qty, "f"),
        price=format(rate, "f"),
        notional=format(qty * rate, "f"),
    )


def settings(path, fields):
    if path is None:
        source = os.environ
    else:
        require(path.is_file() and not path.is_symlink(), "模拟盘配置不可用")
        text = path.read_text(encoding="utf-8-sig")
        if path.suffix == ".json":
            source = json.loads(text)
            require(isinstance(source, dict), "模拟盘配置格式无效")
            if source.get("algorithm") == "RSA":
                protected(path)
                require(source.get("origin") == DEMO and fields[1] not in source, "模拟盘专用配置不匹配")
                return DemoRsa(source.get(fields[0]), path.with_suffix(".pem"))
        else:
            source = {}
            for line in text.splitlines():
                field, sep, val = line.removeprefix("export ").partition("=")
                field = field.strip()
                if not sep or field not in fields:
                    continue
                require(field not in source, "模拟盘配置存在重复字段")
                source[field] = val.strip().strip('"').strip("'")
    require(all(isinstance(source.get(k), str) and source[k] for k in fields), "未配置指定的模拟盘专用凭据")
    return DemoAccess(*(source[k] for k in fields))


def probe(names, access, proxy, side, amount):
    require(0 < amount <= decimal("12"), "模拟盘校验额度须在12 USDT以内")
    require(side in ("BUY", "SELL"), "无效的订单方向")
    result = []
    with Demo(proxy) as service:
        response = service.public("/fapi/v1/exchangeInfo", {})
        markets = {v["symbol"]: v for v in response["symbols"]}
        for name in names:
            symbol_code(name)
            if name not in markets or markets[name]["status"] != "TRADING":
                result.append(dict(symbol=name, state="模拟盘未挂牌"))
                continue
            try:
                latency = service.sync()
                order = preview(service, markets, name, side, amount)
                if order is None:
                    result.append(dict(symbol=name, state="低于最小金额"))
                    continue
                row = dict(symbol=name, state="公开规则核验", rtt=latency, ticket=order)
                if access is not None:
                    row["account"] = service.account(access, name)
                    row["verification"] = service.test(access, order)
                    row["state"] = "仅测试接口通过"
                result.append(row)
            except ProbeError as exc:
                result.append(dict(symbol=name, state="未通过", reason=str(exc)))
    return dict(origin=DEMO, checked=stamp(), authenticated=access is not None, matching=False, items=result)


def main():
    parser = argparse.ArgumentParser(description="币安模拟盘规则及不撮合订单校验")
    parser.add_argument("symbols", nargs="+")
    parser.add_argument("--amount", type=decimal, default=decimal("5.88"))
    parser.add_argument("--side", choices=["BUY", "SELL"], default="SELL")
    parser.add_argument("--demo-test", action="store_true")
    parser.add_argument("--file", type=Path)
    parser.add_argument("--public-proxy", action="store_true")
    parser.add_argument("--key-env", default="CHAINL_DEMO_KEY")
    parser.add_argument("--secret-env", default="CHAINL_DEMO_SECRET")
    args = parser.parse_args()
    try:
        require(
            len(args.symbols) <= 20 and len(set(args.symbols)) == len(args.symbols), "每次核对1至20个不同合约"
        )
        require(not args.file or args.demo_test, "私有测试需要显式指定 --demo-test")
        require(args.key_env != args.secret_env, "凭据字段不可重复")
        access = settings(args.file, (args.key_env, args.secret_env)) if args.demo_test else None
        proxy = os.getenv("CHAINL_MARKET_PROXY") if args.public_proxy else None
        report = probe(args.symbols, access, proxy, args.side, args.amount)
        print(json.dumps(report, ensure_ascii=False))
        if any(row["state"] == "未通过" for row in report["items"]):
            raise SystemExit(2)
    except ProbeError as error:
        raise SystemExit(str(error)) from None
    except (ValueError, KeyError, TypeError, IndexError, OSError, httpx.HTTPError):
        raise SystemExit("模拟盘配置或响应格式无效，未通过校验") from None


if __name__ == "__main__":
    main()
