from __future__ import annotations

import hashlib
import json
import math

from microstructure.watch import atomic_json


def location(folder, boundary, symbol):
    if not symbol.isalnum() or boundary % 3600:
        raise ValueError("无效的成交记录路径")
    return folder / "books" / str(boundary) / f"{symbol}.json"


def validate(data, boundary, symbol, stamp):
    if data["time"] != stamp or data["boundary"] != boundary or data["symbol"] != symbol:
        raise ValueError("订单簿与成交时间或合约不符")
    book = data["book"]
    if not -2000 <= stamp - int(book["E"]) <= 30000:
        raise ValueError("订单簿时间超出范围")
    for name, direction in (("bids", -1), ("asks", 1)):
        last = None
        if not book[name]:
            raise ValueError("订单簿缺少单边报价")
        for price, amount in book[name]:
            p, q = float(price), float(amount)
            if not 0 < p < math.inf or not 0 < q < math.inf:
                raise ValueError("价格或委托量无效")
            if last is not None and direction * (p - last) <= 0:
                raise ValueError("订单簿档位顺序错误")
            last = p
    if float(book["bids"][0][0]) >= float(book["asks"][0][0]):
        raise ValueError("买卖价发生交叉")


def save(folder, boundary, symbol, stamp, book, rules):
    path = location(folder, boundary, symbol)
    data = dict(boundary=boundary, symbol=symbol, time=stamp, book=book, rules=rules)
    validate(data, boundary, symbol, stamp)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, data)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(folder, boundary, order):
    raw = location(folder, boundary, order["symbol"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != order["book_sha256"]:
        raise ValueError("成交盘口摘要不符")
    data = json.loads(raw)
    validate(data, boundary, order["symbol"], order["ts"])
    return data
