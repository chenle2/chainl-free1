import json
from hashlib import sha256
from .demo_preflight import require, decimal

PLAN = "31910257aca993275f292d55d454ceb0fa8487594000d60166a545e00ad41278"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def audited(root, at, terms):
    area = root / "prompt-orders" / str(at)
    board = root / "prompt-board" / f"{at}.json"
    ack = read(area / "receipt.json")
    t = at - 900
    locked = root / "pilot-controlled" / str(t)
    detail = read(locked / "intent.json")
    seal = read(locked / "receipt.json")
    header = read(board)
    require(ack["file"] == digest(board) and ack["raw"] == digest(area / "quote.json"), "意向摘要不一致")
    require(
        digest(locked / "intent.json") == seal["input"] and seal["plan"] == PLAN == detail["plan"],
        "官方模拟意向核对失败",
    )
    require(
        detail["action"] == at
        and detail["when"] == t
        and detail["paper"] is True
        and detail["issued"] <= seal["received"] < at * 1000,
        "决策落在窗口外",
    )
    require(header["checksum"] == sha256(header["data"].encode()).hexdigest(), "公开意向与原始记录不匹配")
    packet = json.loads(header["data"])
    raw = read(area / "quote.json")
    require(
        packet["action"] == at
        and packet["until"] == at + 60
        and packet["paper"] is True
        and packet["source"] == ack["raw"]
        and raw["context"]["input"] == digest(locked / "receipt.json"),
        "意向和预先记录不一致",
    )
    require(
        packet["previous"] == digest(root / "pilot-controlled" / "account" / f"{t}.json"),
        "上一时点账本未核对",
    )
    require(
        packet["before"]
        < at * 1000
        <= packet["minutes"]
        <= packet["verified"]
        <= packet["created"]
        <= ack["published"]
        < packet["until"] * 1000,
        "报价时间无效",
    )
    result = packet["result"]
    targets = {k["symbol"]: k["side"] for k in result["targets"] if k["symbol"] in terms.symbols}
    keys = detail["data"]["universe"]
    meta = detail["data"]
    require(len(targets) <= 2 and len(keys) == len(set(keys)) == 20, "交易合约重复")
    for name, direction in targets.items():
        i = keys.index(name)
        require(
            direction in [-1, 1]
            and 0.005 <= float(meta["scores"][i]) * direction <= 0.25000001
            and (direction == 1 or not meta["warning"][i]),
            "目标仓位或保护不符",
        )
    first = result["fresh"][0]
    require(first["scale"] == 1 and not first["blocked"], "只接受基础仓位")
    intents = {}
    for item in first["orders"]:
        name = item["symbol"]
        if name not in terms.symbols:
            continue
        require(name not in intents and item["side"] == targets.get(name), "开仓方向与计划不一致")
        opened, exchange, received = packet["events"][name]
        require(
            item["snapshot"] == received
            and item["exchange"] == exchange
            and at * 1000 <= exchange <= received + 250
            and packet["minutes"] <= opened <= received <= packet["verified"],
            "盘口时点不一致",
        )
        require(
            packet["created"] - min(opened, exchange) <= 2500
            and 0 < decimal(item["notional"]) <= terms.limit,
            "报价过期或名义超出限定",
        )
        require(
            decimal(item["visible"]) >= decimal(item["qty"]) * 5 and decimal(item["spread_bps"]) <= 20,
            "盘口不足",
        )
        intents[name] = item
    if packet["unavailable"]:
        intents.clear()
    return targets, intents, ack["file"], ack["published"], packet["events"], first["skipped"]
