from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import os
import time
import httpx
import numpy as np
from sim.group_ledger import frozen, read
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pressure_audit import HOME, tab
from pressure_forward_market import NAMES, frame, request, history, ROOT as FRONT, FIRST
from pressure_forward_account import funding, inspect
from pressure_forward_tilt import receipt, register, execute

PLAN = HOME / "partial-tape-73.json"
KEY = "f2e01ffda2fa3ff77bae2ba2f01fc602d3192efb38a64270803a3a8524e8af29"
SPEC = read(PLAN)["design"]
ROOT = HOME / "partial-tape-73"


def download(client, symbol, length):
    start = SPEC["起点"]
    end = start + length * 60
    dest = ROOT / str(length) / "records" / f"{symbol}.json"
    if not dest.exists():
        assert end < time.time() < start + 3600
        args = dict(
            symbol=symbol, interval="1m", startTime=start * 1000, endTime=end * 1000 - 1, limit=length
        )
        prices = request(client, "/fapi/v1/klines", args)
        now = time.time_ns() // 1000000
        assert end * 1000 <= now < (start + 3600) * 1000
        frame(prices, start, end)
        frozen(dest, dict(symbol=symbol, timestamp=now, plan=KEY, values=prices))
    contents = read(dest)
    assert (
        contents["symbol"] == symbol
        and contents["plan"] == KEY
        and end * 1000 <= contents["timestamp"] < (start + 3600) * 1000
    )
    return frame(contents["values"], start, end), str(dest.relative_to(ROOT)), digest(dest)


def calculate(raw):
    t = SPEC["起点"]
    trial = register(False)
    ref, weights, main, values = receipt(t, trial, False)
    premium, fingerprint = funding(t)
    prev = history(t)[-1, :, 3]
    quote = np.column_stack(
        [raw[0, :, 0], raw[-1, :, 3], premium, values["volume"], values["tick"], np.ones(20), prev]
    )
    accounts = {}
    coins, matched = inspect(t, main, quote, values, raw, accounts)
    positions = {}
    report, detail = execute(positions, t, main, quote, values, raw, weights)
    assert len(report) == 48 and len(detail) == 960
    metrics = []
    for fields in report:
        _, label, model, delay, wealth, phase, strength = fields[:7]
        current = [q for q in detail if q[1] == label and q[6] == strength]
        assert len(current) == 20
        best = max(current, key=lambda x: x[20])
        weak = min(current, key=lambda x: x[20])
        delta = sum(v[20] for v in current)
        assert abs(delta - fields[11]) < 1.0e-6
        if not strength:
            assert abs(accounts[label].cash - fields[8]) < 1.0e-6
        if phase == 1:
            assert fields[8] == 10000.0
        metrics.append(
            [
                label,
                model,
                delay,
                wealth,
                phase,
                strength,
                fields[9],
                delta,
                *fields[12:18],
                fields[18],
                fields[20],
                best[7],
                best[20],
                weak[7],
                weak[20],
            ]
        )
    return metrics, ref, fingerprint


def archive(length):
    assert length in SPEC["分钟"]
    with (
        httpx.Client(proxy=os.environ["CHAINL_MARKET_PROXY"], trust_env=False, timeout=12.0) as client,
        ThreadPoolExecutor(max_workers=3) as pool,
    ):
        values = list(pool.map(lambda name: download(client, name, length), NAMES))
    raw = np.stack([q[0] for q in values], axis=1)
    output = ROOT / str(length)
    saved = output / "tape.npy"
    if not saved.exists():
        np.save(saved, raw, allow_pickle=False)
    else:
        np.testing.assert_array_equal(np.load(saved, allow_pickle=False), raw)
    metrics, reference, proof = calculate(raw)
    record = output / "comparisons.csv"
    write_csv(
        record,
        "账户 模型 延迟 复投 相位 强度 净收益 同额差 行情 成交时点 滑点 手续费 资金费 退出准备变化 成交改变 成交数 最佳合约 最高增量 最差合约 最低增量".split(),
        metrics,
    )
    frozen(
        output / "proof.json",
        dict(
            code=digest(Path(__file__)),
            activity=reference,
            plan=KEY,
            funding=proof,
            table=digest(record),
            market=digest(saved),
            archives={j[1]: j[2] for j in values},
        ),
    )
    print("完成", length, len(metrics), raw.shape)
    print([q[:8] for q in metrics if q[1] == 56 and not q[3] and not q[4]])


def confirm():
    final = history(FIRST + 3600)
    results = []
    for length in SPEC["分钟"]:
        output = ROOT / str(length)
        proof = read(output / "proof.json")
        assert proof["code"] == digest(Path(__file__)) and proof["plan"] == KEY
        assert all(digest(ROOT / k) == v for k, v in proof["archives"].items())
        assert (
            digest(output / "tape.npy") == proof["market"]
            and digest(output / "comparisons.csv") == proof["table"]
        )
        previous = np.load(output / "tape.npy", allow_pickle=False)
        revised = final[:length]
        diff = abs(previous - revised)
        records, _, _ = calculate(revised)
        original = tab(output / "comparisons.csv")
        deltas = [abs(r[6] - p.净收益) for r, p in zip(records, original.itertuples(), strict=True)]
        results.append(
            [
                length,
                int((diff > 1.0e-8).any(axis=2).sum()),
                float(diff.max()),
                max(deltas),
                sum(v > 1.0e-6 for v in deltas),
            ]
        )
    print(results, flush=True)
    file = ROOT / "corrections.csv"
    write_csv(file, "分钟 修订行 最大字段差 最大账户损益差 变动账户".split(), results)
    frozen(
        ROOT / "proof.json",
        dict(
            code=digest(Path(__file__)),
            plan=KEY,
            partial={str(k): digest(ROOT / str(k) / "proof.json") for k in SPEC["分钟"]},
            market=digest(FRONT / "tape" / str(FIRST + 3600) / "receipt.json"),
            table=digest(file),
        ),
    )


if __name__ == "__main__":
    assert digest(PLAN) == KEY and all(digest(Path(p)) == h for p, h in read(PLAN)["inputs"].items())
    if sys.argv[1] == "verify":
        confirm()
    else:
        archive(int(sys.argv[1]))
