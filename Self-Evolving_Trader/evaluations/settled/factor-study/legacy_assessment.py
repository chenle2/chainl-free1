from __future__ import annotations
import sys
from pathlib import Path
import math
from sim.basket import utc, timestamp
from sim.group_ledger import read, frozen
from sim.live_table import write
from sim.regime_observation import digest

LIVE = Path("evaluations/live")
OUT = LIVE / "forward-desk/legacy-prices"


def assess(root):
    raw = read(root / "quotes.json")
    fixed = raw["fixed_since_ms"] // 1000
    old = set(raw["fixed"]["perp"])
    assert len(old) == 20
    daily = []
    results = []
    prior = {}
    for file in sorted((LIVE / "iterations").glob("original.*.json")):
        sample = read(file)
        stats = sample["summary"]
        name = stats["uid"].split(".")[1]
        f = root / name / "model.json"
        m = read(f)
        if m["spec"]["kind"] == "rate":
            continue
        assert set(m["spec"]["symbols"]) == old and digest(f) == stats["version"]
        prior[name] = dict(model=digest(f), summary=digest(file))
        fit = timestamp(m["validation_end"] if "validation_end" in m else m["fit_end"])
        start = stats["first"]
        last = stats["end"]
        assert start < fit < last < fixed
        points = sample["months"]
        assert len(points) == 8 and stats["comparisons"][0]["hours"] == 5712
        assert all(row["fit_end"] < row["start"] for row in points)
        assert any(item["start"] == fit for item in points)
        endpoint = start
        for r in points:
            assert r["start"] == endpoint
            endpoint += r["hours"] * 3600
            daily.append(
                [
                    name,
                    utc(r["start"]),
                    utc(endpoint),
                    r["hours"],
                    r["net"][0],
                    r["net"][0] / r["hours"],
                    r["mdd"][0] * 100,
                    int(r["start"] >= fit),
                ]
            )
        assert endpoint == last
        rate = math.fsum(r["net"][0] for r in points) / 5712
        assert abs(rate - stats["comparisons"][0]["base"]) < 1.0e-6
        active = [r for r in points if r["start"] >= fit]
        after = math.fsum(r["net"][0] for r in active)
        length = sum(r["hours"] for r in active)
        peak = max(r["net"][0] for r in active)
        results.append(
            [
                name,
                utc(start),
                utc(fit),
                utc(last),
                utc(fixed),
                rate,
                length,
                after,
                after / length,
                len(active),
                sum(r["net"][0] > 0 for r in active),
                peak,
                after - peak,
                max(r["mdd"][0] for r in active) * 100,
            ]
        )
    assert len(results) == 8 and len(daily) == 64
    OUT.mkdir(exist_ok=True, parents=True)
    files = {}
    for f, cols, records in [
        (
            "accounts",
            "账户 统计起点 拟合或验证截止 收益截止 确定币池 全期每小时 截止后时数 截止后净收益 截止后每小时 观察月份 盈利月份 最佳月份收益 扣除最佳月份余值 截止后最差月内回撤",
            results,
        ),
        ("monthly", "账户 开始UTC 截止UTC 小时 净收益 每小时 月内回撤 拟合后", daily),
    ]:
        path = OUT / (f + ".csv")
        assert all(len(r) == len(cols.split()) for r in records)
        write(path, cols.split(), records)
        files[path.name] = digest(path)
    frozen(
        OUT / "confirmed.json",
        dict(
            code=digest(Path(__file__)),
            inputs=prior,
            results=files,
            symbols=sorted(old),
            fixed_since=fixed,
            scope="沿用后来确定的固定币池，拆分模型参数对应的时间区间。各月重算，汇总为金额之和。",
        ),
    )
    print("核对", len(daily), len(results), utc(fixed), [(r[0], round(r[8], 4)) for r in results])


if __name__ == "__main__":
    assess(Path(sys.argv[1]))
