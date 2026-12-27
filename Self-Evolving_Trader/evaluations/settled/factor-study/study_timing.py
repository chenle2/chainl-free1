from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
import csv
import math
import sys
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from decision_clock import write_table
from family_report import ROOT

SAMPLES = [
    (
        "breadth-memory",
        "反弹后的净空头管理",
        "receipt.json",
        "results",
        "review.json",
        "accepted",
        "08:57:35",
        728,
        4,
    ),
    (
        "review-horizons",
        "不同复盘期限",
        "index.json",
        "accounts",
        "verified.json",
        "screen",
        "09:16:11",
        636,
        4,
    ),
    (
        "winner-follow",
        "盈利集中度和减仓",
        "receipt.json",
        "accounts",
        "verified.json",
        "consider",
        "09:34:11",
        708,
        5,
    ),
    (
        "planned-volatility",
        "调仓时调整风险预算",
        "verified.json",
        "accounts",
        "report.json",
        "qualified",
        "09:45:36",
        1396,
        4,
    ),
    (
        "review-allocation",
        "两项策略的资金分配",
        "verified.json",
        "profiles",
        "assessment.json",
        "passed",
        "10:15:26",
        997,
        4,
    ),
    (
        "late-signals",
        "下单前复核原信号",
        "registry.json",
        "profiles",
        "review.json",
        "qualified",
        "10:26:16",
        1492,
        3,
    ),
    (
        "allocation-timing",
        "固定比例和持仓匹配",
        "receipt.json",
        "scores",
        "result.json",
        "passed",
        "10:37:14",
        670,
        4,
    ),
    (
        "selective-short-review",
        "定向与分散减空",
        "manifest.json",
        "paths",
        "checked.json",
        "numeric",
        "11:12:37",
        1466,
        5,
    ),
]
HOME = ROOT / "iteration-speed"


def local(t):
    return datetime.fromtimestamp(t + 28800, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def summary():
    rows = []
    proof = {}
    for key, label, receipt, base, outcome, field, at, duration, workers in SAMPLES:
        directory = ROOT / key
        manifest = directory / outcome
        result = read(manifest)
        proof[str(manifest)] = digest(manifest)
        source = directory.with_suffix(".json")
        proof[str(source)] = digest(source)
        issued = read(source)["issued_ms"] / 1000
        first = datetime.fromisoformat("2026-12-27T" + at + "+00:00").timestamp()
        stop = first + duration
        assert issued < first < stop
        count = 0
        elapsed = 0
        limits = set()
        funds = set()
        clocks = set()
        periods = set()
        receipt_count = 0
        failures = 0
        for path in sorted(directory.glob(f"*/{receipt}")):
            if path.parent.name.startswith("performance"):
                continue
            item = read(path)
            files = item.get("tables", item.get("files"))
            file = path.parent / (base + ".csv")
            assert files[file.name] == digest(file)
            proof[str(path)] = digest(path)
            receipt_count += 1
            lost = item.get("failed", item.get("missing", item.get("failure", 0)))
            failures += int(lost)
            with file.open(encoding="utf-8-sig") as stream:
                data = list(csv.DictReader(stream))
            for row in data:
                count += 1
                elapsed += int(row.get("总小时") or row["小时"])
                periods.add(int(row["年"]))
                limits.add(row.get("费用") or row.get("情景"))
                clocks.add((row.get("费用") or row.get("情景"), int(row["延迟"])))
                funds.add(row["版本"])
        assert (
            periods.issuperset(set(range(2023, 2027)))
            and len(clocks) == 5
            and limits == {"regular", "pressure"}
        )
        assert failures == 0 and receipt_count in (10, 12, 24)
        qualified = result[field]
        rows.append(
            [
                label,
                key,
                local(int(issued)),
                local(first),
                local(stop),
                duration,
                workers,
                min(periods),
                max(periods),
                len(clocks),
                len(funds),
                count,
                elapsed,
                count * 60 / duration,
                failures,
                int(bool(qualified)),
            ]
        )
    assert sum(r[11] for r in rows) == 14640 and sum(r[12] for r in rows) == 127431360
    HOME.mkdir(exist_ok=True)
    file, signature = write_table(
        HOME,
        "runs",
        "主题 试验目录 方案固定北京时间 计算开始北京时间 计算结束北京时间 计算秒数 并行进程 起始年 最后年 费用延迟组合 每组版本数量 年度路径数 账户小时数 每分钟路径数 失败路径 主方案通过数值筛选",
        rows,
    )
    meta = dict(
        code=digest(Path(__file__)),
        proofs=proof,
        summary={file: signature},
        paths=sum(r[11] for r in rows),
        account_hours=sum(r[12] for r in rows),
        promoted=sum(r[15] for r in rows),
        notes="计算时间来自本轮cl-pve离线任务的实际输出，不包括代码开发、数据传输和二次核算。部分任务并行运行。起点、替补合约、成本和延迟会重复使用同一市场区间，不能把路径数或账户小时数视为独立样本数。",
    )
    frozen(HOME / "runs.json", meta)
    print(len(rows), meta["paths"], meta["account_hours"], meta["promoted"], digest(HOME / "runs.json"))
    return rows


def check_timing(ticket):
    assert ticket.isalnum()
    location = ROOT / "selective-short-review"
    source = location / "performance" / ticket
    path = source / "verified.json"
    data = read(path)
    assert data["source"] == digest(Path(__file__).with_name("parallel_measure.py"))
    assert data["details"] == digest(source / "work.csv")
    with (source / "work.csv").open(encoding="utf-8-sig") as stream:
        part = list(csv.DictReader(stream))
    assert len(part) == 50 and sum(int(r["路径数"]) for r in part) == 2700
    observed = 0
    for key, item in data["results"].items():
        previous = location / key
        original = read(previous / "manifest.json")
        assert item["original"] == digest(previous / "manifest.json")
        assert item["equal"] and item["hashes"][0] == item["hashes"][1] and item["error"] == 0.0
        assert all(digest(previous / f) == v for f, v in original["files"].items())
        assert all(item["files"][k] == v for k, v in original["files"].items() if k != "series.npz")
        observed += math.prod(item["size"])
    assert data["paths"] == 2700 and data["observations"] == observed == 23483520 and data["cases"] == 152295
    assert data["original_seconds"] == 1466 and abs(1466 / data["seconds"] - data["speed"]) < 1.0e-10
    tables = [
        [data["original_workers"], 10, 1466, 2700, observed, 2700 * 60 / 1466, 1.0],
        [
            data["workers"],
            len(part),
            data["seconds"],
            2700,
            observed,
            2700 * 60 / data["seconds"],
            data["speed"],
        ],
    ]
    name, h = write_table(
        HOME,
        "parallel-" + ticket,
        "并行进程 任务分片 计算秒数 年度路径 账户小时 每分钟路径数 相对基准速度",
        tables,
    )
    frozen(
        HOME / ("measured-" + ticket + ".json"),
        dict(
            reference=digest(path),
            script=digest(Path(__file__)),
            files={name: h},
            equivalent=True,
            notes="以相同历史数据重新计算。分片和进程数量同时改变，不能分离两项调整的单独贡献。",
        ),
    )
    print(tables)


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary()
    else:
        check_timing(sys.argv[1])
