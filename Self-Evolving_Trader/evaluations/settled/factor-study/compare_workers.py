from __future__ import annotations
from pathlib import Path
import csv
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from decision_clock import write_table
from family_report import ROOT
from study_timing import HOME as SUMMARY

HOME = ROOT / "selective-short-review"
OUT = HOME / "performance"
KEY = digest(ROOT / "selective-short-review.json")
BASE_TIME = 1466


def compare():
    root = Path(__file__).parent
    entries = []
    files = {}
    base = read(SUMMARY / "runs.json")
    assert (
        base["paths"] == 14640 and digest(HOME / "checked.json") == base["proofs"][str(HOME / "checked.json")]
    )
    histories = []
    cells = []
    for key, script, workers in (("p12a", "parallel_measure.py", 12), ("p17a", "balanced_measure.py", 17)):
        location = OUT / key
        proof = location / "verified.json"
        current = read(proof)
        files[key] = digest(proof)
        assert current["workers"] == workers and current["source"] == digest(root / script)
        assert current["reference"] == KEY and current["original_seconds"] == BASE_TIME
        assert current["details"] == digest(location / "work.csv")
        assert (
            len(current["results"]) == 10
            and current["cases"] == 152295
            and current["observations"] == 23483520
            and current["paths"] == 2700
        )
        assert all(
            v["equal"] and v["error"] == 0 and v["hashes"][0] == v["hashes"][1]
            for v in current["results"].values()
        )
        assert all(
            v["original"] == digest(HOME / name / "manifest.json") for name, v in current["results"].items()
        )
        assert all(not v["changed"] for v in current["results"].values())
        with (location / "work.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))[1:]
        assert len(rows) == 50 and all(int(v[6]) == 54 for v in rows)
        signatures = {tuple(r[:6]): (int(r[6]), int(r[7])) for r in rows}
        assert len(signatures) == 50 and sum(v[0] for v in signatures.values()) == 2700
        if not histories:
            entries.append(
                [5, 10, BASE_TIME, 2700, 23483520, 152295, 2700 * 60 / BASE_TIME, 1.0, 0.0, None, None]
            )
        else:
            assert current["worker"] == histories[0]["source"]
            assert current["results"] == histories[0]["results"]
            assert cells[0] == signatures
            assert histories[-1]["started"] + histories[-1]["seconds"] * 1000 < current["started"]
        elapsed = {12: 618, 17: 403}[workers]
        assert 0.0 <= elapsed - current["seconds"] < 75.0
        scale = BASE_TIME / elapsed
        assert abs(BASE_TIME / current["seconds"] - current["speed"]) < 1.0e-7
        entries.append(
            [
                workers,
                len(rows),
                elapsed,
                2700,
                23483520,
                152295,
                2700 * 60 / elapsed,
                scale,
                100 * (1.0 - elapsed / BASE_TIME),
                current["cpu_mean"],
                100.0 * current["cpu_mean"] / workers,
            ]
        )
        histories.append(current)
        cells.append(signatures)
    contents = dict(
        [
            write_table(
                SUMMARY,
                "speeds",
                "进程数 分片 服务完整秒数 年度路径 逐小时损益条数 局部观察条数 每分钟年度路径 相对5进程速度 用时减少百分比 子进程平均使用逻辑处理器数 所分配处理器利用百分比",
                entries,
            )
        ]
    )
    result = dict(
        records=files,
        files=contents,
        program=digest(Path(__file__)),
        same=True,
        comparison=entries[1][2] / entries[2][2],
        budget=BASE_TIME,
        account_hours=23483520,
        notes="5进程为原记录。12进程和17进程使用同一组50份任务，按服务完整耗时比较。复算内部计时另见各自的校验记录，数组逐项相等。计时不含研究设计、人工复核、两机同步及等待新增行情。重复测试不计入策略迭代次数。",
    )
    frozen(SUMMARY / "benchmark.json", result)
    print(entries)
    print("相同分片速度比", result["comparison"])


if __name__ == "__main__":
    compare()
