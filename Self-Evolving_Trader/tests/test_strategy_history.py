from __future__ import annotations

import csv
from itertools import product
import io

from fastapi.testclient import TestClient
import pytest

from microstructure.watch import atomic_json
from sim.forward_report import LABELS
from sim.group_ledger import frozen, read
from sim.live_table import write
from sim.regime_observation import digest
from sim.strategy_history import HOURS, analyze, publish
from web.monitor import create_app


def profiles(trial):
    compound = {
        "growth-short",
        "cycle-momentum",
        "base-relative",
        "blend-half",
        "blend-third",
        "paired-third",
        "regime-half",
    }
    catalog = {}
    lengths = {}
    configs = []
    for label in LABELS:
        step = {"positions-12h": 12, "positions-24h": 24, "rate": 48}.get(label, 6)
        lengths[label] = step
        src = trial / label / "model.json"
        active = int(label in compound)
        frozen(src, dict(spec=dict(members=[dict(stride=step)]), reinvest=bool(active)))
        catalog[label] = digest(src)
        configs.append((label, active, 1))
        if active and label != "growth-short":
            configs.append((label, 0, 0))
    frozen(trial / "trial.json", dict(capital=10000, versions=catalog))
    return lengths, configs


def examples(folder):
    trial = folder / "forward"
    source = folder / "input"
    source.mkdir()
    lengths, configs = profiles(trial)
    files = {}
    for complete, annual, span in ((False, "common", "comparison"), (True, "full", "cycle")):
        rows = []
        totals = []
        for (key, cap, official), (tier, lags) in product(configs, (("regular", 3), ("pressure", 2))):
            count = (lengths[key] if complete else 6) * lags
            fixed = [tier, key, cap, official]
            measures = [12.0, 15.0, -12.0, -6.0, 0.03, -0.04, 9500.0, 500.0, 0.8, 0.7]
            for y, exclude in ((2023, 0), (2024, 0), (2025, 0), (2026, 0), (2026, 1)):
                hours = HOURS[y]
                rows.append(
                    [
                        y,
                        exclude,
                        *fixed,
                        hours,
                        count,
                        0,
                        1.0,
                        0.5,
                        1.2,
                        count,
                        7,
                        *measures,
                        "AAAUSDT",
                        hours * 0.2,
                    ]
                )
            for scope, n in (("四年", 4), ("前三年", 3), ("剔除LAB并递补", 4)):
                hours = sum(list(HOURS.values())[:n])
                totals.append(
                    [scope, *fixed, hours, n * count, 1.0, n, 1.0, 0.5, n * count, 7 * n, *measures]
                )
        measures = " 平均回撤 最差回撤 最差日 最差小时 成本每小时 资金费每小时 平均持仓 调仓每小时 扣当年第一合约 扣年度最佳三天"
        for name, title, table in [
            (
                annual,
                "年 剔除LAB 情景 策略 复投 原配置 小时 路径 未完成 每小时 最差起点 最佳起点 盈利路径 盈利月"
                + measures
                + " 最大贡献 合约贡献",
                rows,
            ),
            (
                span,
                "区间 情景 策略 复投 原配置 小时 路径 每小时 盈利年 最弱年 最低路径 盈利路径 盈利月"
                + measures,
                totals,
            ),
        ]:
            path = source / (name + ".csv")
            write(path, title.split(), table)
            files[path.name] = digest(path)
    frozen(source / "summary.json", dict(files=files, trial=digest(trial / "trial.json"), failed=0))
    return source, trial


def test_history_exports_and_published_data(tmp_path):
    source, trial = examples(tmp_path)
    path = tmp_path / "strategy-history.json"
    with TestClient(create_app(tmp_path)) as api:
        assert api.get("/api/strategy-history").status_code == 204
        history, checksum = publish(source, trial, path)
        assert checksum == digest(path)
        assert api.get("/api/strategy-history").json() == history
        assert 'id="historyTable"' in api.get("/").text
        assert "historyTable" in api.get("/strategy-history.js").text
        for phase, table in product(("common", "full"), ("total", "years")):
            parameters = dict(phases=phase, table=table, evidence=history["evidence"])
            out = api.get("/api/strategy-history.csv", params=parameters)
            assert out.status_code == 200 and out.content.startswith(b"\xef\xbb\xbf")
            rows = list(csv.DictReader(io.StringIO(out.content.decode("utf-8-sig"))))
            assert len(rows) == (144 if table == "total" else 240)
            assert "attachment" in out.headers["content-disposition"]
            first = next(r for r in rows if r["策略编号"] == "rate" and r["成交情景"] == "常规")
            assert int(first["路径数"]) == (6 if phase == "common" else 48) * 3 * (
                4 if table == "total" else 1
            )
        origin = "/api/strategy-history.csv?phases=common&table=total&evidence=old"
        assert api.get(origin).status_code == 409
        assert api.get(origin.replace("common", "bad")).status_code == 422
        atomic_json(path, dict(history, capital=9))
        assert api.get("/api/strategy-history").status_code == 503
        assert api.get(origin).status_code == 503


@pytest.mark.parametrize(
    ("file", "col", "wrong"),
    [
        ("common.csv", "小时", "2"),
        ("full.csv", "策略", "无对应策略"),
        ("comparison.csv", "每小时", "4"),
        ("cycle.csv", "平均回撤", "nan"),
        ("full.csv", "合约贡献", "-100"),
        ("common.csv", "复投", "2"),
        ("cycle.csv", "最差日", "0"),
        ("common.csv", "未完成", "1"),
    ],
)
def test_unaligned_values_cannot_replace_a_checked_history(tmp_path, file, col, wrong):
    source, trial = examples(tmp_path)
    output = tmp_path / "strategy-history.json"
    _, first = publish(source, trial, output)
    current = source / file
    with current.open(encoding="utf-8-sig") as f:
        headers, *rows = csv.reader(f)
    rows[0][headers.index(col)] = wrong
    write(current, headers, rows)
    with pytest.raises(ValueError, match="摘要不同"):
        analyze(source, trial)
    meta = read(source / "summary.json")
    meta["files"][file] = digest(current)
    atomic_json(source / "summary.json", meta)
    with pytest.raises(ValueError):
        publish(source, trial, output)
    assert digest(output) == first
