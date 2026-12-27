from __future__ import annotations
import sys
import csv
from pathlib import Path
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from decision_clock import DESK, ROOT, SOURCE, write_table, bjt
from sim.strategy_history import configurations


def tab(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def active_positions(key, stop):
    folder = DESK / "initial-limits" / str(stop)
    prices = [r for r in tab(folder / "contribution.csv") if r["编号"] == key]
    assert len(prices) == 20
    value = max(prices, key=lambda r: float(r["贡献"]))
    low = min(prices, key=lambda r: float(r["贡献"]))
    return value["合约"], float(value["贡献"]), low["合约"], float(low["贡献"])


def analyze(stop):
    assert stop in (1798376400, 1798380000)
    paths = {}

    def collect(p):
        paths[str(p)] = digest(p)
        return read(p)

    trial = collect(SOURCE / "trial.json")
    history = collect(ROOT / "strategy-history.json")
    review = collect(ROOT / f"forward-review/snapshots/{stop}/summary.json")
    funds = collect(ROOT / f"funds/snapshots/{stop}/summary.json")
    actual = collect(DESK / f"initial-limits/{stop}/outcome.json")
    bodies = collect(DESK / f"continuous-review/snapshots/{stop}/verified.json")
    assert trial["capital"] == history["capital"] == funds["initial"] == 10000
    assert history["trial"] == review["trial"] == digest(SOURCE / "trial.json")
    assert review["through"] == funds["through"] == bodies["through"] == stop and funds["paper"]
    assert (
        sum(len(v["hours"]) for v in (read(SOURCE / k / "paper.json") for k in trial["versions"]))
        == 18 * review["hours"]
    )
    for proof, location, field in [
        (funds, ROOT / f"funds/snapshots/{stop}", "files"),
        (actual, DESK / f"initial-limits/{stop}", "files"),
        (bodies, DESK / f"continuous-review/snapshots/{stop}", "tables"),
    ]:
        for name, v in proof[field].items():
            assert digest(location / name) == v
            paths[str(location / name)] = v
    measured = {q["id"]: q for q in review["rows"]}
    structure = configurations(SOURCE)
    period = history["full"]["total"]
    record = {(q["id"], q["invest"], q["tier"]): q for q in period if q["scope"] == "四年"}
    stress = {
        r["策略"]: r
        for r in tab(DESK / f"continuous-review/snapshots/{stop}/summary.csv")
        if r["区段"] == "整个区间" and r["版本"] == "0"
    }
    table = []
    for (uid, invest), official in structure.items():
        regular = record[uid, invest, "regular"]
        severe = record[uid, invest, "pressure"]
        assert (
            regular["hours"] == severe["hours"] == 34896
            and official == regular["official"] == severe["official"]
        )
        row = measured[uid]
        if official:
            assert row["hours"] == review["hours"] and abs(float(stress[uid]["净收益"]) - row["net"]) < 1e-6
            live = [
                bjt(trial["start"]),
                bjt(stop),
                row["hours"],
                row["net"],
                row["rate"],
                row["last"],
                row["fills"],
                float(stress[uid]["观测回撤"]),
                row["leader"],
                row["top"],
                row["net"] - row["top"],
                row["worst"],
                row["bottom"],
            ]
        else:
            live = [None] * 13
        table.append(
            [
                uid,
                regular["name"],
                int(invest),
                int(official),
                regular["rate"],
                severe["rate"],
                severe["positive_years"],
                severe["months"],
                severe["weakest"],
                severe["low"],
                severe["tail"],
                severe["day"],
                severe["without_top"],
                severe["without_days"],
                *live,
            ]
        )
    assert len(table) == 24 and sum(q[3] for q in table) == 18
    table.sort(key=lambda v: -v[5])
    directory = ROOT / f"funds/snapshots/{stop}"
    years = tab(directory / "history.csv")
    rates = {(r["情景"], r["策略"], int(r["本金"]), int(r["上限"])): r for r in years}
    earlier = {
        (r["策略"], int(r["上限"])): r for r in tab(directory / "early.csv") if r["情景"] == "pressure"
    }
    cases = tab(directory / "simulation.csv")
    limited = []
    for item in cases:
        name = item["策略"]
        amount = int(item["上限"])
        old = rates["regular", name, 10000, amount]
        heavy = rates["pressure", name, 10000, amount]
        smaller = rates["pressure", name, amount, amount]
        early = earlier.get((name, amount))
        net = float(item["净收益"])
        best, plus, worst, loss = active_positions(item["编号"], stop)
        assert abs(net - float(item["每小时"]) * int(item["小时"])) < 1e-6
        assert (
            abs(
                net
                - float(item["中间价损益"])
                + sum(float(item[c]) for c in ("价差滑点", "手续费", "资金费", "退出成本"))
            )
            < 1.0e-6
        )
        if amount == 10000:
            assert abs(float(heavy["按年重置每小时"]) - record[name, False, "pressure"]["rate"]) < 1.0e-6
        fields = [
            "按年重置每小时",
            "最低年度均值",
            "最差年度回撤",
            "连续最差回撤",
            "最差日",
            "最长连续亏损日",
            "最长未恢复小时",
            "部分",
            "未成交",
        ]
        limited.append(
            [
                item["名称"],
                name,
                10000,
                amount,
                float(old["按年重置每小时"]),
                *[float(heavy[k]) for k in fields],
                float(smaller["最差年度回撤"]),
                float(early["每小时"]) if early else None,
                int(early["缺少调仓数据"]) if early else None,
                bjt(funds["first"]),
                bjt(stop),
                int(item["小时"]),
                net,
                float(item["每小时"]),
                float(item["中间价损益"]) - net,
                best,
                plus,
                net - plus,
                worst,
                loss,
            ]
        )
    assert len(limited) == 6
    dest = DESK / "readiness" / str(stop)
    dest.mkdir(exist_ok=True, parents=True)
    files = dict(
        [
            write_table(dest, k, h, rows)
            for k, h, rows in [
                (
                    "models",
                    "模型 策略 复投 与同起点版本一致 四年常规每小时 四年压力每小时 压力盈利年数 压力盈利月份数 压力最低年均每小时 压力最差起点每小时 压力最差年度回撤百分比 压力最差日 扣各年首要贡献合约每小时 扣各年最佳三天每小时 监测开始北京 监测截止北京 经过小时 模拟净收益 模拟每小时 最近一小时 模拟成交数 模拟观测回撤百分比 最佳贡献合约 最佳贡献 其余合计 最差贡献合约 最差贡献",
                    table,
                ),
                (
                    "limits",
                    "名称 模型 本金 名义上限 常规每小时 压力每小时 压力最低年均 压力最差年度回撤百分比 压力连续最差回撤百分比 压力最差日 压力最长连续亏损日 压力最长未恢复小时 压力部分成交合计 压力未成交合计 本金降至名义上限时压力最差年度回撤百分比 早期压力年每小时 早期缺调仓数据累计 模拟起点北京 模拟截止北京 已过小时 模拟净收益 模拟每小时 成本及资金费 最佳贡献合约 最佳贡献 其余合计 最差贡献合约 最差贡献",
                    limited,
                ),
            ]
        ]
    )
    frozen(
        dest / "verified.json",
        dict(
            through=stop,
            code=digest(Path(__file__)),
            sources=paths,
            files=files,
            capital=10000,
            live=False,
            observations=review["hours"],
            recent=funds["period"],
            note="收益单位为USDT，回撤为百分比。四年回放为2023年至2026年12月24日，按年重置，汇总不同启动时点和延迟。早期压力年为2022年。仅对应相同配置的账户列出近期模拟数据。分币种扣除是贡献分解，没有重新分配资金。",
        ),
    )
    print([(row[0], round(row[5], 5), round(row[7], 4), round(row[20], 3)) for row in limited])
    print("全额", len(table), "同日起点", sum(q[3] for q in table), "风险对照", len(limited))


if __name__ == "__main__":
    analyze(int(sys.argv[1]))
