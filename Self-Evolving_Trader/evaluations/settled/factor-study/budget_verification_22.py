from __future__ import annotations
from pathlib import Path
import math
import pandas as pd
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from audit_cash_2022 import RESULT, HOME, matches
from scale_verification import streak

DESIGN = "4eeca8bd522932eb0a759e0be03a09f6c5afdfb94539390ad56870a75c358788"
OUT = HOME / "sizing"


def verify():
    manifest = read(OUT / "registry.json")
    archive = read(RESULT / "manifest.json")
    assert manifest["plan"] == DESIGN == digest(HOME.parent / "sizing-early.json")
    assert manifest["registry"] == archive["inputs"] and manifest["code"] == digest(
        Path(__file__).with_name("budget_comparison_22.py")
    )
    assert all(digest(OUT / k) == v for k, v in manifest["files"].items())
    assert all(digest(RESULT / k) == v for k, v in archive["files"].items())
    s = pd.read_csv(OUT / "accounts.csv")
    reference = pd.read_csv(RESULT / "annual.csv")
    assert len(s) + manifest["failed"] == 300 and len(s) == manifest["paths"]
    assert not s.duplicated(["策略", "启动", "情景", "延迟", "资金上限"]).any() and (s.小时 == 8760).all()
    with np.load(OUT / "roll.npz", allow_pickle=False) as q:
        net = q["net"]
    with np.load(RESULT / "hourly.npz", allow_pickle=False) as q:
        original = q["net"]
    assert net.shape == (len(s), 8760) and np.isfinite(net).all()
    matches(net.sum(1), s.净收益)
    matches(net.mean(1), s.每小时)
    matches(net.min(1), s.最差小时)
    matches(net.reshape(len(s), 365, 24).sum(2).min(1), s.最差日)
    nav = np.c_[np.zeros(len(s)), net.cumsum(1)] + 10000.0
    high = np.maximum.accumulate(nav, axis=1)
    matches((100 * (1.0 - nav / high)).max(1), s.最大回撤)
    matches(nav.min(1), s.最低小时净值)
    s["最差三十日"] = (nav[:, 720:] - nav[:, :-720]).min(1)
    s["最长未恢复小时"] = [streak(v)[0] for v in (high[:, 1:] - nav[:, 1:] > 1.0e-7)]
    s["亏损连续天数"] = [streak(v)[0] for v in net.reshape(len(s), 365, 24).sum(2) < -1.0e-7]
    s["期末未恢复小时"] = [streak(v)[1] for v in (high[:, 1:] - nav[:, 1:] > 1.0e-7)]
    base = reference[(reference.启动 < 6) & reference.方案.isin(s.策略.unique())]
    seen = 0
    for i, entry in s[s.资金上限 == 10000].iterrows():
        target = base.index[
            (base.情景 == entry.情景)
            & (base.启动 == entry.启动)
            & (base.延迟 == entry.延迟)
            & (base.方案 == entry.策略)
        ]
        assert len(target) == 1
        j = target[0]
        matches(net[i], original[j])
        for name in (
            "成交数",
            "交易成本",
            "资金费净支出",
            "终止持仓量",
            "最高持仓权益比",
            "最低分钟压力权益",
        ):
            assert abs(entry[name] - base.loc[j, name]) < 1.0e-6
        seen += 1
    assert seen == len(base)
    return s, net, seen


def write_summary(key, header, rows):
    from sim.live_table import write

    cols = header.split()
    f = OUT / (key + ".csv")

    def normalize(x):
        if isinstance(x, (np.integer, int)):
            return int(x)
        if isinstance(x, (float, np.floating)):
            assert math.isfinite(x)
            return round(float(x), 8) or 0.0
        return x

    assert all(len(r) == len(cols) for r in rows)
    write(f, cols, [[normalize(v) for v in r] for r in rows])
    return f.name, digest(f)


def main():
    s, net, controls = verify()
    summary = []
    score = []
    pairs = []
    tests = read(HOME.parent / "sizing-early.json")["design"]
    first, second = tests["models"]
    for tier, number in (("regular", 18), ("pressure", 12)):
        part = s[s.情景 == tier]
        for uid in (first, second):
            for value in tests["amounts"]:
                a = part[(part.策略 == uid) & (part.资金上限 == value)]
                if len(a) != number:
                    continue
                summary.append(
                    [
                        tier,
                        uid,
                        value,
                        len(a),
                        a.每小时.mean(),
                        a.每小时.min(),
                        a.每小时.max(),
                        (a.每小时 > 1e-8).sum(),
                        a.最大回撤.mean(),
                        a.最大回撤.max(),
                        a.最低分钟压力权益.min(),
                        a.最差日.min(),
                        a.最差三十日.min(),
                        a.最长未恢复小时.max(),
                        a.期末未恢复小时.max(),
                        a.亏损连续天数.max(),
                        a.最高持仓权益比.max(),
                        a.平均持仓.mean(),
                        a.交易成本.mean() / 8760,
                        a.资金费净支出.mean() / 8760,
                        a.合约终止次数.sum(),
                        a.权益不利时点数.sum(),
                        a.缺少调仓数据.sum(),
                        a.未成交.sum(),
                        a.部分成交.sum(),
                    ]
                )
        x = part[(part.策略 == first) & (part.资金上限 == 2500)].sort_values(["启动", "延迟"])
        y = part[(part.策略 == second) & (part.资金上限 == 5000)].sort_values(["启动", "延迟"])
        if not len(x) == len(y) == number:
            continue
        assert np.array_equal(x[["启动", "延迟"]].values, y[["启动", "延迟"]].values)
        gap = x.每小时.to_numpy() - y.每小时.to_numpy()
        dd = x.最大回撤.max() - y.最大回撤.max()
        failure = int(x.权益不利时点数.sum() + y.权益不利时点数.sum())
        good = x.每小时.mean() > 0 and gap.mean() > 0 and dd <= 1.0 and not failure
        score.append(
            [
                tier,
                x.每小时.mean(),
                y.每小时.mean(),
                gap.mean(),
                gap.min(),
                gap.max(),
                int((gap > 0).sum()),
                number,
                x.最大回撤.max(),
                y.最大回撤.max(),
                dd,
                failure,
                int(good),
            ]
        )
        for i, j in zip(x.index, y.index, strict=True):
            delta = net[i] - net[j]
            assert abs(delta.mean() - s.每小时[i] + s.每小时[j]) < 1.0e-7
            pairs.append(
                [
                    tier,
                    s.启动[i],
                    s.延迟[i],
                    s.每小时[i],
                    s.每小时[j],
                    delta.mean(),
                    s.最大回撤[i],
                    s.最大回撤[j],
                    s.最差日[i],
                    s.最差日[j],
                    s.最差三十日[i],
                    s.最差三十日[j],
                ]
            )
    outputs = dict(
        [
            write_summary(
                "summary",
                "情景 策略 上限 路径 每小时 最差路径 最好路径 盈利路径 平均回撤 最差回撤 最低分钟权益 最差日 最差三十日 最长未恢复小时 期末未恢复小时 连续亏损日 最高持仓权益比 平均持仓 交易成本每小时 资金费支出每小时 终止次数 压力不足 缺少调仓数据 未成交 部分",
                summary,
            ),
            write_summary(
                "verdict",
                "情景 反弹减半 保留原仓 差值 最差差值 最好差值 优于对照数 路径 反弹减半最差回撤 保留原仓最差回撤 增加 压力不足 通过",
                score,
            ),
            write_summary(
                "paired",
                "情景 启动 延迟 反弹减半 保留原仓 差额 反弹回撤 保留回撤 反弹最差日 保留最差日 反弹最差三十日 保留最差三十日",
                pairs,
            ),
        ]
    )
    approved = bool(len(score) == 2 and all(v[-1] for v in score) and len(s) == 300)
    frozen(
        OUT / "assessment.json",
        dict(
            inputs=digest(OUT / "registry.json"),
            source=digest(Path(__file__)),
            reference=digest(RESULT / "manifest.json"),
            control=controls,
            tests=len(s),
            approved=approved,
            files=outputs,
        ),
    )
    print("核对", len(s), controls, len(pairs), approved)
    for r in score:
        print(r)


if __name__ == "__main__":
    main()
