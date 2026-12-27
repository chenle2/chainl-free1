from __future__ import annotations
import pandas as pd, numpy as np
import json, math
from pathlib import Path
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv

ROOT = Path("evaluations/settled/factor-study/iteration/minute-fills")
HOME = ROOT / "dominant-asset"


def verified(folder):
    proof = read(folder / "proof.json")
    assert all(digest(folder / f) == value for f, value in proof["files"].items())
    assert proof["failures"] == 0
    frames, coins = [pd.read_csv(folder / file) for file in ("annual.csv", "coins.csv")]
    key = list(frames.columns[:4])
    assert (
        len(frames) == proof["size"]
        and not frames.duplicated(key).any()
        and not coins.duplicated(key + ["合约"]).any()
    )
    pnl = np.load(folder / "pnl.npz", allow_pickle=False)["values"]
    np.testing.assert_allclose(frames.净收益, pnl.sum(1), atol=1.0e-6, rtol=0)
    np.testing.assert_allclose(
        frames.净收益,
        coins.groupby(key).净收益.sum().reindex(frames.set_index(key).index),
        atol=1.0e-6,
        rtol=0,
    )
    np.testing.assert_allclose(frames.每小时净收益 * frames.小时, frames.净收益, atol=1.0e-6, rtol=0)
    np.testing.assert_allclose(frames.最差日, pnl.min(1), atol=1.0e-6, rtol=0)
    return frames, coins, pnl


def compare(y):
    symbol = read(ROOT / "dominant-asset.json")["cohorts"][str(y)]
    direct = ROOT / "ranking-pace" / str(y)
    check = HOME / str(y)
    assert read(check / "proof.json")["rule"] == digest(ROOT / "dominant-asset.json")
    expected, contract, total = verified(direct)
    adjusted, coins, earn = verified(check)
    assert len(adjusted) == 54
    reference = expected[expected.模型 == "relative-ratio-buffer"].sort_values(["起点", "延迟"])
    fees = contract[contract.模型 == "relative-ratio-buffer"]
    marginal = fees.groupby("合约").净收益.sum() / 18
    assert marginal.idxmax() == symbol
    count = len(reference)
    assert count == 18
    base = total[reference.index]
    hours = base.shape[1] * 24
    rows = []
    effect = []
    for case in ["原有", "留现金", "重新选币"]:
        arm = adjusted[adjusted.对照 == case].sort_values(["起点", "延迟"])
        assert np.array_equal(
            reference[["起点", "延迟", "因数据不全暂停"]].values,
            arm[["起点", "延迟", "因数据不全暂停"]].values,
        )
        pnl = earn[arm.index]
        if case == "原有":
            np.testing.assert_allclose(base, pnl, rtol=0, atol=1.0e-6)
            np.testing.assert_allclose(reference.最大回撤, arm.最大回撤, atol=1.0e-6, rtol=0)
        data = coins[coins.对照 == case].groupby("合约").净收益.sum() / 18.0
        path = (arm.净收益.to_numpy() - reference.净收益.to_numpy()) / hours
        if case != "原有":
            assert abs(data[symbol]) < 1.0e-6
        nominal = reference.每小时净收益.mean() - marginal[symbol] / hours
        adjust = arm.每小时净收益.mean() - nominal
        assert (
            abs(adjust - math.fsum((data - marginal).drop(symbol)) / hours) < 1.0e-8
            if case != "原有"
            else True
        )
        for code in data.index:
            if code != symbol:
                effect.append([y, case, symbol, code, data[code] - marginal[code]])
        monthly = pd.date_range(f"{y}-01-01", periods=base.shape[1]).month
        days = pnl.mean(0)
        rows.append(
            [
                y,
                symbol,
                case,
                reference.每小时净收益.mean(),
                marginal[symbol] / hours,
                nominal,
                arm.每小时净收益.mean(),
                adjust,
                path.mean(),
                arm.每小时净收益.min(),
                arm.每小时净收益.max(),
                int((arm.净收益 > 0).sum()),
                sum(days[monthly == m].sum() > 0 for m in range(1, 13)),
                arm.最大回撤.mean(),
                arm.最差日.min(),
                arm.交易成本.mean() / hours,
                arm.资金费净支出.mean() / hours,
                arm.平均持仓.mean(),
                data.idxmax(),
                data.max() / hours,
            ]
        )
    return rows, effect


def main():
    blocks = [compare(y) for y in range(2023, 2027)]
    summary = sum([r[0] for r in blocks], [])
    changes = sum([r[1] for r in blocks], [])
    a = HOME / "comparison.csv"
    b = HOME / "exposure.csv"
    write_csv(
        a,
        "年 排除合约 对照 原每小时 原合约每小时 直接扣除每小时 复算每小时 相对直接扣除 相对原版 最小 最大 盈利组合 盈利月 平均回撤 最差日 每小时交易成本 每小时资金费 名义持仓 首位合约 首位每小时".split(),
        summary,
    )
    write_csv(b, ["年", "方案", "排除合约", "合约", "净收益变化"], changes)
    frozen(
        HOME / "audit.json",
        dict(
            summary=digest(a),
            exposure=digest(b),
            source=digest(ROOT / "dominant-asset.json"),
            evidence={str(y): digest(HOME / str(y) / "proof.json") for y in range(2023, 2027)},
        ),
    )
    for r in summary:
        print(r[:3], [round(x, 4) for x in r[5:9]])


if __name__ == "__main__":
    main()
