from pathlib import Path
import csv
import numpy as np
from sim.group_ledger import read
from sim.regime_observation import digest
from sim.rate_audit import write_csv

OUT = Path("evaluations/settled/factor-study/iteration/blended")
PLAN = read(OUT / "plan.json")


def summarize():
    hashes = read(OUT / "proof.json")
    assert all(digest(OUT / p) == s for p, s in hashes.items())
    with (OUT / "results.csv").open(encoding="utf-8-sig") as f:
        records = list(csv.reader(f))[1:]
    ref = {tuple(r[:7]): np.asarray([float(q) for q in r[7:16] + r[17:]], float) for r in records}
    phases = range(6)
    groups = tuple(PLAN["reference"])
    tests = PLAN["rules"]
    with np.load(OUT / "days.npz", allow_pickle=False) as file:
        curves = {name: file[name] for name in file.files}
    outcomes = []
    allpoints = []
    sample = np.random.default_rng(PLAN["seed"])
    rates = {}
    for period, years, omit in (("早期", range(2023, 2026), 0), ("2026", [2026], 0), ("排除LAB", [2026], 1)):
        duration = sum(curves[f"{yr}-{omit}-0"].shape[-1] for yr in years)
        options = (
            sample.integers(duration, size=(5000, (duration + 27) // 28, 1)) + np.arange(28)
        ) % duration
        matrices = np.stack(
            [np.bincount(x, minlength=duration) for x in options.reshape(5000, -1)[:, :duration]]
        )
        trials = []
        positions = []
        for i, group in enumerate(groups):
            daily = np.concatenate([curves[f"{yr}-{omit}-{i}"] for yr in years], axis=4)
            for k, kind in enumerate(("固定", "复投")):
                values = daily[:, :, k]
                calendar = values.mean(1)
                z = np.array(
                    [
                        [
                            [
                                ref[str(y), str(omit), group, str(n), str(start), kind, "常规"]
                                for start in phases
                            ]
                            for n in tests
                        ]
                        for y in years
                    ]
                )
                amount = z[:, :, :, 0]
                assert amount[:, 0, 0].sum() == duration * 24
                np.testing.assert_allclose(
                    (z[:, :, :, 1] * amount).sum(0), values[:, :, 0].sum(2), rtol=0, atol=1.0e-6
                )
                returns = calendar.mean(2) / 24
                base = returns[0, 0]
                for m, n in enumerate(tests):
                    delta = values[m, :, 0] - values[0, :, 0]
                    paired = delta.mean(0)
                    extra = returns[m] - returns[0]
                    lo, hi = np.quantile(matrices @ paired / (duration * 24), [0.025, 0.975])
                    risk = z[:, m, :, 2].max()
                    margin = risk - z[:, 0, :, 2].max()
                    improved = int((delta.sum(1) > 1.0e-6).sum())
                    sums = z[:, m] * amount[:, m, :, None]
                    means = sums.sum((0, 1)) / duration / 24 / 6
                    total = means[1]
                    charge = means[3]
                    gap = means[4]
                    factor = means[8]
                    notional = means[7]
                    observations = z[:, m, :, 11].min()
                    effective = returns[m, 0] * 10000 / notional
                    top3 = (np.sort(calendar[m, 0])[:-3]).sum() / duration / 24
                    allpoints.append(
                        [
                            period,
                            group,
                            kind,
                            n,
                            duration * 24,
                            total,
                            base,
                            *extra,
                            lo,
                            hi,
                            improved,
                            risk,
                            margin,
                            charge,
                            gap,
                            notional,
                            factor,
                            effective,
                            top3,
                            observations,
                        ]
                    )
                    rates[period, group, kind, n] = total
                    if m > 0:
                        trials.append(paired)
                        positions.append(len(allpoints) - 1)
                    else:
                        allpoints[-1].extend([None, None])
        gains = np.stack(trials)
        evidence = matrices @ gains.T / (duration * 24)
        mu = gains.mean(1) / 24.0
        sigma = np.maximum(evidence.std(0), 1.0e-10)
        centered = np.max((evidence - mu) / sigma, axis=1)
        for i, ptr in enumerate(positions):
            probability = (1 + int((centered >= mu[i] / sigma[i]).sum())) / 5001
            allpoints[ptr].extend([probability, np.sort(gains[i])[:-3].sum() / duration / 24])
    for name in groups:
        for kind in ("固定", "复投"):
            base = rates["2026", name, kind, tests[0]] - rates["排除LAB", name, kind, tests[0]]
            for n in tests[1:]:
                group = [r for r in allpoints if r[1:4] == [name, kind, n]]
                candidate = rates["2026", name, kind, n] - rates["排除LAB", name, kind, n]
                improvement = min(float(v) for r in group for v in r[7:10])
                starts = min(r[12] for r in group)
                risk = max(r[14] for r in group)
                passed = (
                    improvement > 0
                    and starts >= 4
                    and risk <= 0.02
                    and abs(candidate) < abs(base)
                    and max(r[22] for r in group) < 0.05
                )
                outcomes.append(
                    [
                        name,
                        kind,
                        n,
                        base,
                        candidate,
                        abs(base) - abs(candidate),
                        improvement,
                        starts,
                        risk,
                        int(passed),
                    ]
                )
    write_csv(
        OUT / "comparison.csv",
        [
            "期间",
            "模型",
            "资金",
            "多空处理",
            "小时",
            "每小时",
            "原每小时",
            "增量",
            "成本升高增量",
            "信息滞后增量",
            "28日下界",
            "28日上界",
            "改善起点",
            "最差回撤",
            "回撤变化",
            "每小时成本",
            "每小时资金费支出",
            "名义仓位",
            "权重平方和",
            "每万持仓收益",
            "最好三天归零后",
            "最差不利估计净值",
            "十二项联合校正",
            "最高三日增量归零后",
        ],
        allpoints,
    )
    write_csv(
        OUT / "candidates.csv",
        [
            "模型",
            "资金",
            "多空处理",
            "原LAB影响",
            "分散后LAB影响",
            "敏感度下降",
            "最差每小时增量",
            "至少改善起点",
            "最大回撤增加",
            "通过",
        ],
        outcomes,
    )
    print(len(allpoints), sum(r[-1] for r in outcomes))


if __name__ == "__main__":
    summarize()
