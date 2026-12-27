from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pressure_audit import HOME, CASES, LENGTH, tab
from pressure_transfer import KEY, DIR, DEST, LABELS

OUT = HOME / "transfer-16/evaluation"
EVAL = Path("evaluations/live/forward-desk/readiness/1798380000/models.csv")


def inputs():
    truth = read(DEST / "verified.json")
    assert truth["design"] == KEY and truth["source"] == digest(
        Path(__file__).with_name("pressure_transfer.py")
    )
    assert truth["input"] == digest(DIR / "proof.json")
    original = tab(DIR / "index.csv")

    def bundle(folder, hashcode):
        f = folder / "proof.json"
        assert digest(f) == hashcode and read(f)["design"] == KEY
        assert all(digest(folder / n) == h for n, h in read(f)["files"].items())
        scores = tab(folder / "scores.csv")
        with np.load(folder / "daily.npz") as z:
            days = z["gain"]
        np.testing.assert_allclose(np.nansum(days, 1), scores.净收益, rtol=0.0, atol=1.0e-6)
        assert np.isfinite(days).sum() == int(scores.总小时.sum() // 24)
        return scores, days, tab(folder / "missing.csv")

    sets = [bundle(DEST / k, h) for k, h in truth["receipts"].items()]
    all_scores = pd.concat([q[0] for q in sets], ignore_index=True)
    daily = np.vstack([q[1] for q in sets])
    miss = pd.concat([q[2] for q in sets], ignore_index=True)
    assert len(all_scores) == truth["valid"] and len(miss) == truth["failed"]
    keys = ["年", "递补", "策略", "复投", "启动", "延迟", "版本"]
    assert not pd.concat([all_scores[keys], miss[keys]], ignore_index=True).duplicated().any()
    assert len(all_scores) + len(miss) == 25200
    return all_scores, daily, miss, original


def summarize():
    all_scores, days, missing, reference = inputs()
    OUT.mkdir(parents=True, exist_ok=True)
    tables = {}

    def write(label, cols, rows):
        file = OUT / (label + ".csv")
        fmt = cols.split()
        assert all(len(q) == len(fmt) for q in rows)
        write_csv(
            file,
            fmt,
            [[round(float(v), 9) if isinstance(v, (float, np.floating)) else v for v in row] for row in rows],
        )
        tables[file.name] = digest(file)

    aggregate = []
    details = []
    selected = []
    contributions = []
    old = tab(EVAL).set_index(["模型", "复投"])
    for (name, flag), models in all_scores.groupby(["策略", "复投"]):
        time = int(models.周期.iloc[0])
        assert (time == models.周期).all() and time in (6, 12, 24, 48)
        initial = models[models.版本 == 0]
        assert len(initial) == len(CASES) * time * 2
        assert len(reference[(reference.策略 == name) & (reference.复投 == flag)]) * 2 == len(initial)
        base_scope = initial[initial.递补 == 0]
        baseline = base_scope.净收益.sum() / base_scope.总小时.sum()
        origin = old.loc[name, flag]
        assert abs(baseline - origin.四年压力每小时) < 1.0e-7
        candidates = []
        for idx, variant in models.groupby("版本"):
            if len(variant) != 10 * time:
                continue
            main = variant[variant.递补 == 0]
            output = []
            ladders = []
            fixed = []
            yearly = []
            months = []
            for y, o in CASES:
                cur = variant[(variant.年 == y) & (variant.递补 == o)].sort_values(["启动", "延迟"])
                prior = initial[(initial.年 == y) & (initial.递补 == o)].sort_values(["启动", "延迟"])
                assert len(cur) == len(prior) == 2 * time
                width = LENGTH[y] // 24
                gain = days[cur.index, :width]
                before = days[prior.index, :width]
                difference = gain - before
                np.testing.assert_allclose(difference.mean(1) / 24.0, cur.每小时增量, rtol=0.0, atol=1.0e-8)
                avg = gain.mean(0)
                rise = difference.mean(0)
                details.append(
                    [
                        name,
                        flag,
                        time,
                        idx,
                        LABELS[idx],
                        y,
                        o,
                        avg.mean() / 24.0,
                        rise.mean() / 24.0,
                        cur.最大回撤.max(),
                        cur.最差日.min(),
                        int((difference.sum(1) > 1.0e-7).sum()),
                        cur.成交数.sum(),
                        cur.改变计划.sum() // 2,
                    ]
                )
                if o == 1:
                    alt = rise
                    continue
                date = pd.date_range(f"{y}-01-01", periods=width)
                spreads = pd.DataFrame({"收益": avg, "增量": rise}, index=date).resample("MS").sum()
                months.extend(spreads.values.tolist())
                yearly.append(rise.mean() / 24.0)
                output.append(avg)
                ladders.append(rise)
                fixed.append(difference)
            daily = np.concatenate(output)
            change = np.concatenate(ladders)
            paired = np.concatenate(fixed, axis=1)
            risk = main.最大回撤.max()
            day = main.最差日.min()
            hour = main.最差小时.min()
            full = daily.mean() / 24.0
            boost = change.mean() / 24.0
            assert abs(full - boost - baseline) < 1.0e-7
            after = np.concatenate(ladders[2:]).mean() / 24.0
            variant_net = np.concatenate([*ladders[:3], alt]).mean() / 24.0
            shocks = (change.sum() - np.sort(change)[-10:].sum()) / 34896.0
            lags = paired.reshape(time, 2, -1).mean((0, 2)) / 24.0
            improvement = int(sum(q > 1.0e-9 for q in yearly))
            strong = int(
                boost > 1.0e-8
                and after > 0.0
                and variant_net > 0.0
                and min(lags) > 0.0
                and risk <= base_scope.最大回撤.max() + 1e-8
                and day >= base_scope.最差日.min() - 1e-8
            )
            saved = (base_scope.成交支出.sum() - main.成交支出.sum()) / main.总小时.sum()
            fee = (base_scope.资金费.sum() - main.资金费.sum()) / main.总小时.sum()
            decision = [
                name,
                flag,
                time,
                idx,
                LABELS[idx],
                baseline,
                full,
                boost,
                after,
                variant_net,
                shocks,
                risk,
                day,
                hour,
                improvement,
                int((paired.sum(1) > 1.0e-6).sum()),
                *lags,
                saved,
                fee,
                boost - saved - fee,
                int((np.asarray(months)[:, 0] > 1.0e-7).sum()),
                int((np.asarray(months)[:, 1] > 1.0e-7).sum()),
                int(main.改变计划.sum() // 2),
                int(main.损益改变小时.sum()),
                int(main.部分.sum()),
                int(main.未成交.sum()),
                strong,
            ]
            candidates.append(decision)
            aggregate.append(decision)
            if boost > 1.0e-7 and strong:
                contributions.append([name, flag, idx, LABELS[idx], boost, saved, fee, boost - saved - fee])
        valid = [x for x in candidates if x[-1] == 1 and x[10] > 0.0 and x[14] >= 3]
        chosen = max(valid, key=lambda x: x[6]) if valid else next(x for x in candidates if x[3] == 0)
        selected.append(chosen)
    assert len(selected) == 24
    heading = "策略 复投 调仓间隔 版本 做法 对照每小时 每小时 增量 后两年增量 递补后四年增量 去最好十天增量 最大回撤 最差日 最差小时 改善年 改善路径 延迟180增量 延迟600增量 执行节约 资金费节约 价格改进 盈利月 改善月 改变计划次 损益改变小时 部分 未成交 初筛通过"
    write("candidates", heading, aggregate)
    write("chosen", heading, sorted(selected, key=lambda x: -x[6]))
    write(
        "annual",
        "策略 复投 调仓间隔 版本 做法 年 递补 每小时 增量 最大回撤 最差日 改善路径 成交数 改变计划次",
        details,
    )
    write("contribution", "策略 复投 版本 做法 增量 执行节约 资金费节约 价格改进", contributions)
    write("failed", " ".join(missing.columns), missing.values.tolist())
    frozen(
        OUT / "proof.json",
        dict(
            input=digest(DEST / "verified.json"),
            script=digest(Path(__file__)),
            original=digest(EVAL),
            files=tables,
            variants=len(aggregate),
            changed=sum(r[3] != 0 for r in selected),
            live=False,
        ),
    )
    print(
        "全部",
        len(selected),
        "完整",
        len(aggregate),
        "不完整",
        len(missing),
        "改进",
        sum(r[3] != 0 for r in selected),
    )
    print(
        [
            (r[0], r[1], r[3], round(r[6], 5), round(r[7], 5))
            for r in sorted(selected, key=lambda x: -x[6])[:8]
        ]
    )


if __name__ == "__main__":
    summarize()
