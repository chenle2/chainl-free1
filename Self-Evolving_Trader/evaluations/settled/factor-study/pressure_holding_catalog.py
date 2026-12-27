from __future__ import annotations
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import sys
import numpy as np
from sim.group_ledger import frozen, read
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pressure_audit import HOME, tab
from pressure_close_ledger import COSTS

STORE = HOME / "causes-41"
LABELS = {"2": "持仓与成交过滤 · 对照", "4": "持仓冲突且增仓时退出", "5": "同侧等额分散减仓"}


def assess(path):
    name, h = path
    file = STORE / name
    assert digest(file) == h
    with np.load(file, allow_pickle=False) as z:
        pnl = z["exits"][:, 11]
        detail = z["attribution"]
        np.testing.assert_allclose(detail[:, :7].sum(1), pnl, rtol=0.0, atol=1.0e-6)
        return len(pnl), int((pnl < -1.0e-9).sum()), pnl.sum()


def events(rows):
    result = []
    for (t, symbol), x in rows.groupby(["整点", "合约"]):
        sample = x.iloc[0]
        assert set(x.评价).issubset({"1小时", "3小时", "6小时", "12小时", "24小时", "方向结束", "退出再调仓"})
        assert len(x.评价.unique()) == len(x)
        history = []
        for r in x.itertuples():
            np.testing.assert_allclose(
                [
                    r.退出净收益 - r.原净收益,
                    r.退出净收益 - r.分散净收益,
                    r.行情差 + r.执行差 + r.资金费差 + r.准备金差,
                ],
                [r.合约差, r.同额合约差, r.合约差],
                rtol=0.0,
                atol=1.0e-6,
            )
            history.append(
                dict(
                    horizon=r.评价,
                    hours=r.小时,
                    keep=r.原净收益,
                    reduce=r.退出净收益,
                    control=r.分散净收益,
                    delta=r.合约差,
                    equal=r.同额合约差,
                    exposure=r.期末剩余差额,
                    price=r.行情差,
                    execution=r.执行差,
                    funding=r.资金费差,
                    reserve=r.准备金差,
                )
            )
        result.append(
            dict(
                time=int(t),
                asset=symbol,
                side=int(sample.方向),
                score=float(sample.分数),
                growth=float(sample.一日未平仓量变化),
                before=float(sample.之前差额),
                after=float(sample.之后差额),
                priorQty=float(sample.先前持仓),
                remainingQty=float(sample.退出后),
                oldQty=float(sample.原计划成交后),
                controlQty=float(sample.平均收缩后),
                history=history,
            )
        )
    return result


def main(n):
    anchor = read(STORE / "proof.json")
    assert anchor["code"] == digest(Path(__file__).with_name("pressure_cause_check.py"))
    assert all(digest(STORE / name) == h for name, h in anchor["files"].items())
    frames = tab(STORE / "summary.csv")
    records = tab(STORE / "observations.csv")
    assert len(frames) == 720 and len(records) == 56088
    contents = []
    files = {}
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        work = pool.map(assess, zip(frames.文件, frames.摘要, strict=True), chunksize=6)
        for row, stat in zip(frames.itertuples(), work, strict=True):
            assert list(stat[:2]) == [row.平仓数, row.亏损数] and abs(stat[2] - row.净收益) < 1.0e-5
            contents.append(
                [5 + row.连续, row.年, row.递补, row.起点, row.延迟, row.复投, row.策略, row.文件, row.摘要]
            )
    index = STORE / "index.csv"
    write_csv(index, "类型 年 递补 起点 延迟 复投 方案 路径 摘要".split(), sorted(contents))
    files[index.name] = digest(index)
    groups = records.groupby(["年", "递补", "起点", "延迟", "复投", "连续"])
    assert len(groups) == 240
    export = STORE / "comparisons"
    export.mkdir(parents=True, exist_ok=True)
    total = 0
    for key, table in groups:
        prefix = "-".join(map(str, key))
        choices = events(table)
        total += len(choices)
        f = export / (prefix + ".json")
        frozen(f, dict(settings=list(map(int, key)), events=choices))
        files[str(f.relative_to(STORE))] = digest(f)
    frozen(
        STORE / "overview.json",
        dict(
            program=digest(Path(__file__)),
            context=digest(HOME / "attribution-03/summary.json"),
            proof=digest(STORE / "proof.json"),
            labels=COSTS,
            methods=LABELS,
            ledgers=len(contents),
            opportunities=total,
            files=files,
        ),
    )
    print(len(contents), total, len(files))


if __name__ == "__main__":
    main(int(sys.argv[1]))
