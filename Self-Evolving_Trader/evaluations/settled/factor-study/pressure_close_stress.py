from __future__ import annotations
from pathlib import Path
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor, as_completed
import sys
import time
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from pressure_deadline_select import setup, playback, SIZED
from pressure_audit import HOME, tab

KEY = "e5c0f66ceb6087978d9021dd236b0af52009ac95c2f12459f52834ca1c560f3c"
PLAN = HOME / "exit-grid-71.json"
SPEC = read(PLAN)["design"]
OUT = HOME / "exit-grid-71"
REFERENCE = {}
BASE = {}
RULES = SPEC["方法编号"]


def source():
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    setup()
    rows = tab(SIZED / "months.csv")
    for r in rows.itertuples():
        k = r.模型, r.规则, r.起点, r.延迟, r.年, r.递补, r.月, r.参与率, r.高成本, r.本金
        REFERENCE[k] = r.净额, r.执行支出, r.资金费, r.笔数
    for r in tab(SIZED / "invalid.csv").itertuples():
        k = r.模型, r.规则, r.起点, r.延迟, r.年, r.递补, r.月, r.参与率, r.高成本, r.本金
        BASE[k] = r.错误, r.时间, r.合约
    assert len(REFERENCE) + len(BASE) == 55296 and not set(REFERENCE).intersection(BASE)


def block(keys):
    results = np.full((len(keys), len(RULES), 12), np.nan)
    missed = []
    for i, k in enumerate(keys):
        model, method, p, delay, y, o, m, share, expensive, cash = k
        job = model, method, p, delay, 1, y, o
        for col, variant in enumerate(RULES):
            view, current = playback(job, m - 1, cash, share, expensive, variant, False)
            status, t, j, net, gross, _, stats, _ = current
            results[i, col, 0] = status
            if status:
                token = view.symbols[t, j] if j >= 0 else "总权益"
                stamp = int(view.clock[t])
                if not variant:
                    assert (status, stamp, token) == BASE[k]
                missed.append([*k, variant, status, stamp, token, int(k not in BASE)])
                continue
            if not variant:
                expected = REFERENCE[k]
                check = np.abs(np.subtract([net.sum(), stats[1], stats[2], stats[3]], expected))
                assert check.max() < 1.0e-5
            else:
                check = np.zeros(4)
            nav = cash + np.r_[0.0, net.cumsum()]
            dd = 100.0 * max(1.0 - nav / np.maximum.accumulate(nav))
            risk = 100.0 * np.min(np.diff(nav) / nav[:-1])
            results[i, col, 1:] = (
                len(net),
                net.sum(),
                stats[1],
                stats[2],
                stats[3],
                dd,
                risk,
                gross.mean(),
                stats[4] + stats[5],
                stats[6],
                check.max(),
            )
    return results, missed


def main(n):
    start = time.time()
    source()
    cases = sorted(list(REFERENCE) + list(BASE))
    assert len(cases) == 55296
    tasks = [cases[a : a + 96] for a in range(0, len(cases), 96)]
    results = {0: block(tasks[0])}
    print("复核", len(cases), time.time() - start, flush=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        active = {pool.submit(block, task): j for j, task in enumerate(tasks) if j > 0}
        for future in as_completed(active):
            results[active[future]] = future.result()
            if len(results) % 48 == 0:
                print(len(results), time.time() - start, flush=True)
    signatures = np.vstack([results[j][0] for j in sorted(results)])
    missed = [row for j in sorted(results) for row in results[j][1]]
    assert np.sum(signatures[:, :, 0] != 0.0) == len(missed)
    assert np.isnan(signatures[:, :, 1]).sum() == len(missed)
    OUT.mkdir(exist_ok=True, parents=True)
    table = OUT / "observations.npz"
    np.savez_compressed(table, keys=np.array(cases), metrics=signatures)
    file = OUT / "errors.csv"
    headings = "模型 规则 起点 延迟 年 递补 月 参与率 高成本 本金 方法 错误 时间 合约 此前成功".split()
    write_csv(file, headings, missed)
    rows = []
    masks = signatures[:, :, 0] != 0.0
    for i, num in enumerate(RULES):
        rows.append(
            [
                num,
                len(cases),
                int(masks[:, i].sum()),
                int((~masks[:, i] & masks[:, 0]).sum()),
                int((masks[:, i] & ~masks[:, 0]).sum()),
            ]
        )
    output = OUT / "control.csv"
    write_csv(output, "方法 组数 未完成 修复 退化".split(), rows)
    print(rows, flush=True)
    frozen(
        OUT / "proof.json",
        dict(
            program=digest(Path(__file__)),
            config=KEY,
            files={k.name: digest(k) for k in [file, output, table]},
            columns=headings[:10],
            metrics="状态 小时 净收益 成交支出 资金费 成交数 回撤 最差小时 平均持仓 未完成量次 未成交额 控制误差".split(),
            methods=RULES,
            seconds=time.time() - start,
        ),
    )
    print("情况汇总", len(cases), len(missed), time.time() - start)


if __name__ == "__main__":
    main(int(sys.argv[1]))
