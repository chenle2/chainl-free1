from __future__ import annotations
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import time
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from pressure_audit import HOME, tab
from pressure_reset_wealth import prepare, EXPECTED, DEST as PREVIOUS, reset_span, MARK
from pressure_bounded_engine import simulate
from pressure_marks import reconstruct
from pressure_prepared import STORAGE, view_at, RULES
from pressure_net_orders import WEIGHTS, STUDY as METHODS

PLAN = HOME / "amount-time-68.json"
KEY = "218828fb391581b2fdea8f6c2b86326a2c0509bf0377fb2fa6733f8792274eed"
SPEC = read(PLAN)["design"]
DEST = HOME / "amount-time-68"
TRUTH = {}


def load():
    assert digest(PLAN) == KEY and all(digest(Path(k)) == v for k, v in read(PLAN)["inputs"].items())
    prepare()
    assert digest(PREVIOUS / "periods.csv") == read(PREVIOUS / "proof.json")["files"]["periods.csv"]
    baseline = tab(PREVIOUS / "periods.csv")
    subset = baseline[(baseline.资金处理 == "月度") & (baseline.复投 == 1)]
    for r in subset.itertuples():
        k = r.模型, r.措施, r.相位, r.延迟, r.复投, r.年, r.递补, r.区段
        TRUTH[k] = r.期末, r.成交笔数, r.执行费用, r.资金费, r.分钟回撤, r.最差小时
    assert len(TRUTH) == 1152


def month(job):
    *prefix, m = job
    strategy, index, offset, lag, reinvest, year, other = prefix
    key = year, other
    full = view_at(key, EXPECTED[tuple(prefix)][-1])
    src, a, b = reset_span(full, m)
    _, step, limit, _, _ = METHODS["选项"][index]
    hold = WEIGHTS[year, other, strategy][index][a:b]
    alerts = STORAGE[key][4][METHODS["预防"]][a:b]
    _, mode, _, _, maximum = RULES["规则"][METHODS["预防"]]
    decided = np.arange(a, b) % step == offset
    moves = []
    errors = []
    confirmation = []
    for part in SPEC["参与率"]:
        capacity = STORAGE[key][3][lag, part][a:b]
        for level, (fee, slip) in enumerate(SPEC["费用"]):
            for cash in SPEC["资金"]:
                ident = [strategy, index, offset, lag, year, other, m + 1, part, level, cash]
                baseline = part == 0.01 and level == 0
                args = np.array([cash, cash, 1, fee, slip, 4.0, part, limit], dtype=np.float64)
                data = simulate(
                    src.hour,
                    src.minute,
                    src.exit,
                    src.lot,
                    src.spans,
                    hold,
                    decided,
                    lag // 60,
                    args,
                    baseline,
                    1,
                    2,
                    capacity,
                    alerts,
                    mode,
                    maximum,
                    np.zeros(3),
                )
                status, t, j, net, exposure, coins, statistics, details = data
                if status:
                    errors.append(
                        [*ident, status, int(src.clock[t]), src.symbols[t, j] if j >= 0 else "总权益"]
                    )
                    continue
                assert np.isfinite(net).all() and abs(coins.sum() - net.sum()) < 1.0e-5
                nav = cash + np.r_[0.0, net.cumsum()]
                size = statistics[0]
                debit = statistics[1]
                carry = statistics[2]
                metric = net.mean() / cash * 10000.0
                gain = net.sum() + debit + carry
                assert nav.min() > 0.0 and abs(nav[-1] - (cash + net.sum())) < 1.0e-5
                risk = None
                adverse = None
                discrepancy = None
                if baseline:
                    trace, _, _, proof = reconstruct(
                        src.hour,
                        src.minute,
                        src.exit,
                        src.lot,
                        src.spans,
                        net,
                        details,
                        MARK[key][a:b],
                        lag // 60,
                        part,
                        1,
                        cash,
                        cash,
                    )
                    path = np.r_[cash, trace]
                    risk = 100.0 * np.max(1.0 - path / np.maximum.accumulate(path))
                    adverse = 100.0 * np.min(path[60:] / path[:-60] - 1.0)
                    discrepancy = max(proof[2:])
                    assert discrepancy < 1.0e-5
                    if np.min(path) <= 0:
                        errors.append([*ident, 3, int(src.clock[0] + np.argmin(path) * 60), "分钟权益"])
                        continue
                    if cash == 10000:
                        reference = TRUTH[(*prefix, m + 1)]
                        diff = abs(
                            np.subtract([nav[-1], statistics[3], debit, carry, risk, adverse], reference)
                        )
                        assert diff.max() < 1.0e-5
                        confirmation.append([*ident, *diff])
                hourly = np.min(np.diff(nav) / nav[:-1]) * 100.0
                drawdown = 100.0 * np.max(1.0 - nav / np.maximum.accumulate(nav))
                moves.append(
                    [
                        *ident,
                        len(net),
                        net.sum(),
                        net.mean(),
                        metric,
                        gain,
                        debit,
                        carry,
                        size,
                        exposure.mean(),
                        int(statistics[3]),
                        int(statistics[4]),
                        int(statistics[5]),
                        statistics[6],
                        drawdown,
                        hourly,
                        risk,
                        adverse,
                        discrepancy,
                    ]
                )
    return moves, errors, confirmation


def main(n):
    begin = time.time()
    load()
    jobs = sorted([(*job, m) for job in EXPECTED if job[4] == 1 for m in range(12)])
    result = {jobs[0]: month(jobs[0])}
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        active = {pool.submit(month, k): k for k in jobs[1:]}
        for f in as_completed(active):
            result[active[f]] = f.result()
            if len(result) % 96 == 0:
                print(len(result), time.time() - begin, flush=True)
    periods, failures, controls = ([row for k in jobs for row in result[k][i]] for i in range(3))
    assert len(controls) == len(TRUTH) and len(periods) + len(failures) == len(jobs) * 48
    start = "模型 规则 起点 延迟 年 递补 月 参与率 高成本 本金 "
    hashes = {}
    DEST.mkdir(exist_ok=True, parents=True)
    for stem, head, rows in [
        (
            "months",
            "小时 净额 每小时 每万每小时 毛利 执行支出 资金费 成交额 平均持仓 笔数 未完全成交 未成交 未成交额 小时回撤 最差小时 分钟回撤 滚动小时 最大误差",
            periods,
        ),
        ("invalid", "错误 时间 合约", failures),
        ("control", "期末差 成交差 执行差 资金费差 分钟回撤差 滚动小时差", controls),
    ]:
        names = (start + head).split()
        assert all(len(k) == len(names) for k in rows)
        file = DEST / (stem + ".csv")
        write_csv(file, names, rows)
        hashes[file.name] = digest(file)
    frozen(
        DEST / "proof.json",
        dict(
            script=digest(Path(__file__)),
            plan=KEY,
            count=len(periods),
            errors=len(failures),
            controls=len(controls),
            tables=hashes,
            seconds=time.time() - begin,
        ),
    )
    print(len(periods), len(failures), len(controls), time.time() - begin)


if __name__ == "__main__":
    main(int(sys.argv[1]))
