from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import sys
import time
import numpy as np
from sim.regime_observation import digest
from sim.group_ledger import read, frozen
from sim.rate_audit import write_csv
from sim.position_overlay import distribute
from pressure_recent_replay import collect, instructions, scheme, initial, execute, NAMES, DEST as SOURCE
from pressure_audit import HOME, tab

DEST = HOME / "recent-dependencies-97"
PLAN = DEST.with_suffix(".json")
KEY = "e279e4946a6fb20e48879b1cc109c368c91346520eb0433d5d90581c3da79521"
SPEC = read(PLAN)["design"]
SAVED = {}
TABLES = {}


def prepare(state):
    assert digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items())
    previous = read(SOURCE / "proof.json")
    assert all(digest(SOURCE / f) == v for f, v in previous["files"].items())
    assert digest(SOURCE / "replay.npz") == previous["observations"]
    observations = collect(state)
    frames = instructions(observations)
    with np.load(SOURCE / "replay.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["available"], observations[8])
        np.testing.assert_array_equal(z["prices"], observations[7])
        np.testing.assert_array_equal(z["frame"], np.stack([v[2] for v in frames]))
    positions = tab(SOURCE / "decisions.csv")
    hours = tab(SOURCE / "hours.csv")
    portfolios = tab(SOURCE / "profiles.csv")
    assets = tab(SOURCE / "coins.csv")
    for (offset, code), group in positions.groupby(["偏移", "策略"]):
        assert code in SPEC["筛选"]
        ordered = group.sort_values("时间")
        np.testing.assert_array_equal(ordered.时间, [r[0] for r in frames[offset:]])
        TABLES[offset, code] = ordered[list(NAMES)].to_numpy(dtype=float)
    for r in portfolios.itertuples():
        key = (r.偏移, r.策略, r.相位, r.上限, r.延迟)
        view = hours[
            (hours.偏移 == r.偏移)
            & (hours.策略 == r.策略)
            & (hours.相位 == r.相位)
            & (hours.上限 == r.上限)
            & (hours.延迟 == r.延迟)
        ].sort_values("时间")
        SAVED[key] = dict(
            nav=view.期末.to_numpy(),
            gain=r.净额,
            trades=r.换手,
            exposure=view.总名义.mean(),
            returns=np.empty(20),
            other=np.empty((int(r.小时), 20)),
        )
    keys = ["偏移", "策略", "相位", "上限", "延迟"]
    for key, group in assets.groupby(keys):
        revenue = group.groupby("合约").净额.sum()
        SAVED[key]["returns"][:] = revenue.loc[list(NAMES)].to_numpy()
        SAVED[key]["other"][:] = group.pivot(index="时间", columns="合约", values="期末数量")[
            list(NAMES)
        ].to_numpy()
    assert len(SAVED) == 96 and len(TABLES) == 18
    TABLES["frames"] = frames


def change(original, j, action):
    if not action:
        return original, 0.0
    revised = original.copy()
    revised[:, j] = 0.0
    if action == 1:
        return revised, float(abs(original[:, j]).sum())
    result = np.zeros_like(original)
    for side in (1.0, -1.0):
        current = np.maximum(0.0, side * revised)
        total = np.maximum(0.0, side * original).sum(1, keepdims=True)
        room = 0.25 * (current > 0.0).sum(1, keepdims=True)
        result += side * distribute(current, np.minimum(room, total), 0.25)
    assert (
        np.all(result[:, j] == 0.0)
        and np.min(result * original) > -1.0e-9
        and np.max(abs(result)) < 0.2500001
    )
    gap = np.abs(original).sum(1) - np.abs(result).sum(1)
    assert np.min(gap) > -1.0e-8
    return result, float(gap.sum())


def trial(key):
    offset, code, phase, amount, delay = key
    rows = []
    prior = SAVED[key]
    packets = TABLES["frames"][offset:]
    setting = scheme(code)
    clock = setting.interval
    original = TABLES[offset, code]
    eps = packets[0][1]["lot"][0] * 1.0e-7
    observations = {}
    specs = [(-1, 0), *[(j, mode) for j in range(20) for mode in (1, 2)]]
    for j, mode in specs:
        w, miss = change(original, j, mode)
        label = [*key, "全部" if j < 0 else NAMES[j], mode]
        if mode and not np.any(original[:, j]):
            assert abs(prior["returns"][j]) < 1.0e-8
            np.testing.assert_allclose(w, original, rtol=0.0, atol=1.0e-8)
            rows.append([*label, *observations[0]])
            continue
        wallet = initial()
        history = [wallet.cash]
        transactions = []
        for h, packet in enumerate(packets):
            plan = dict(
                code=code,
                due=h % clock == phase,
                lag=delay,
                weights=w[h],
                threshold=setting.entry.turnover_threshold,
                safety=8,
                reinvest=0,
            )
            wallet, report = execute(packet, wallet, amount, plan)
            transactions.append(report)
            history.append(wallet.cash)
        nav = np.array(history)
        logs = np.stack(transactions)
        if not mode:
            np.testing.assert_allclose(nav[1:], prior["nav"], atol=1.0e-6, rtol=0.0)
        if mode:
            assert (logs[:, j, 10] == 0.0).all()
        net = wallet.cash - 10000.0
        gap = net - prior["gain"]
        totals = logs[:, :, :7].sum((0, 1))
        assert abs(net - totals[-1]) < 1.0e-6
        influence = 0.0 if not mode else prior["returns"][j]
        biggest = logs[:, :, 6].sum(0).argmax()
        count = len(packets)
        changed = abs(logs[:, :, 10] - prior["other"]) > eps
        if mode:
            changed[:, j] = False
        path = 100.0 * np.max(1.0 - nav / np.maximum.accumulate(nav))
        result = [
            count,
            net,
            net / count,
            gap,
            influence,
            gap + influence,
            path,
            logs[:, :, 13].sum(),
            np.abs(logs[:, :, 14]).sum() / count,
            int(changed.sum()),
            int(logs[:, :, 15].sum()),
            miss / count,
            NAMES[biggest],
            logs[:, biggest, 6].sum(),
            *totals[:6],
        ]
        if mode == 0:
            observations[0] = result
        rows.append([*label, *result])
    return rows


def main(state, n):
    begin = time.time()
    assert 1 <= n <= 30
    prepare(state)
    keys = sorted(SAVED)
    values = {keys[0]: trial(keys[0])}
    print("屏蔽对照", len(keys), time.time() - begin, flush=True)
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        pending = {pool.submit(trial, k): k for k in keys[1:]}
        for f in as_completed(pending):
            values[pending[f]] = f.result()
            if len(values) % 12 == 0:
                print("完成", len(values), time.time() - begin, flush=True)
    rows = [v for k in keys for v in values[k]]
    assert len(rows) == 3936
    title = "偏移 策略 相位 上限 延迟 屏蔽 方式 小时 净收益 每小时 增量 原币贡献 其他差额 回撤 换手 平均持仓 其他仓位变化 未完成 平均保留现金权重 新最佳 最大贡献 行情 执行时点 滑点 手续费 资金费 退出估值".split()
    assert all(len(r) == len(title) for r in rows)
    DEST.mkdir(parents=True, exist_ok=True)
    output = DEST / "accounts.csv"
    write_csv(output, title, rows)
    frozen(
        DEST / "proof.json",
        dict(
            registered=KEY,
            program=digest(Path(__file__)),
            inputs=digest(SOURCE / "proof.json"),
            fees=digest(output),
            seconds=time.time() - begin,
        ),
    )
    print("逐币成交核对", len(rows), time.time() - begin)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
