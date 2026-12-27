from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import sys
import time
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from sim.volume_allocation import match_volume
from pressure_audit import HOME, tab
from pressure_engine import charge, allowance
from pressure_mark_validation import PRICES, load
from pressure_deadline_select import playback
from pressure_start_risk import DEST as PRIOR

DEST = HOME / "window-assets-90"
PLAN = DEST.with_suffix(".json")
KEY = "27679be41cf77b6a249441128bb29edae79202fc3f6309bc065161f7442500e1"
SPEC = read(PLAN)["design"]
MONTHTABLE = {}


def motion(q, delta):
    return np.maximum(q, 0.0) * delta, np.minimum(q, 0.0) * delta


def whole(src, detail):
    frame = src.hour
    pre, post = detail[:, :, 9], detail[:, :, 1]
    prev = np.vstack([np.zeros(20), detail[:-1, :, 4]])
    first = motion(pre, frame[:, :, 0] - frame[:, :, 6])
    second = motion(post, frame[:, :, 1] - frame[:, :, 0])
    terms = np.stack(
        (
            detail[:, :, 5],
            first[0] + second[0],
            first[1] + second[1],
            -detail[:, :, 2],
            -detail[:, :, 3],
            prev - detail[:, :, 4],
        ),
        axis=2,
    )
    np.testing.assert_allclose(terms[:, :, 0], terms[:, :, 1:].sum(2), atol=1.0e-6, rtol=0.0)
    return np.concatenate([np.zeros((1, 20, 6)), np.cumsum(terms, axis=0)])


def mark_at(src, i, t, delay, detail, marks):
    h = (t - 1) // 60
    until = t - 60 * h
    frame = src.hour[h]
    anchor = frame[:, 0]
    previous = detail[h, :, 9]
    old = previous.copy()
    old[frame[:, 5] == 0.0] = 0.0
    quantity = detail[h, :, 1]
    goal = detail[h, :, 0]
    pool = 0.98 * min(10000.0, detail[h, 0, 11])
    stage = delay // 60
    length = min(15, (len(src.clock) - h) * 60 - 42 - stage)
    step, minimum, notional = src.lot[i]
    tape = src.minute[h, :, stage : stage + length]
    filled, _, _, grid, _ = match_volume(
        old, goal, step, minimum, notional, pool, 0.25, 0.01, tape[:, :, 0], tape[:, :, 1:3], tape[:, :, 3:5]
    )
    np.testing.assert_allclose(filled, quantity, atol=1.0e-6, rtol=1.0e-10)
    active = min(length, max(0, until - stage))
    amount = old + step * grid[:, :active].sum(1)
    slip = np.zeros(20)
    dates = np.zeros(20)
    fees = np.zeros(20)
    due = detail[h - 1, :, 4] if h else np.zeros(20)
    estimate = np.zeros(20)
    for j, k in zip(*np.nonzero(grid[:, :active]), strict=True):
        q = grid[j, k] * step[j]
        side = int(q > 0.0)
        price = tape[j, k, 3 + side] / tape[j, k, 1 + side]
        op = frame[j, 0]
        impact = 0.0002 * (1.0 + np.sqrt(abs(quantity[j] - old[j]) * op / max(1.0, frame[j, 3] * 0.001)))
        penalty = abs(q) * price * impact
        dates[j] += q * (price - op)
        slip[j] += penalty
        fees[j] += abs(q * price + penalty) * 0.00075
    exit_fee = np.zeros(20)
    inactive = frame[:, 5] == 0.0
    estimate[inactive] = detail[h, inactive, 2]
    if h == len(src.clock) - 1 and until > 18:
        for j in np.flatnonzero(abs(quantity) > step * 1.0e-7):
            balance = round(abs(quantity[j]) / step[j])
            side = int(quantity[j] < 0.0)
            for k in range(18, until):
                volume, value = src.exit[i, j, k - 18, side]
                lots = min(balance, int(np.floor(volume * 0.01 / step[j] + 1.0e-9)))
                if not lots:
                    continue
                change = np.copysign(lots * step[j], -quantity[j])
                balance -= lots
                amount[j] += change
                extra = charge(-quantity[j], frame[j, 1], value / volume, frame[j, 3], 2.0, 7.5) * abs(
                    change / quantity[j]
                )
                exit_fee[j] += extra + change * (frame[j, 1] - anchor[j])
    amount[abs(amount) < step * 1.0e-7] = 0.0
    price = marks[h, until - 1, :, 3]
    px = np.where(amount != 0.0, price, anchor)
    assert np.all((amount == 0.0) | ((px > 0.0) & np.isfinite(px)))
    for j in np.flatnonzero(amount):
        estimate[j] = allowance(abs(amount[j]) * px[j], px[j], frame[j, 3], frame[j, 4], 2.0, 7.5, 4.0)
    first = motion(previous, anchor - frame[:, 6])
    second = motion(amount, px - anchor)
    terms = np.column_stack(
        (
            first[0] + second[0],
            first[1] + second[1],
            -dates - slip - fees - exit_fee,
            -detail[h, :, 3],
            due - estimate,
        )
    )
    return h, np.column_stack((terms.sum(1), terms)), amount * px


def periods(profile):
    cases = [
        ("最大回撤", profile.最高时点, profile.低点, -profile.回撤),
        ("最差小时", profile.窗口小时, profile.窗口小时 + 3600, profile.最差小时),
        ("最差日", profile.窗口日, profile.窗口日 + 86400, profile.最差日),
    ]
    event = int(datetime.fromisoformat(SPEC["补充事件"]).timestamp())
    if profile.起始 <= event and profile.截止 >= event + 3600:
        cases.append(("补充小时", event, event + 3600, None))
    assert all(profile.起始 <= start < end <= profile.截止 for _, start, end, _ in cases)
    return cases


def evaluate(name):
    profile, months = MONTHTABLE[name]
    delay = profile.延迟
    cases = periods(profile)
    timestamps = sorted({t for _, a, b, _ in cases for t in (a, b)})

    def empty():
        return np.zeros(6)

    ledger = defaultdict(empty)
    snaps = {profile.起始: (10000.0, {}, {})}
    checks = []
    for row in months:
        key = (row.年, row.递补)
        month = row.月 - 1
        src, results = playback((56, 52, 0, delay, 0, *key), month, row.期初, 0.01, 0, 23, True)
        code, _, _, pnl, _, _, stats, trace = results
        assert not code
        np.testing.assert_allclose(
            [row.期初 + pnl.sum(), stats[1], stats[2]],
            [row.期末, row.执行支出, row.资金费],
            atol=1.0e-6,
            rtol=0.0,
        )
        offset = int((row.起始 - datetime(key[0], 1, 1, tzinfo=timezone.utc).timestamp()) / 3600)
        marks = PRICES[key][offset : offset + len(pnl)]
        assert int(src.clock[0]) == row.起始 and int(src.clock[-1]) + 3600 == row.截止
        symbols = list(src.symbols[0])
        prefix = whole(src, trace)
        same = abs(row.期初 - 10000.0 - sum(r[0] for r in ledger.values()))
        assert same < 1.0e-5
        for stamp in timestamps:
            if not row.起始 < stamp <= row.截止:
                continue
            minutes = (stamp - row.起始) // 60
            assert stamp == row.起始 + 60 * minutes
            if stamp == row.截止:
                actual = prefix[-1]
                held = np.zeros(20)
            else:
                hour, part, held = mark_at(src, month, minutes, delay, trace, marks)
                actual = prefix[hour] + part
            stake = defaultdict(empty, ledger)
            for j, symbol in enumerate(symbols):
                stake[symbol] = stake[symbol] + actual[j]
            nav = 10000.0 + sum(q[0] for q in stake.values())
            assert abs(nav - row.期初 - actual[:, 0].sum()) < 1.0e-6
            snaps[stamp] = nav, dict(stake), dict(zip(symbols, held, strict=True))
        for j, symbol in enumerate(symbols):
            ledger[symbol] = ledger[symbol] + prefix[-1, j]
        checks.append(
            [*name, *key, month + 1, same, abs(row.期末 - 10000.0 - sum(s[0] for s in ledger.values()))]
        )
    assert abs(profile.期末 - 10000.0 - sum(r[0] for r in ledger.values())) < 1.0e-5
    details = []
    windows = []
    for kind, left, right, pct in cases:
        initial, before, old = snaps[left]
        end, after, post = snaps[right]
        measured = 100.0 * (end / initial - 1.0)
        if pct is not None:
            assert abs(pct - measured) < 1.0e-6, (name, kind, left, right, pct, measured)
        prefix = [*name, kind, left, right]
        group = []
        for symbol in sorted(set(before) | set(after)):
            terms = after.get(symbol, empty()) - before.get(symbol, empty())
            if not np.any(terms):
                continue
            assert abs(terms[0] - terms[1:].sum()) < 1.0e-6
            group.append([*prefix, symbol, old.get(symbol, 0.0), post.get(symbol, 0.0), *terms])
        assert abs(sum(r[-6] for r in group) - (end - initial)) < 1.0e-6
        limiting = min(group, key=lambda r: r[-6])
        supportive = max(group, key=lambda r: r[-6])
        loss = sum(-min(0.0, r[-6]) for r in group)
        winners = sum(r[-6] > 0.0 for r in group)
        details.extend(group)
        windows.append(
            [
                *prefix,
                initial,
                end,
                measured,
                *np.sum([r[-6:] for r in group], axis=0),
                sum(abs(x) for x in old.values()),
                sum(old.values()),
                limiting[-9],
                limiting[-6],
                -limiting[-6] / loss if loss else 0.0,
                supportive[-9],
                supportive[-6],
                winners,
                len(group),
            ]
        )
    return windows, details, checks


def main(n):
    begin = time.time()
    assert digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items())
    assert all(digest(PRIOR / f) == h for f, h in read(PRIOR / "proof.json")["files"].items())
    load()
    cases = tab(PRIOR / "profiles.csv")
    months = tab(PRIOR / "months.csv")
    fields = ["样本", "开始年", "开始月", "延迟"]
    grouped = months[months.上限 == 10000].groupby(fields)
    for record in cases[(cases.上限 == 10000) & cases.样本.isin(["原名单", "滚动"])].itertuples(
        index=False, name="Profile"
    ):
        key = (record.样本, record.开始年, record.开始月, record.延迟)
        MONTHTABLE[key] = (
            record,
            list(grouped.get_group(key).sort_values("起始").itertuples(index=False, name="PositionMonth")),
        )
    assert len(MONTHTABLE) == 74 and 1 <= n <= 28
    names = sorted(MONTHTABLE)
    results = {names[0]: evaluate(names[0])}
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("fork")) as pool:
        jobs = {pool.submit(evaluate, key): key for key in names[1:]}
        for f in as_completed(jobs):
            results[jobs[f]] = f.result()
    windows, detail, checks = ([v for k in names for v in results[k][i]] for i in range(3))
    prefix = "样本 开始年 开始月 延迟 "
    interval = prefix + "窗口 时刻 截止 "
    terms = "净收益 多头行情 空头行情 执行变化 资金费 退出准备 "
    DEST.mkdir(exist_ok=True, parents=True)
    files = {}
    for label, columns, data in [
        ("checks", prefix + "年 递补 月 期初差 期末差", checks),
        (
            "events",
            interval
            + "期前 期后 变动百分比 "
            + terms
            + "总敞口 净敞口 最低合约 最低结果 负贡献占比 最高合约 最高结果 盈利合约 全部合约",
            windows,
        ),
        ("assets", interval + "合约 期初敞口 期末敞口 " + terms, detail),
    ]:
        assert all(len(r) == len(columns.split()) for r in data)
        path = DEST / (label + ".csv")
        write_csv(path, columns.split(), data)
        files[path.name] = digest(path)
    frozen(
        DEST / "proof.json",
        dict(
            registered=KEY,
            source=digest(Path(__file__)),
            earlier=digest(PRIOR / "proof.json"),
            files=files,
            elapsed=time.time() - begin,
        ),
    )
    print("分解完成", len(windows), len(detail), len(checks), time.time() - begin)


if __name__ == "__main__":
    main(int(sys.argv[1]))
