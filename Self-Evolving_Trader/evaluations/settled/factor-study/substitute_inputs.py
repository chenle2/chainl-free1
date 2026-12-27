from pathlib import Path
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from sim.group_ledger import read, frozen
from sim.regime_observation import digest
from sim.basket import utc
from sim.rate_audit import write_csv
from sim.position_signals import load
from family_coverage import tape, participant, PROGRAMS, compile_grid, DB, ARCHIVE
from family_review import ROOT, CASES
from assemble import align, apply_patches

HOME = ROOT / "replacement-evidence"
RULE = "c441da6aa7407a1719df2ce040fb5bfc4c88361b50a26115f5567da6090cb0b0"
PROGRAM = ("positions-6h", "relative-ratio-buffer", "global-accounts")
TESTS = ("完整条件", "略去持仓量", "略去溢价", "仅用价格", "全池替代")


def measure(year):
    return (
        DB
        if year == 2026
        else ROOT / ("position-2023" if year == 2023 else "position-early") / "positioning.sqlite3"
    )


def extract(year, v, n):
    p = v.panel
    base = load(ARCHIVE, p).entries[:, :, 0]
    final = load(measure(year), p).entries[:, :, 0]
    both = np.isfinite(base) & np.isfinite(final)
    np.testing.assert_array_equal(base[both], final[both])
    qty = np.where(np.isfinite(final), final, base)
    indices = align(p, n)
    filled = apply_patches(p, indices)
    anchor = np.arange(n - 2, len(p.time) - 2)
    returns = p.close[anchor] / p.close[anchor - 6] - 1.0
    interest = np.expm1(qty[anchor] - qty[anchor - 24])
    premium = p.close[anchor] / indices[anchor] - 1.0
    assert not np.isinf(premium).any() and not np.isinf(interest).any()
    series = np.stack([returns, interest, premium], axis=2)
    current = np.isfinite(series).all(2) & v.live[anchor] & v.live[anchor - 6]
    assert np.array_equal(p.time[anchor] + 7200, p.time[n:])
    return np.where(current[:, :, None], series, np.nan), filled


def choices(held, control, terms, variant):
    active = np.isfinite(terms).all(1)
    if not np.all(active[held < 0]):
        return None
    momentum = terms[:, 0]
    exclude = (held < 0) & (control >= 0) & active & (momentum > 0.0)
    include = (held == 0) & active & (momentum < 0.0)
    if variant != 4:
        include &= control < 0.0
    if variant not in (1, 3):
        exclude &= terms[:, 1] > 0.0
        include &= terms[:, 1] < 0.0
    if variant not in (2, 3):
        exclude &= terms[:, 2] > 0.0
        include &= terms[:, 2] < 0.0
    if not exclude.any() or not include.any():
        return None
    left = int(np.argmax(np.where(exclude, momentum, -np.inf)))
    right = int(np.argmin(np.where(include, momentum, np.inf)))
    assert left != right and momentum[left] > momentum[right] and held[right] == 0
    return left, right


def process(case):
    y, o = case
    months, start, end = tape(y, bool(o), True)
    total = (end - start) // 3600
    targets = np.zeros((total, 3, 20))
    support = np.zeros((total, 3), bool)
    terms = np.zeros((total, 20, 3))
    candidate = np.full((total, 2, len(TESTS), 2), -1, dtype=int)
    stats = []
    decisions = []
    identifiers = []
    models = {uid: participant(uid) for uid in PROGRAM}
    for a, b, v, n, x, z, _ in months:
        first = (a - start) // 3600
        last = (b - start) // 3600
        terms[first:last], revised = extract(y, v, n)
        p = v.panel
        identifiers.append(list(p.symbols))
        for i, key in enumerate(PROGRAM):
            for phase in range(6):
                values, active, _ = compile_grid(x, z, v, n, phase, models[key], PROGRAMS[key])
                ix = np.arange(phase, last - first, 6)
                targets[first + ix, i] = values[n + ix - 2]
                support[first + ix, i] = active[ix]
        for i, key in enumerate(PROGRAM[:2]):
            count = np.zeros(len(TESTS), int)
            planned = 0
            for step in range(first + 3, last - 3):
                entry = step - 3
                if not support[entry, i] or not support[entry, 2]:
                    continue
                planned += 1
                for test in range(len(TESTS)):
                    ids = choices(targets[entry, i], targets[entry, 2], terms[step], test)
                    if ids is None:
                        continue
                    count[test] += 1
                    left, right = ids
                    candidate[step, i, test] = left, right
                    decisions.append(
                        [
                            y,
                            o,
                            key,
                            utc(start + 3600 * step),
                            (step - 3) % 6,
                            test,
                            p.symbols[left],
                            p.symbols[right],
                            *terms[step, left],
                            *terms[step, right],
                        ]
                    )
            valid = int(np.isfinite(terms[first:last]).all(2).sum())
            stats.append([y, o, utc(a), key, planned, valid, (last - first) * 20, revised, *count.tolist()])
    earlier = ROOT / "strategy-routing" / f"{y}-{o}.npz"
    assert read(earlier.with_suffix(".json"))["sha"] == digest(earlier)
    with np.load(earlier, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["targets"][:, 1], targets[:, 1])
        np.testing.assert_array_equal(f["seen"][:, 1], support[:, 1])
    output = HOME / f"{y}-{o}"
    output.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        output / "terms.npz", active=support, weights=targets, metrics=terms, selection=candidate
    )
    write_csv(
        output / "stats.csv",
        "年 剔除LAB 月 策略 有效调仓 有效合约时点 总合约时点 补录".split() + list(TESTS),
        stats,
    )
    write_csv(
        output / "decisions.csv",
        "年 剔除LAB 策略 动作时间 起点 方案 原有 替代 原收益率 原持仓量变化 原溢价 新收益率 新持仓量变化 新溢价".split(),
        decisions,
    )
    files = {k: digest(output / k) for k in ("terms.npz", "stats.csv", "decisions.csv")}
    frozen(
        output / "evidence.json",
        dict(
            rule=RULE,
            program=digest(Path(__file__)),
            original=digest(earlier),
            symbols=identifiers,
            start=start,
            end=end,
            files=files,
        ),
    )
    print(y, o, len(decisions), int((candidate[:, :, 0, 0] >= 0).sum()), flush=True)
    return y, o, len(decisions)


def main(n):
    plan = ROOT / "replacement-evidence.json"
    assert digest(plan) == RULE and all(digest(ROOT / k) == v for k, v in read(plan)["sources"].items())
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("spawn")) as pool:
        print(list(pool.map(process, CASES)))


if __name__ == "__main__":
    main(int(sys.argv[1]))
