import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from sim.regime_observation import digest
from sim.rate_audit import write_csv
from sim.basket import utc
from sim.group_ledger import read, frozen
from family_review import SOURCE, ROOT, CASES, validated
from family_coverage import tape, participant, early_prices, restored
from family_benchmark import costs
from substitute_inputs import HOME, RULE, PROGRAM, TESTS
from exchange_order import path, evaluate, Windowed


def load(year, o):
    folder = HOME / f"{year}-{o}"
    info = read(folder / "evidence.json")
    assert info["rule"] == RULE and info["program"] == digest(SOURCE / "substitute_inputs.py")
    assert all(digest(folder / k) == v for k, v in info["files"].items())
    with np.load(folder / "terms.npz", allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    months, start, stop = tape(year, bool(o), False)
    assert info["start"] == start and info["end"] == stop
    assert all(
        list(v.panel.symbols) == s for (a, b, v, n, _, _, _), s in zip(months, info["symbols"], strict=True)
    )
    return months, start, stop, data, digest(folder / "evidence.json")


def events(output, issues, key, src, mo, book, states, model, engine, program, series, begin):
    a, b, v, n, _, _, _ = mo
    for k, basis in states.items():
        q = basis[1]
        row = begin + k
        chosen = src["selection"][row, program]
        if not (chosen[:, 0] >= 0).any():
            continue
        assert k + 3 < len(book) and k >= 3
        stamp = a + k * 3600
        assert k % 6 == (key[4] + 3) % 6
        already = {}
        for method, (left, right) in enumerate(chosen):
            if left < 0:
                continue
            symbol = v.panel.symbols[left]
            other = v.panel.symbols[right]
            prefix = [*key, utc(stamp), method, symbol, other]
            if basis[5] or q[left] >= 0 or abs(q[right]) > 1.0e-8 or not v.live[n + k, [left, right]].all():
                why = (
                    "需先风控"
                    if basis[5]
                    else "原持仓缺失或替代合约已有仓位"
                    if q[left] >= 0 or abs(q[right]) > 1.0e-8
                    else "合约已停用"
                )
                issues.append([*prefix, why])
                continue
            if (left, right) not in already:
                already[left, right] = [
                    evaluate(v, model, engine, basis, k, (left, right), arm) for arm in range(4)
                ]
            versions = already[left, right]
            original = versions[0][0]
            np.testing.assert_allclose(original[:, 0], [r[1] for r in book[k : k + 3]], atol=1.0e-6, rtol=0)
            np.testing.assert_allclose(original[:, 0], series[row : row + 3], atol=1.0e-6, rtol=0)
            prior = float(basis[3][left])
            signal = src["metrics"][row]
            assert signal[left, 0] > 0.0 and signal[right, 0] < 0.0
            if method not in (1, 3):
                assert signal[left, 1] > 0.0 and signal[right, 1] < 0.0
            if method not in (2, 3):
                assert signal[left, 2] > 0.0 and signal[right, 2] < 0.0
            before = v.panel.close[n + k - 1]
            terminal = v.panel.close[n + k + 2]
            relative = (terminal[left] / before[left] - terminal[right] / before[right]) * 100
            for mode, (ledger, extra) in enumerate(versions):
                pnl = ledger[:, 0].sum()
                nav = basis[0] + np.r_[0.0, ledger[:, 0].cumsum()]
                fall = 100 * max(1.0 - nav / np.maximum.accumulate(nav))
                amount = ledger[0, 3] - original[0, 3]
                if mode == 3 and extra[0] is not None:
                    assert stamp + key[5] <= extra[0] <= stamp + key[5] + 900
                output.append(
                    [
                        *prefix,
                        mode,
                        int(basis[4][left] < 0.0),
                        prior,
                        float(-q[left] * before[left]),
                        float(relative),
                        pnl,
                        pnl - original[:, 0].sum(),
                        fall,
                        float(ledger[:, 1].sum() - original[:, 1].sum()),
                        float(ledger[:, 2].sum() - original[:, 2].sum()),
                        float(ledger[-1, 5] - original[-1, 5]),
                        amount,
                        int(ledger[-1, 4]),
                        *extra,
                    ]
                )


def study(job):
    y, o, tier = job
    frames, start, stop, data, source = load(y, o)
    prev, _, values, problems, audit = validated(y, o, "direct")
    assert problems.empty
    keep = prev[(prev.费用 == tier) & prev.策略.isin(PROGRAM[:2])]
    truth = {(r.策略, int(r.启动), int(r.延迟秒)): values[i] for i, r in keep.iterrows()}
    rows = []
    gaps = []
    controls = []
    pricing = early_prices if y == 2023 else restored
    for i, uid in enumerate(PROGRAM[:2]):
        template = participant(uid)
        fees = costs(template, tier)
        model = dict(template, scenario=dict(template["scenario"], costs=fees))
        for phase in range(6):
            ordering = []
            for m in frames:
                a, b, v, n, _, _, _ = m
                origin = (a - start) // 3600
                end = (b - start) // 3600
                due = (np.arange(end - origin) % 6 == phase) & data["active"][origin:end, i]
                signal = np.zeros_like(v.panel.open)
                signal[n - 2 : n - 2 + len(due)] = data["weights"][origin:end, i]
                ordering.append((m, due, signal, origin))
            for lag in (0, 60, 180) if tier == "regular" else (180, 600):
                anchor = truth[uid, phase, lag]
                tag = [y, o, tier, uid, phase, lag]
                entry = Windowed(lag, fees, pricing)
                counter = Windowed(lag, fees, pricing)
                entry.ends = {utc(k[0])[:7]: k[1] for k in frames}
                counter.ends = entry.ends
                wealth = 10000.0
                gains = []
                for m, due, signal, origin in ordering:
                    a, b, v, n, _, _, _ = m
                    ledger, deals, coins, snapshot = path(v, model, a, b, signal, due, entry, phase, wealth)
                    wealth = ledger[-1][2]
                    gains.extend(r[1] for r in ledger)
                    events(rows, gaps, tag, data, m, ledger, snapshot, model, counter, i, anchor, origin)
                np.testing.assert_allclose(gains, anchor, atol=1.0e-6, rtol=0)
                assert not entry.tally["estimated"] and not counter.tally["estimated"]
                controls.append([*tag, len(gains), wealth - 10000, len(entry.records)])
            print(job, uid, phase, len(rows), len(gaps), flush=True)
    where = HOME / f"{tier}-{y}-{o}"
    where.mkdir(parents=True, exist_ok=True)
    prefix = "年 剔除LAB 情景 策略 起点 延迟 "
    cases = prefix + "动作时间 条件 原有 替代 "
    files = {}
    for filename, keys, records in [
        (
            "trades",
            cases
            + "动作 延续空头 已知首两小时损益 原持仓额 相对价格 后续三小时净收益 相对保持 最大回撤 交易成本差 资金费差 退出准备差 调仓额 次数 后一笔UTC秒 平仓额 新开上限 计划新仓 实际新仓 原仓未平 状态",
            rows,
        ),
        ("gaps", cases + "原因", gaps),
        ("matched", prefix + "小时 净收益 原账户成交", controls),
    ]:
        file = where / (filename + ".csv")
        assert all(len(r) == len(keys.split()) for r in records)
        write_csv(file, keys.split(), records)
        files[file.name] = digest(file)
    assert len(controls) == (36 if tier == "regular" else 24)
    frozen(
        where / "report.json",
        dict(
            rule=RULE,
            benchmark=audit,
            code=digest(Path(__file__)),
            engine=digest(SOURCE / "exchange_order.py"),
            feed=source,
            files=files,
            rows=len(rows),
            gaps=len(gaps),
            tests=TESTS,
        ),
    )
    return y, o, tier, len(rows), len(gaps)


def main(workers, tier):
    assert tier in ("regular", "pressure")
    p = ROOT / "replacement-evidence.json"
    assert digest(p) == RULE and all(digest(ROOT / k) == v for k, v in read(p)["sources"].items())
    todo = [(y, o, tier) for y, o in CASES]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        print(list(pool.map(study, todo)))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
