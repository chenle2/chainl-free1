from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pilot_cash_rolling import COLS, summary
from pilot_continuous_capital import OUTPUT as PRIOR
from pilot_continuous_capital import STARTS, account, context, settings
from pilot_exit_reserve import BLOCKS, CONFIGS, INPUTS, ROLL
from pressure_audit import HOME, tab

from sim.boundary_liquidity import boundary_plan, predicted_depth
from sim.continuous_cash import score_days
from sim.feedback import require
from sim.group_ledger import frozen, read
from sim.rate_audit import write_csv
from sim.regime_observation import digest

OUTPUT = HOME / "boundary-liquidity-192"
PLAN = OUTPUT.with_suffix(".json")
KEY = "cac9ed89329dcda108103bcf0cc1e99dcfe7ebfd49609772a33670ed18b69390"
SPEC = read(PLAN)["design"]
INDICATORS = {}
BASE = {}
FIELDS = []


def prepare():
    context()
    history = tab(PRIOR / "accounts.csv")
    FIELDS.extend(history.columns[7:])
    for row in history.itertuples():
        if row.配置 in SPEC["配置"] and row.退出线 in SPEC["退出"] and row.复投率 in SPEC["复投"]:
            BASE[
                row.环境,
                row.维护率,
                row.配置,
                row.退出线,
                row.剔除,
                row.复投率,
                row.日损模式,
                row.名单,
                row.起始月,
            ] = row
    for key, block in BLOCKS.items():
        for lag in (15, 18):
            for ban in (0, 1):
                args = INPUTS[lag, 10 if ban else 0, key]
                indicators = predicted_depth(
                    args[0], args[1], args[4], block["symbols"], args[2], args[6], SPEC
                )
                INDICATORS[key, lag, ban] = indicators


def adjust(job, mode):
    cfg = settings(job)
    delay = int(cfg[8])
    exclude = job[4]
    for key in BLOCKS:
        full = INPUTS[delay, 10 if exclude else 0, key]
        depth = INDICATORS[key, delay, exclude]
        selected, allowed, _ = boundary_plan(full[6], full[7], depth, cfg[2] * cfg[0], mode)
        INPUTS[delay, 192, key] = (*full[:6], selected, allowed)
    return cfg


def primary(job):
    _, mm, pair, limit, _, fraction, rule = job
    return mm == 0.05 and pair == SPEC["主配置"] and limit == SPEC["主退出"] and fraction == 0.5 and rule == 1


def run(item):
    job, mode = item[:-1], item[-1]
    cfg = adjust(job, mode)
    rows = []
    examples = []
    for alt, label, a, b, parts, months in STARTS:
        t = int(CONFIGS[alt][a])
        flag, fail, ledger, state = account(cfg, job[6], 192, alt, a, b, parts)
        metrics = score_days(t, ledger, state, SPEC["资金"], flag, fail, SPEC["日目标"], months)
        if not mode:
            ref = BASE[(*job, alt, label)]
            require(
                ref.状态 == flag
                and ref.结清天数 == metrics[2]
                and ref.最长连续 == metrics[15]
                and abs(ref.已结净额 - metrics[5]) < 1e-6,
                "连续基准无法复现",
            )
        rows.append([*item, alt, label, *metrics])
        if label == "全程" and primary(job):
            examples.append(([*item, alt], ledger))
        if metrics[17] or metrics[18]:
            folder = OUTPUT / "reached"
            folder.mkdir(parents=True, exist_ok=True)
            identifier = "-".join(map(str, (*item, alt, label)))
            np.savez_compressed(folder / (identifier + ".npz"), ledger=ledger)
    short = None
    if primary(job):
        short = np.empty((len(ROLL), len(COLS)))
        for k, (_, alt, a, b, sections) in enumerate(ROLL):
            status, failed, values, final = account(cfg, job[6], 192, alt, a, b, sections)
            short[k] = summary(values, status, failed, final[4])
    return rows, examples, short


def jobs():
    choices = []
    for e in SPEC["环境"]:
        for mm in SPEC["维持率"]:
            for pair in SPEC["配置"]:
                for limit in SPEC["退出"]:
                    for ban in (0, 1):
                        if ban and (pair != SPEC["主配置"] or mm != 0.05):
                            continue
                        for fraction in SPEC["复投"]:
                            for rule in SPEC["日损"]:
                                case = (e, mm, pair, limit, ban, fraction, rule)
                                if primary(case):
                                    modes = range(len(SPEC["政策"]))
                                elif mm == 0.05 or (rule == 1 and fraction == 0.5):
                                    modes = (0, SPEC["主项"])
                                else:
                                    continue
                                choices.extend((*case, mode) for mode in modes)
    return choices


def diagnostics():
    result = []
    for (key, lag, ban), (final, switch, amounts, counts) in INDICATORS.items():
        if ban:
            continue
        choices = INPUTS[lag, 0, key][6]
        for t, j in zip(*np.nonzero(final[:, None] & (choices != 0)), strict=True):
            value = choices[t, j]
            name = BLOCKS[key]["symbols"][t, abs(value) - 1]
            avail = amounts[t, j] if np.isfinite(amounts[t, j]) else None
            result.append(
                [
                    *key,
                    lag,
                    int(BLOCKS[key]["clock"][t]),
                    int(switch[t]),
                    name,
                    int(np.sign(value)),
                    counts[t, j],
                    avail,
                ]
            )
    return result


def main(workers):
    begin = time.monotonic()
    require(
        digest(PLAN) == KEY and all(digest(Path(f)) == h for f, h in read(PLAN)["inputs"].items()),
        "原始输入变化",
    )
    proof = OUTPUT / "proof.json"
    meta = {
        "plan": KEY,
        "script": digest(Path(__file__)),
        "engine": digest(Path("sim/boundary_liquidity.py")),
    }
    if proof.exists():
        saved = read(proof)
        require(
            all(saved[k] == v for k, v in meta.items())
            and all(digest(OUTPUT / f) == v for f, v in saved["files"].items()),
            "结果变化",
        )
        return
    prepare()
    cases = jobs()
    run(cases[0])
    start = time.monotonic()
    print("边界风险对照", len(cases), start - begin, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        collected = list(pool.map(run, cases))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    fields = ["环境", "维护率", "配置", "退出线", "剔除", "复投率", "日损模式", "政策"] + FIELDS
    records = [row for rows, _, _ in collected for row in rows]
    require(
        len(records) == len(STARTS) * len(cases) and all(len(r) == len(fields) for r in records),
        "账本字段有误",
    )
    write_csv(OUTPUT / "accounts.csv", fields, records)
    write_csv(
        OUTPUT / "depth.csv",
        ["年份", "名单", "分钟", "时点", "名单切换", "合约", "方向", "观察小时", "估计金额"],
        diagnostics(),
    )
    detail = [r for v in collected for r in v[1]]
    short = [(item, v[2]) for item, v in zip(cases, collected, strict=True) if v[2] is not None]
    require(all(v.shape == (len(ROLL), len(COLS)) for _, v in short), "短窗口遗漏")
    np.savez_compressed(
        OUTPUT / "examples.npz",
        jobs=np.array([r[0] for r in detail]),
        ledger=np.stack([r[1] for r in detail]),
    )
    np.savez_compressed(
        OUTPUT / "windows.npz",
        jobs=np.array([r[0] for r in short]),
        grid=np.stack([r[1] for r in short]),
        starts=np.array([r[:2] for r in ROLL]),
    )
    files = {f: digest(OUTPUT / f) for f in ("accounts.csv", "depth.csv", "windows.npz", "examples.npz")}
    files.update({str(f.relative_to(OUTPUT)): digest(f) for f in (OUTPUT / "reached").glob("*.npz")})
    frozen(
        proof,
        {
            **meta,
            "files": files,
            "runs": len(records),
            "prep": start - begin,
            "replay": time.monotonic() - start,
        },
    )
    print("账户复核", len(records), "短期观察", len(short), time.monotonic() - begin)


if __name__ == "__main__":
    main(int(sys.argv[1]))
