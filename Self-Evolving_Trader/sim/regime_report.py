from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
import hashlib

import numpy as np

from microstructure.watch import atomic_json
from .basket import utc
from .group_ledger import read
from .regime_evaluation import protocol
from .regime_learning import TREATMENTS, VERSIONS
from .regime_policy import RULES


def block_range(delta, hours, samples, seed):
    if len(hours) < 2 or len(hours) != len(delta) or np.any(hours <= 0):
        raise ValueError("配对月度收益样本不完整")
    rng = np.random.default_rng(seed)
    size = len(hours)
    pairs = rng.integers(0, size, (samples, (size + 1) // 2))
    index = np.stack([pairs, (pairs + 1) % size], axis=-1).reshape(samples, -1)[:, :size]
    estimates = delta[index].sum(1) / hours[index].sum(1)
    return tuple(float(x) for x in np.quantile(estimates, [0.025, 0.975]))


def compare(history, mode, acceptance, seed, samples):
    if not history or mode not in range(1, len(VERSIONS)):
        raise ValueError("策略迭代版本或历史窗口无效")
    hours = np.array([v["pnl"].shape[-1] for v in history])
    stats = np.stack([v["stats"] for v in history])
    series = np.concatenate([v["pnl"][0] for v in history], axis=1)
    old, new = series[[0, mode]]
    if not np.allclose(series.sum(1), stats[:, 0, :, 0].sum(0), atol=1.0e-6, rtol=0):
        raise ValueError("配对月度和逐时净收益不一致")
    paired = stats[:, :, mode, 0] - stats[:, :, 0, 0]
    gains = paired[:, 0]
    delta = new - old
    lo, hi = block_range(gains, hours, samples, seed)
    current = stats[:, 0, mode, 1].max()
    past = stats[:, 0, 0, 1].max()
    ratio = np.mean(gains > 1.0e-7)
    positive = gains[gains > 0]
    concentration = positive.max() / positive.sum() if len(positive) else 1.0
    risk = stats[:, :, mode, 6]
    stressed, lagged = paired.sum(axis=0)[1:] / hours.sum()
    better = gains.sum() > 1.0e-7
    original = old.mean()
    proposed = new.mean()
    improved = delta[old < 0].sum() / len(new)
    sacrificed = -delta[old > 0].sum() / len(new)
    changed = np.concatenate([r["chosen"][mode] for r in history])
    cost_diff = (stats[:, 0, mode, 2] - stats[:, 0, 0, 2]).sum() / len(new)
    active = stats[:, 0, mode, 5] @ hours / hours.sum()
    checks = {
        "观察月份": len(history) >= acceptance.minimum_months,
        "净收益": bool(better and proposed > 0),
        "改善月份占比": bool(ratio >= acceptance.majority),
        "回撤": bool(current - past <= acceptance.drawdown_delta),
        "月份集中度": bool(concentration <= acceptance.maximum_share),
        "额外成本": bool(stressed > 0),
        "信息滞后": bool(lagged > 0),
        "净值存续": bool(np.all(risk < 0)),
        "配对区间": lo > acceptance.lower_bound,
    }
    used = np.bincount(changed, minlength=len(RULES))
    return dict(
        mode=mode,
        name=VERSIONS[mode],
        months=len(history),
        hours=len(new),
        base=float(original),
        result=float(proposed),
        increment=float(delta.mean()),
        lower=lo,
        upper=hi,
        win_months=int((gains > 1.0e-7).sum()),
        ratio=float(ratio),
        concentration=float(concentration),
        mdd=float(current),
        base_mdd=float(past),
        cost_delta=float(cost_diff),
        stress=float(stressed),
        later=float(lagged),
        loss_reduction=float(improved),
        forgone=float(sacrificed),
        idle_contribution=float(delta[old == 0].sum() / len(new)),
        active=float(active),
        mix={r.key: int(n) for r, n in zip(RULES, used) if n},
        qualified=all(checks.values()),
        failed=[k for k, v in checks.items() if not v],
        latest=float(gains[-1] / hours[-1]),
        recent=float(gains[-3:].sum() / hours[-3:].sum()),
    )


def status_changes(records, uid):
    previous = {}
    for record in records:
        if int(record["through"]) >= int(record["at"]):
            raise ValueError("训练窗口晚于决策")
        for j, rule in enumerate(RULES[1:], start=1):
            state = int(record["status"][-1, j])
            if previous.get(rule.key) == state:
                continue
            previous[rule.key] = state
            normal, cost, late = record["stressed"][-1, j].tolist()
            yield dict(
                account=uid,
                at=int(record["at"]),
                through=int(record["through"]),
                rule=rule.key,
                intervention=rule.label,
                explanation=rule.effect,
                status=TREATMENTS[state],
                active=int(record["active"][-1, j]),
                support=float(record["support"][-1, j]),
                blocks=int(record["days"][-1]),
                delta=normal,
                cost=cost,
                later=late,
                weighted=float(record["raw"][-1, j]),
                error=float(record["error"][-1, j]),
            )


def verified(path, checksum, signature, uid, version):
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError("滚动验证文件已变化")
    with np.load(path, allow_pickle=False) as source:
        if (
            str(source["uid"]) != uid
            or str(source["version"]) != version
            or str(source["protocol"]) != signature
        ):
            raise ValueError("滚动验证模型或参数版本不一致")
        return {key: source[key] for key in source.files if key not in ("uid", "version", "protocol")}


def report(stage: Path, output: Path, samples, seed):
    config = read(stage / "definition.json")
    plan = protocol(config["parameters"])
    signature = plan.signature()
    if signature != config["signature"]:
        raise ValueError("迭代规则与已登记的配置不同")
    files = read(stage / "hashes.json")
    groups = defaultdict(list)
    for name in sorted(files):
        groups[Path(name).stem].append(name)
    if set(groups) != set(config["versions"]):
        raise ValueError("缺少应验证的策略")
    output.mkdir(exist_ok=True, parents=True)
    registry = []
    earliest = []
    for uid, items in groups.items():
        version = config["versions"][uid]
        history = [verified(stage / name, files[name], signature, uid, version) for name in items]
        starts = [int(x["at"]) for x in history]
        ends = [a + x["pnl"].shape[-1] * 3600 for a, x in zip(starts, history)]
        if starts[1:] != ends[:-1]:
            raise ValueError("验证月份存在缺口")
        tests = [compare(history, mode, plan.acceptance, seed, samples) for mode in range(1, len(VERSIONS))]
        updates = list(status_changes(history, uid))
        previous = {}
        opposite = 0
        for event in updates:
            key = event["rule"]
            if event["status"] not in TREATMENTS[1:3]:
                continue
            opposite += int(key in previous and event["status"] != previous[key])
            previous[key] = event["status"]
        summary = dict(
            uid=uid,
            version=version,
            first=starts[0],
            end=ends[-1],
            comparisons=tests,
            revisions=len(updates) - len(RULES) + 1,
            reversals=opposite,
            passed=[v["mode"] for v in tests if v["qualified"]],
        )
        months = [
            dict(
                start=t,
                fit_end=int(h["through"]),
                observations=int(h["training"]),
                hours=h["pnl"].shape[-1],
                net=h["stats"][0, :, 0].tolist(),
                mdd=h["stats"][0, :, 1].tolist(),
            )
            for t, h in zip(starts, history)
        ]
        atomic_json(output / (uid + ".json"), dict(summary=summary, history=updates, months=months))
        registry.append(summary)
        earliest.append(ends[-1])
    if len(set(earliest)) != 1:
        raise ValueError("各策略评估终点不一致")
    record = dict(
        end=earliest[0],
        signature=signature,
        parameters=asdict(plan),
        draws=samples,
        seed=seed,
        accounts=registry,
    )
    atomic_json(output / "index.json", record)
    print(
        utc(earliest[0]),
        len(registry),
        sum(bool(r["passed"]) for r in registry),
        sum(r["revisions"] for r in registry),
        sum(r["reversals"] for r in registry),
    )
    return record
