from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from microstructure.watch import atomic_json
from .basket import timestamp
from .market_recovery import configure
from .rate_live import build
from .ridge_deploy import calibrate, create


def lineup(frozen, alternatives, cohort, fit):
    rate = build(frozen, cohort, 1, False)
    count = len(rate["spec"]["symbols"])
    if count != 20 or timestamp(fit["end"]) >= timestamp(cohort["asof"]):
        raise ValueError("需要 20 个合约和选币前已经拟合的模型")
    short = alternatives["short_leader"]
    if len(short) != 1 or short[0]["mode"] != "short":
        raise ValueError("缺少已选定的空头基线")
    accounts = {"rate": rate, "rate-short": dict(rate, spec=dict(rate["spec"], members=short), lead_sec=660)}
    accounts["growth-rate"] = dict(rate, reinvest=True, lead_sec=802)
    accounts["growth-skew"] = dict(accounts["rate-short"], reinvest=True, lead_sec=795)
    for side, lead in [("long", 272), ("short", 227)]:
        rule = dict(factor="return", lookback=24, direction=1, mode=side, k=count, stride=6)
        accounts["equal-" + side] = dict(rate, spec=dict(rate["spec"], members=[rule]), lead_sec=lead)
    for label, regime, lead, growth in [("short", "all", 330, 186), ("mix", "mix", 240, 113)]:
        basic = create(rate, fit, count, regime, lead)
        accounts["ridge-" + label] = basic
        accounts["growth-" + label] = dict(basic, reinvest=True, lead_sec=growth)
    recovery = dict(period=24, log_loss=0.08, duration=72, check=6, long_fraction=1.0)
    guarded = configure(accounts["ridge-mix"], recovery, 368, True)
    guarded["short_guard"] = dict(period=72, drop=0.5, maximum=0.05, check=6)
    accounts["rebound-guard"] = guarded
    cycle = dict(days=200, symbol="BTCUSDT", loss=0.15, lookback=672, count=4, stride=6, check=72)
    accounts["cycle-guard"] = dict(guarded, lead_sec=437, market_cycle=cycle)
    member = dict(guarded["spec"]["members"][0], entry_hours=6)
    staggered = dict(guarded["spec"], members=[member])
    accounts["cycle-staged"] = dict(guarded, spec=staggered, lead_sec=504, market_cycle=cycle)
    for label, trend, risk, lead in [("momentum", 0.5, 0.0, 477), ("volatility", 0.0, 0.5, 536)]:
        ranking = dict(period=336, momentum=trend, volatility=risk)
        accounts["cycle-" + label] = dict(
            guarded, spec=staggered, lead_sec=lead, market_cycle=dict(cycle, ranking=ranking)
        )
    return accounts


def reversal_controls(accounts, contract, portfolio):
    if not (0 < contract <= 1 and 0 < portfolio <= 1):
        raise ValueError("损失比例必须在 0 与 1 之间")
    rule = dict(period=72, check=6, contract_loss=contract, portfolio_loss=portfolio)
    controls = {}
    for key, source, lead in (
        ("limit-momentum", "cycle-momentum", 567),
        ("limit-volatility", "cycle-volatility", 602),
        ("limit-rebound", "rebound-guard", 637),
    ):
        controls[key] = dict(accounts[source], short_guard=rule, lead_sec=lead)
    return controls


def blended_controls(accounts, fraction):
    if not 0 < fraction < 1:
        raise ValueError("多空组合分配比例须在零与一之间")
    neutral = dict(accounts["rate"]["spec"]["members"][0], share=fraction)
    staged = accounts["cycle-staged"]["spec"]
    return {
        "blend-volatility": dict(accounts["limit-volatility"], neutral=neutral, lead_sec=715),
        "blend-momentum": dict(accounts["limit-momentum"], neutral=neutral, lead_sec=758),
        "staged-rebound": dict(accounts["limit-rebound"], spec=staged, lead_sec=685),
    }


def save(folder, accounts):
    for key, model in accounts.items():
        target = folder / key / "model.json"
        if target.exists() and json.loads(target.read_text()) != model:
            raise ValueError(f"{key} 已有不同版本，请指定新的输出目录")
        if not target.exists() and (target.parent / "paper.json").exists():
            raise ValueError(f"{key} 的历史账本缺少模型")
    versions = {}
    for key, model in accounts.items():
        target = folder / key / "model.json"
        if not target.exists():
            target.parent.mkdir(exist_ok=True, parents=True)
            atomic_json(target, model)
        versions[key] = hashlib.sha256(target.read_bytes()).hexdigest()
    return versions


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--pool", type=Path, required=True)
    cli.add_argument("--market", nargs=2, action="append", required=True)
    cli.add_argument("--baseline", type=Path, required=True)
    cli.add_argument("--learning", type=Path, required=True)
    cli.add_argument("--asof", type=timestamp, required=True)
    cli.add_argument("--reversal-loss", nargs=2, type=float, metavar=("CONTRACT", "PORTFOLIO"))
    cli.add_argument("--neutral-share", type=float)
    cli.add_argument("--selloff", action="store_true")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    cohorts = json.loads((args.pool / "pool.json").read_text())["cohorts"]
    cohort = next(r for r in cohorts if timestamp(r["asof"]) == args.asof)
    sources = {int(year): Path(path) for year, path in args.market}
    parameters = json.loads((args.learning / "learning.json").read_text())
    frozen = json.loads((args.baseline / "frozen.json").read_text())
    names = json.loads((args.baseline / "diversified.json").read_text())
    if args.asof < timestamp(frozen["cutoff"]) or int(frozen["universe"]) != parameters["count"]:
        cli.error("选币时间或合约数量与拟合记录不符")
    fit = calibrate(sources, args.asof, parameters)
    accounts = lineup(frozen, names, cohort, fit)
    if args.reversal_loss:
        accounts.update(reversal_controls(accounts, *args.reversal_loss))
    if args.neutral_share is not None:
        if not args.reversal_loss:
            cli.error("混合组合需要指定反弹情景损失上限")
        accounts.update(blended_controls(accounts, args.neutral_share))
    if args.selloff:
        if args.neutral_share is None:
            cli.error("跌幅对照需要多空组合")
        rule = dict(
            period=24,
            check=6,
            volatility_hours=168,
            floor=0.005,
            deviations=2.0,
            rising_share=0.15,
            net_short=0.25,
        )
        for factor in ("momentum", "volatility"):
            accounts["selloff-" + factor] = dict(accounts["blend-" + factor], selloff=rule)
    for name, digest in save(args.output, accounts).items():
        print(name, digest)


if __name__ == "__main__":
    main()
