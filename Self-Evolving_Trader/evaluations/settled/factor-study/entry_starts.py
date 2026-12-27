from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context

import numpy as np

from compare_models import PathResult, ROOT, STD, STRESS
from live_confirmation import BASES, PREFIX
from sim.basket import timestamp, utc
from sim.entry_confirmation import configure as reviewed
from sim.portfolio_policy import bear_portfolio
from sim.net_rate import factors
from sim.rate_audit import write_csv
from sim.start_dates import starts
from sim.validate_accounts import load_models, periods
from study import POOL, CACHE, MARKS
from switching import baseline, liquidity, retention


MODELS = [prefix+name for name in BASES for prefix in ("",PREFIX)]
COHORT = ROOT/"models"
YEARS = ["2022","2023","2024","2025","2026"]
ABSOLUTE = ("all",timestamp("2022-01-01"),timestamp("2026-12-25"))


def verify_independent(mo):
    ref=mo.models[BASES[0]]
    confirm=mo.models[PREFIX+BASES[0]]
    entry=bear_portfolio(factors(mo.view.panel),confirm["market_cycle"])
    base=baseline(mo.view.panel)[0]
    fees=liquidity(mo.view,STD)
    for lag in (1,2):
        for phase in (0,5,27,77,143):
            first=mo.initial+phase
            observed=entry.select(first,lag)
            raw=retention(base,fees,first,lag,"confirm")
            np.testing.assert_array_equal(raw,observed)
            assert not ref["market_cycle"].get("entry_confirmation")


def summary(series):
    h=series.metrics()
    daily=np.concatenate(series.pnl).reshape(-1,24).sum(1)
    return [*h[:11],sum(daily>0),len(daily)]


def lengths():
    return [(f"{n}m-{utc(left)[:7]}",left,right)
            for n,left,right in starts(timestamp("2022-01-01"),timestamp("2026-12-01"),[1,3,6,12])]


def observe(params):
    worker,offsets,mode,tag=params
    registry,docs=load_models(COHORT,MODELS)
    for name in BASES:
        assert reviewed(docs[name])==docs[PREFIX+name]
    active=defaultdict(PathResult)
    detail={}
    width=lengths() if mode=="rolling" else [
        ABSOLUTE,*((year,timestamp(year+"-01-01"),min(ABSOLUTE[2],timestamp(str(int(year)+1)+"-01-01"))) for year in YEARS),
        ("latest",timestamp("2026-10-01"),timestamp("2026-12-25"))]
    for mo in periods(POOL,CACHE,docs,ABSOLUTE[1],ABSOLUTE[2],MARKS):
        if worker==0:verify_independent(mo)
        cash=replace(mo,models={k:dict(v,reinvest=False)for k,v in mo.models.items()})
        subset=[k for k,begin,end in width if begin<=mo.start and mo.end<=end]
        if not subset:continue
        for phase in offsets:
            lags=(1,2) if mode=="rolling" or phase==0 else (1,)
            for lag in lags:
                cases=[("常规",STD),("高成本",STRESS)] if lag==1 else [("延迟",STD)]
                if mode=="annual" and phase!=0:cases=cases[:1]
                for name in MODELS:
                    target,stride=mo.plan(name,phase,lag)
                    assert stride==6 and abs(target).sum(1).max()<=1+1.e-8
                    for scenario,prices in cases:
                        for term in subset:
                            if mode=="rolling" and term not in tag:continue
                            for cap,fund in (("固定",cash),("复投",mo)):
                                key=name,term,cap,phase,scenario
                                active[key].step(fund,name,phase,lag,prices,target,np.zeros(4))
        if worker==0:print(utc(mo.start)[:7],len(active),flush=True)
    rows=[]
    for key,series in active.items():
        values=summary(series)
        rows.append([*key,*values])
        if mode=="annual" and key[1] in YEARS and key[4]=="常规":
            detail["|".join(map(str,key))]=np.concatenate(series.pnl).reshape(-1,24).sum(1)
    if detail:
        np.savez_compressed(ROOT/f"entry-days-{worker}.npz",**detail)
    return rows


def main(args):
    n=args.workers
    if args.mode=="rolling":
        keys=[v[0]for v in lengths()]
        jobs=[(i,(0,),"rolling",set(keys[i::n]))for i in range(n)]
    else:
        jobs=[(i,tuple(range(i,144,n)),"annual",None)for i in range(n)]
    with ProcessPoolExecutor(max_workers=n,mp_context=get_context("spawn")) as pool:
        result=sum(pool.map(observe,jobs),[])
    expected=218*4*3*2 if args.mode=="rolling" else 7*4*146*2
    assert len(result)==expected,(len(result),expected)
    columns=["模型","回放时期","仓位限制","起点","定价情景","小时数","每小时净收益","最大回撤 %",
             "最佳日归零每小时","最佳三日归零每小时","调仓额","成交成本","资金费支出","平均名义持仓",
             "成交次数","耗尽时刻","盈利日数","自然日数"]
    write_csv(ROOT/("entry-"+args.mode+".csv"),columns,result)
    print("recorded",len(result),"exhaustions",sum(bool(v[15])for v in result),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["rolling","annual"])
    parser.add_argument("--workers",type=int,default=17)
    main(parser.parse_args())
