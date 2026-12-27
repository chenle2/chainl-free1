from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context

import numpy as np
from compare_models import HEAD, NAMES, PARAMS, PathResult, STD, tasks, timeline, execution, configure
from sim.basket import utc
from sim.rate_audit import write_csv
from rolling import ROOT
from switching import RULES, baseline, liquidity, retention


def run(spec):
    k,shifts,windows,options=spec
    accounts=defaultdict(PathResult)
    moments=tuple(tasks(shifts,k))
    for mo in timeline(*windows):
        current=utc(mo.start)[:7]
        slices=[current[:4]]
        if current>="2026-10":
            slices.append("latest")
        compound=replace(mo,models={f:configure(m,PARAMS) for f,m in mo.models.items()})
        limited=replace(mo,models={f:dict(m,reinvest=False) for f,m in compound.models.items()})
        cost=liquidity(mo.view,STD)
        for family,standard in zip(NAMES,baseline(mo.view.panel)):
            original=mo.alternative[family]
            for tag,phase,lag,fee in moments:
                first=mo.initial+phase
                section=slice(first-1-lag,len(original)-1-lag,6)
                primary=None
                for option in options:
                    hedge=retention(standard,cost,first,lag,option)
                    if option=="core":
                        np.testing.assert_array_equal(original,hedge)
                    w,step=execution(mo.view,mo.initial,phase,lag,compound.models[family],None,mo.inputs,
                                     mo.previous[family],hedge,mo.neutral[family])
                    if option=="core":
                        primary=w
                    assert step==6 and np.max(np.abs(w).sum(axis=1))<=1+1.e-8
                    op=abs(w[section]-primary[section]).sum(axis=1)
                    changes=np.count_nonzero(abs(hedge[section]-original[section]).sum(axis=1)>1.e-8)
                    counts=np.array([changes,len(op),np.count_nonzero(op>1.e-8),op.sum()])
                    for band in slices:
                        for cap,plan in (("固定",limited),("复投",compound)):
                            key=(family,band,cap,tag,option)
                            accounts[key].step(plan,family,phase,lag,fee,w,counts)
        if k==0:
            print(current,len(accounts),flush=True)
    rows=[]
    for key,track in accounts.items():
        values=track.metrics()
        values[-1]=track.calls[3]/max(1,track.calls[1])
        rows.append([*key,*values])
    return rows


def main(args):
    from compare_models import EXPLORATION,audit
    times=EXPLORATION if args.explore else tuple(range(144))
    n=min(len(times),args.workers)
    jobs=[(i,times[i::n],(args.start,args.end),tuple(RULES)) for i in range(n)]
    with ProcessPoolExecutor(max_workers=n,mp_context=get_context("spawn")) as pool:
        records=sum(pool.map(run,jobs),[])
    audit(records)
    folder=ROOT/args.save
    folder.mkdir(exist_ok=True)
    write_csv(folder/"accounts.csv",HEAD,records)
    print("paths",len(records),"failed",sum(1 for r in records if r[15]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--start",default="2022-01-01")
    parser.add_argument("--end",default="2026-12-25")
    parser.add_argument("--workers",type=int,default=16)
    parser.add_argument("--explore",action="store_true")
    parser.add_argument("--save",required=True)
    main(parser.parse_args())
