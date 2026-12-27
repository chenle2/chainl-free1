from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
from assemble import ROOT, ARCHIVE, align, apply_patches, POOLS
from live_inputs import KEYS
from sim.basket import timestamp, utc
from sim.engine import ExecutionCosts
from sim.position_signals import load
from sim.rate_audit import write_csv
from sim.rate_fit import month_edges, sample, simulate


def current_values(view,first):
    p=view.panel
    qty=pd.DataFrame(p.volume).rolling(6).sum().to_numpy()
    taken=pd.DataFrame(p.buy).rolling(6).sum().to_numpy()
    signed=(2*taken-qty)/np.where(qty>0,qty,np.nan)
    state=load(ARCHIVE,p).entries
    index=align(p,first)
    apply_patches(p,index)
    oi=np.full_like(signed,np.nan)
    oi[24:]=state[24:,:,0]-state[:-24,:,0]
    premium=np.log(p.close/index)
    disparity=state[:,:,3]-state[:,:,4]
    return (signed,oi,premium,disparity)


def holdings(score,active,sign):
    known=active&np.isfinite(score)
    n=known.sum(axis=1)
    order=np.where(known,score*sign,np.inf)
    ranks=order.argsort(axis=1,kind="stable").argsort(axis=1,kind="stable")
    shorts=ranks<4
    longs=(ranks>=n[:,None]-4)&known
    valid=(n>=16)&(np.max(np.where(known,score,-np.inf),axis=1)>np.min(np.where(known,score,np.inf),axis=1))
    allocations=np.where(valid[:,None],(longs.astype(float)-shorts.astype(float))*.125,0.)
    assert (allocations.sum(axis=1)==0).all()and not np.any((allocations!=0)&~known)
    return allocations


def run(month):
    left,right=month
    label=utc(left)[:7]
    view,first=sample(POOLS[int(label[:4])],"20",left,right)
    signals=current_values(view,first)
    records=[]
    for feature,raw in zip(KEYS,signals):
        for side in (1,-1):
            w=holdings(raw,view.live,side)
            for span in (6,12,24,48):
                for phase in range(6):
                    for tier,cost,lag in (("正常",ExecutionCosts(4.,1.,5.),1),
                                          ("增加成本",ExecutionCosts(10.,3.,5.),1),
                                          ("信号延迟",ExecutionCosts(4.,1.,5.),2)):
                        path=simulate(view,w,first+phase,span,10000.,10000.,cost,lag,.005)
                        pnl,dd,fees,carry,fills,volume,peak,gross=path
                        assert peak<=1.00001
                        days=np.r_[np.zeros(phase),pnl].reshape(-1,24).sum(1)
                        records.append([label,feature,side,span,phase,tier,len(pnl)+phase,pnl.sum(),dd*100.,
                                        fees,carry,fills,volume,gross,days.max(),days.min()])
    print(label,len(records),flush=True)
    return records


def main(end,workers):
    months=month_edges(timestamp("2023-01-01"),end)
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn"))as pool:
        rows=sum(pool.map(run,months),[])
    columns=["起始月","交易因素","方向","间隔","首日启动小时","成本或延迟","小时数","净收益","月内最大回撤 %",
             "费用","资金费净支出","成交笔数","换仓金额","名义持仓之和","最佳日","最差日"]
    write_csv(ROOT/"direct-months.csv",columns,rows)
    matrix=pd.DataFrame(rows,columns=columns)
    stats=[]
    for (feature,side,span),raw in matrix.groupby(["交易因素","方向","间隔"]):
        for name,left,stop in (("形成期","2023-01","2026-01"),("2026","2026-01","2027-01"),("近85天","2026-10","2027-01")):
            part=raw[(raw["起始月"]>=left)&(raw["起始月"]<stop)]
            if part.empty:continue
            real=part[part["成本或延迟"]=="正常"]
            n=real["小时数"].sum()
            speeds=real.groupby("首日启动小时")["净收益"].sum()*6/n
            gains=[part[part["成本或延迟"]==scenario]["净收益"].sum()/n for scenario in ("正常","增加成本","信号延迟")]
            months=real.groupby("起始月")["净收益"].mean()
            no_peak=(months.sum()-months.max())*6/n
            stats.append([feature,side,span,name,len(months),n//6,*gains,speeds.median(),speeds.min(),int(sum(speeds>0)),
                          int(sum(months>0)),no_peak,real["费用"].sum()/n,real["资金费净支出"].sum()/n,
                          real["月内最大回撤 %"].max()])
    write_csv(ROOT/"direct-summary.csv",["交易因素","方向","持有小时","时段","按月独立启动数","自然小时",
        "每小时净收益均值","增加成本后均值","信号延后均值","六个起点每小时净收益中位数","最低每小时","盈利起点数",
        "盈利月数","最佳月净收益按零后每小时","每小时交易费","每小时资金费净支出","最差月内最大回撤 %"],stats)
    print("direct",len(rows),len(stats))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--end",type=timestamp,default="2026-12-25")
    cli.add_argument("--workers",type=int,default=12)
    options=cli.parse_args()
    main(options.end,options.workers)
