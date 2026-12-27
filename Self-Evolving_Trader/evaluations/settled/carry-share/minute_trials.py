from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import math
import json
import numpy as np
from study import E,S,OUT,POOL,CACHE,MARKS,NAMES,EXPLORE,STD,STRESS
from sim.basket import timestamp,utc
from sim.rate_audit import write_csv
from sim.net_rate import rate_summary
from sim.validate_accounts import periods,load_models
from sim.group_ledger import read
from minute_panel import dataset,ROOT
from minute_account import intrabar
import sys

def lineup():
    group=["adaptive-6h-"+name for name in NAMES]
    reference=["rate-short","ridge-short"]
    _,new=load_models(E/"live/staggered",group)
    _,old=load_models(E/"live/aligned/evidence/d26-03",reference)
    return {**new,**old}
CHECKS={
    "维持仓位":(0,0.,0.),
    "单币盈利1%回落0.5%":(1,.01,.005),
    "单币盈利2%回落1%":(1,.02,.01),
    "单币盈利4%回落2%":(1,.04,.02),
    "组合盈利0.4%回落0.2%":(2,.004,.002),
    "组合盈利0.8%回落0.4%":(2,.008,.004),
    "组合盈利1.6%回落0.8%":(2,.016,.008),
    "组合盈利1%退出":(2,.01,0.),
    "组合盈利2%退出":(2,.02,0.),
    "单币亏损1.5%":(3,.015,0.),
    "单币亏损3%":(3,.03,0.),
    "单币亏损6%":(3,.06,0.),
    "组合亏损0.6%":(4,.006,0.),
    "组合亏损1.2%":(4,.012,0.),
    "组合亏损2.4%":(4,.024,0.)
}
CONTROL=next(iter(CHECKS))
VARIANTS={"常规":(STD,1,.01),"延迟5分钟":(STD,5,.01),"成本加压":(STRESS,1,.0025)}
def simulate(mo,name,plan,phase,start,table,method,variant):
    a=mo.view
    f=a.panel
    m=mo.models[name]
    first=mo.initial+phase
    w,stride=plan
    assert stride==6
    scenario,wait,cap=VARIANTS[variant]
    tape=np.zeros(11)
    limit=np.inf if m.get("reinvest") else m["capital"]
    lag=m["lag_hours"]
    x=intrabar(f.open,f.close,a.volume,f.funding,np.broadcast_to(f.ticks,f.open.shape),a.step,a.minimum,a.min_amount,a.live,w,first,stride,start,limit,scenario.spread,scenario.slippage,scenario.commission,lag,m["threshold"],.0025,.25,(0.,False,1,lag,0.),np.empty((0,0)),table,mo.initial,tape,wait,CHECKS[method],cap)
    path=np.r_[np.zeros(phase),x[0]]
    assert x[6]<=1.0001 and np.isfinite(path).all()
    if method==CONTROL:
        rp,meta,_,cut=mo.settle(name,phase,lag,scenario,start,plan)
        assert cut==len(rp) and len(path)==len(rp)
        np.testing.assert_allclose(rp,path,atol=1.e-7,rtol=1.e-10)
        np.testing.assert_allclose(meta[1:],x[1:8],rtol=1.e-10,atol=1.e-7)
        assert not tape[0] and not tape[1]
    return path,np.r_[x[2],x[3],x[4],x[5],tape]

class PathStats:
    def __init__(self):
        self.balance=10000.
        self.series=[]
        self.extra=[]
    def add(self,values,info):
        self.series.append(values)
        self.balance+=values.sum()
        assert self.balance>0
        self.extra.append(info)
    def summarize(self):
        p=np.concatenate(self.series)
        a=rate_summary(p,10000.)
        b=np.stack(self.extra)
        x=b.sum(axis=0)
        return [len(p),a["usdt_per_hour"],a["max_dd_pct"],a["positive_days"],a["worst_day"],x[0],x[1],round(x[2]),x[3],round(x[4]),round(x[5]),x[6],x[7],round(x[8]),x[9],round(x[10]),b[:,11].min(),b[:,12].min(),x[13]/len(p),b[:,14].max()*100,(p.sum()-p.reshape(-1,24).sum(1).max())/len(p)]
FIELDS=["账户","日期区间","月初启动小时","情景","退出方法","自然小时","每小时净收益 USDT","最大小时回撤 %","盈利天数","最差日净收益","总交易费用","资金费支出","成交笔数","累计成交金额","触发的持仓数","提前退出成交次数","提前退出交易额","提前退出成本","部分成交数","到定期调仓时未执行完毕金额","未达最小交易量的分钟数","分钟不利价格下限","分钟末最低权益","平均持仓额","月内最大分钟回撤 %","最佳日归零每小时"]
def trial(job):
    name,phase,first,end,windows,methods,variants=job
    results={}
    model=lineup()[name]
    dates=periods(POOL,CACHE,{name:model},first,end,MARKS)
    for mo in dates:
        table=dataset(mo)
        plan=mo.plan(name,phase,model["lag_hours"])
        for period,left,right in windows:
            if mo.start<left or mo.end>right:continue
            for v in variants:
                for method in methods:
                    index=(name,period,phase,v,method)
                    stats=results.setdefault(index,PathStats())
                    path,info=simulate(mo,name,plan,phase,stats.balance,table,method,v)
                    stats.add(path,info)
    rows=[]
    for idx,p in results.items():
        m=p.summarize()
        start,stop=next((l,r)for t,l,r in windows if t==idx[1])
        assert m[0]==(stop-start)//3600
        rows.append([*idx,*m])
    print('ok',name,phase,len(rows),flush=True)
    return rows

def aggregate(rows):
    grouped={}
    for r in rows:
        grouped.setdefault((r[0],r[1],r[3],r[4]),{})[r[2]]=r
    summary=[]
    for (model,period,case,method),group in grouped.items():
        ref=grouped[model,period,case,CONTROL]
        comp=[x[6]-ref[i][6]for i,x in group.items()]
        field=lambda n:np.array([r[n]for r in group.values()])
        summary.append([model,period,case,method,len(group),np.median(field(6)),np.median(comp),np.mean(comp),sum(d>1e-7 for d in comp),field(6).min(),field(7).max(),np.median(field(25)),np.median(field(23)),np.median(field(10)/field(5)),np.median(field(14)),np.median(field(17)),np.min(field(21))])
    return summary
HEADER=["模型","时期","情景","退出方法","时点数","每小时净收益中位数","每小时配对增益中位数","平均增益","优于原方案的启动数","最低每小时","最差最大小时回撤 %","去掉最佳交易日每小时中位数","平均持仓额中位数","每小时交易成本中位数","触发减仓数中位数","提前退出费用中位数","分钟不利价格下限"]
def windows_for(id):
    if id=="nov":
        return [("2026-11",timestamp("2026-11-01"),timestamp("2026-12-01"))]
    return [("2025起",timestamp("2025-01-01"),timestamp("2026-12-25")),("2025年",timestamp("2025-01-01"),timestamp("2026-01-01")),("2026年",timestamp("2026-01-01"),timestamp("2026-12-25")),("近85天",timestamp("2026-10-01"),timestamp("2026-12-25"))]
def batch(label,windows,models,phases,methods,variants,n):
    left=min(v[1]for v in windows);right=max(v[2]for v in windows)
    jobs=[(k,i,left,right,windows,methods,variants)for k in models for i in phases]
    if n==1:
        rows=sum(map(trial,jobs),[])
    else:
        with ProcessPoolExecutor(max_workers=n,mp_context=get_context("spawn"))as pool:rows=sum(pool.map(trial,jobs),[])
    summary=aggregate(rows)
    write_csv(OUT/(label+"-paths.csv"),FIELDS,rows)
    write_csv(OUT/(label+".csv"),HEADER,summary)
    print("finish",len(rows),len(summary),flush=True)
if __name__=='__main__':
    mode=sys.argv[1]
    phases=(0,) if mode=="nov" or mode=="open" else EXPLORE
    scenarios=["常规"] if mode=="open"or mode=="scan" else list(VARIANTS)
    batch("minute-"+mode,windows_for(mode),list(lineup()),phases,list(CHECKS),scenarios,int(sys.argv[2]))

