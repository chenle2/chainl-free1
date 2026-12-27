from pathlib import Path
from hashlib import sha256
import inspect
import math
import json
import numpy as np
from numba import njit
from sim import rate_fit
from sim.basket import timestamp, utc
from sim.validate_accounts import periods, load_models
from sim.net_rate import factors, rate_summary
from sim.engine import ExecutionCosts
from sim.rate_audit import write_csv
from sim.rate_fit import friction
from sim.rotation_select import shift

@njit
def compensate(weights, proposed, rank, volume, budget, valid, kind, participation, coin_limit):
    long_ = 0.0
    short_ = 0.0
    affected = False
    smallest = budget
    for i in range(len(weights)):
        if weights[i] == 0.0:
            continue
        affected |= abs(weights[i])*budget > volume[i] * participation or not valid[i]
        long_ += max(0.0, proposed[i])
        short_ -= min(0.0, proposed[i])
        smallest = min(smallest, abs(proposed[i]))
    if not affected or kind == 0:
        return affected
    if kind == 1:
        for i in range(len(proposed)):
            if proposed[i] != 0:
                proposed[i] *= min(long_,short_) / (long_ if proposed[i]>0 else short_)
    if kind == 2:
        for i in range(len(proposed)):
            if proposed[i] != 0:
                proposed[i] = math.copysign(smallest, proposed[i])
    if kind in (3,4):
        m=len(weights)
        for side in (1,-1):
            remaining=budget*0.5-(long_ if side>0 else short_)
            if kind==4:
                remaining=short_-long_ if side>0 else long_-short_
            while remaining>1.e-8:
                best=-1
                score=-1.e15
                for j in range(m):
                    if weights[j] != 0 or proposed[j] != 0 or not valid[j] or volume[j]<=0:
                        continue
                    if kind==3 and ((rank[j] < m//2 and side>0) or (rank[j] >= m//2 and side<0)):
                        continue
                    value=side*rank[j] if kind==3 else volume[j]
                    if value>score:
                        best=j
                        score=value
                if best<0:
                    break
                amount=min(remaining,volume[best]*participation,budget*coin_limit)
                proposed[best]=side*amount
                remaining-=amount
    return affected

def compile_test():
    base=inspect.getsource(rate_fit.account.py_func)
    assert base.count("log,\n):")==1 and base.count("            scale = min(")==1
    text=base.replace("@njit(cache=True)","@njit").replace("def account(","def alternative(").replace("log,\n):","log, ranklist, kind, stats,\n):")
    text=text.replace("            scale = min(",'''            if scheduled:
                cutoff=t-1-lag
                effective=compensate(weights[cutoff],proposed,ranklist[cutoff],volumes[cutoff],budget,valid[t],kind,participation,coin_limit)
                stats[0]+=1.0
                if effective:
                    stats[1]+=1.0
                    stats[2]+=abs(proposed.sum())
                    stats[3]+=proposed.sum()
                exposure=np.abs(proposed).sum()
            scale = min(''')
    space=dict(math=math,njit=njit,np=np,friction=friction,compensate=compensate)
    exec(text,space)
    return space["alternative"]

def sample_acts(mo,plan,name,phase,before,kind,lag,cost,ranks,stats):
    weights,stride=plan
    p=mo.view.panel
    first = mo.initial+phase
    model=mo.models[name]
    book=np.zeros((len(p.time)-first,len(p.symbols)+2))
    v=mo.view
    tokens=kernel(p.open,p.close,v.volume,p.funding,np.broadcast_to(p.ticks,p.open.shape),v.step,v.minimum,v.min_amount,v.live,weights,first,stride,before,np.inf if model.get("reinvest") else model["capital"],cost.spread,cost.slippage,cost.commission,lag,model["threshold"],0.0025,0.25,(0.,False,1,lag,0.),book,ranks,kind,stats)
    assert tokens[6]<=1.0001
    path=np.r_[np.zeros(phase),tokens[0]]
    failure=mo.stop_index(phase,before,path,book)
    if failure<len(path):
        path[failure:]=0.0
        path[failure]=-before-float(path[:failure].sum())
    actual=(book[::stride,2:]*p.open[first::stride]).sum(1)
    stats[4]+=abs(actual).sum()
    stats[5]+=actual.sum()
    stats[6]+=tokens[7]
    stats[7]+=tokens[2]
    stats[8]+=tokens[3]
    stats[9]+=tokens[4]
    return path,failure

folder=Path("evaluations")
settled=folder/"settled"
outdir=settled/"liquidity"
roots={i:folder/f"full/liquid-{i}" for i in range(2021,2026)} | {2026:folder/"liquid"}
prices=settled/"minute-risk"
marks={timestamp(k[:10]):prices for k in json.loads((prices/"manifest.json").read_text())}
sha,models=load_models(folder/"live/aligned/evidence/d26-03",["rate","growth-rate"])
references=settled/"library/historical"
modes=["原仓位","缩减较大一侧","等额缩减","同侧后续排名","高流动性对冲"]
kernel=compile_test()


def months():
    for mo in periods(roots,{},models,timestamp('2022-01-01'),timestamp('2026-12-25'),marks):
        matrix=factors(mo.view.panel)['momentum_carry',336]
        ranks=np.argsort(np.argsort(matrix,axis=1,kind="stable"),axis=1,kind="stable")
        assert np.array_equal(mo.fixed['rate'],np.where(ranks<2,-.25,np.where(ranks>=18,.25,0.)))
        yield mo,ranks

def simulate(data,selection,phases,modes_used,names,extras):
    if not selection:
        raise ValueError("时段为空")
    first=selection[0]
    last=selection[-1]
    result=[]
    for name in names:
        model=models[name]
        std=ExecutionCosts(**model["scenario"]["costs"])
        run=[(str(k),k,model["lag_hours"],std) for k in phases]
        if extras:
            run+=[("stress",0,model["lag_hours"],ExecutionCosts(10.,3.,5.)),("later",0,model["lag_hours"]+1,std)]
        for label,phase,lag,cost in run:
            for kind in modes_used:
                stats=np.zeros(10)
                chunks=[]
                capital=model["capital"]
                exhausted=""
                for i in selection:
                    mo,ranks=data[i]
                    if exhausted:
                        chunks.append(np.zeros((mo.end-mo.start)//3600))
                        continue
                    path,cut=sample_acts(mo,mo.plan(name,phase,lag),name,phase,capital,kind,lag,cost,ranks,stats)
                    chunks.append(path)
                    capital=max(0.0,capital+float(path.sum()))
                    if cut<len(path):
                        exhausted=utc(mo.start+cut*3600)
                report=rate_summary(np.concatenate(chunks),model["capital"])
                assert abs(model["capital"]+report["net"]-capital)<1e-5
                assert report["hours"]==(data[last][0].end-data[first][0].start)//3600
                result.append([name,utc(data[first][0].start),utc(data[last][0].end),label,modes[kind],report["hours"],report["usdt_per_hour"],report["max_dd_pct"],exhausted,int(stats[0]),int(stats[1]),stats[2]/max(1,stats[1]),stats[3]/max(1,stats[1]),stats[4]/max(1,stats[0]),stats[5]/max(1,stats[0]),stats[6]/report["hours"],stats[7],stats[8],int(stats[9])])
    return result
columns=["模型","开始 UTC","结束 UTC（不含）","调仓相位或情景","仓位处理","自然小时","每小时净收益 USDT","最大回撤 %","净值耗尽时间","计划调仓次数","触及容量次数","受限时平均目标净敞口绝对值","受限时平均目标净敞口","平均实际净敞口绝对值","平均实际净敞口","平均名义金额","交易成本","资金费","成交笔数"]

def summary(rows,window):
    result=[]
    for name in models:
        subset=[r for r in rows if r[0]==name]
        base={r[3]:r for r in subset if r[4]==modes[0]}
        ref=json.loads((references/window/(name+".json")).read_text())
        assert sha[name]==ref['model']
        for label,r in base.items():
            stored=ref['metrics'][label]
            assert abs(stored["usdt_per_hour"]-r[6])<1.e-7,(name,window,label,stored['usdt_per_hour'],r[6])
            assert abs(stored['max_dd_pct']-r[7])<1.e-6
        for mode in modes:
            run=[r for r in subset if r[4]==mode and r[3].isdecimal()]
            med=np.median
            pnl=[r[6] for r in run]
            diff=[r[6]-base[r[3]][6] for r in run]
            lookup={r[3]:r for r in subset if r[4]==mode}
            result.append([name,window,run[0][1],run[0][2],mode,len(run),med(pnl),min(pnl),max(pnl),med(diff),sum(d>1.e-8 for d in diff),max(r[7] for r in run),sum(bool(r[8]) for r in run),lookup["0"][6],lookup["stress"][6],lookup["later"][6],med([r[10] for r in run]),med([r[13] for r in run]),med([r[15] for r in run])])
    return result
sums=["模型","时段","开始 UTC","结束 UTC（不含）","仓位处理","启动时间数","每小时净收益中位数","每小时最低值","每小时最高值","同一起点每小时增益中位数","超过原仓位的启动时间数","最差回撤 %","净值耗尽次数","月初整点每小时","提高成本每小时","延迟一小时每小时","触及容量次数中位数","平均净敞口绝对值中位数","平均名义金额中位数"]

def evaluate(data):
    totals=[]
    raw=[]
    for window,subset in (("latest",range(57,60)),("2026",range(48,60)),("full",range(60)),("validation",range(36,60)),*((str(i+2022),range(i*12,i*12+12)) for i in range(4))):
        rows=simulate(data,subset,range(48),range(5),models,True)
        result=summary(rows,window)
        raw.extend(rows)
        totals.extend(result)
        write_csv(outdir/"sizing.csv",sums,totals)
        write_csv(outdir/"all.csv",columns,raw)
        print('finish',window,len(rows),*(round(v[6],4) for v in result),flush=True)
    assert len(raw)==4000
if __name__=="__main__":
    evaluate(list(months()))

