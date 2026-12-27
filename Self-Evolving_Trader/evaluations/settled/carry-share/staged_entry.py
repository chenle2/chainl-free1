from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from sim.entry_windows import schedules
from sim.validate_accounts import periods,load_models
from sim.group_ledger import read
from study import *
import csv
START=timestamp("2022-01-01")
END=timestamp("2026-12-25")
WINDOW=np.asarray([1,6,12,21,24,48,72,168])
STEPS=(1,2,3,4)
def targets_at(orders,anchor,lag,step,n):
    if n==1:return orders
    targets=orders.copy()
    for j in range(n-1):
        idx=anchor+j*step-1-lag
        if idx>=len(targets):break
        targets[idx]*=(j+1)/n
    return targets

def one(name):
    folder=E/"live/staggered"
    meta=read(folder/"trial.json")
    digest,m=load_models(folder,[name])
    assert digest[name]==meta["versions"][name]
    data=np.load(OUT/"fresh-staggered/paths.npz")
    pos=list(data["groups"]).index(name)
    indices=[list(data["hours"]).index(k)for k in WINDOW]
    observed=data["net"][:,pos][:,:,indices]
    market=periods(POOL,CACHE,m,START,END,MARKS)
    samples=[]
    starts=[]
    for mo,later in schedules(market):
        next_plans={}
        for t in range(mo.start+5*3600,mo.end,86400):
            off=(t-mo.start)//3600
            anchor=mo.initial+off
            plans={lag:mo.plan(name,off,lag)for lag in (1,2)}
            records=np.full((len(STEPS),3,len(WINDOW),2),np.nan)
            for k,(lag,cost)in enumerate(((1,STD),(1,STRESS),(2,STD))):
                forecasts,stride=plans[lag]
                assert stride==6
                for j,n in enumerate(STEPS):
                    target=targets_at(forecasts,anchor,lag,stride,n)
                    p=mo.settle(name,off,lag,cost,10000.,(target,stride))[0][off:off+168]
                    remain=168-len(p)
                    if remain>0 and later is not None:
                        if lag not in next_plans:next_plans[lag]=later.plan(name,0,lag)
                        capital=1.e4+float(p.sum())
                        tail=later.settle(name,0,lag,cost,capital,next_plans[lag])[0][:remain] if capital>1.e-7 else np.zeros(remain)
                        p=np.r_[p,tail]
                    sel=WINDOW<=len(p)
                    equity=1.e4+p.cumsum()
                    peak=np.maximum.accumulate(np.maximum(equity,1.e4))
                    dd=np.maximum.accumulate(100*(1-equity/peak))
                    records[j,k,sel,0]=equity[WINDOW[sel]-1]-1.e4
                    records[j,k,sel,1]=dd[WINDOW[sel]-1]
            samples.append(records)
            starts.append(t)
    samples=np.asarray(samples)
    np.testing.assert_array_equal(starts,data["time"])
    np.testing.assert_allclose(observed,samples[:,0,:,:,0],rtol=1.e-8,atol=1.e-6,equal_nan=True)
    print("validated",name,len(starts),flush=True)
    return np.asarray(starts),name,samples
def main():
    names=list(read(E/"live/staggered/trial.json")["versions"])
    results=[]
    detail={}
    with ProcessPoolExecutor(max_workers=8,mp_context=get_context("spawn")) as pool:
        for dates,name,x in pool.map(one,names):
            detail[name]=x
            for begin in ("2022-01-01","2025-01-01","2026-10-01"):
                for k,h in enumerate(WINDOW):
                    mask=(dates>=timestamp(begin))&(dates+h*3600<=END)
                    pieces=x[mask,:,:,k,:]
                    assert np.isfinite(pieces).all()
                    for j,batches in enumerate(STEPS):
                        y=pieces[:,j,0,0]/h
                        diff=y-pieces[:,0,0,0]/h
                        losses=pieces[:,j,0,1]
                        results.append([name,begin,h,batches,len(y),y.mean(),np.median(y),diff.mean(),np.median(diff),sum(diff>1e-8),np.quantile(y,.10),min(y),np.mean(losses),np.max(losses),np.mean(pieces[:,j,1,0])/h,np.mean(pieces[:,j,2,0])/h,np.sum(y>1e-10)])
    np.savez_compressed(OUT/'entry-history.npz',timestamps=dates,periods=WINDOW,steps=STEPS,**detail)
    write_csv(OUT/'entry-split.csv',["账户","统计启动日 UTC","自然小时","初次建仓批次","完整起点数","每小时净收益均值","每小时净收益中位数","较一次建仓每小时平均增益","较一次建仓增益中位数","更优起点数","第10百分位","最差每小时","平均最大回撤 %","最差回撤 %","提高交易成本后均值","信号延后一小时后均值","净收益为正起点数"],results)
    print("finish",len(results),len(dates),len(detail))
if __name__=="__main__":main()
