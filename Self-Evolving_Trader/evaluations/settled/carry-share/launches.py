from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import json
from sim.entry_windows import scan,summary
from sim.validate_accounts import periods,load_models
from sim.basket import timestamp,utc
from sim.rate_audit import write_csv
from study import E,S,OUT,POOL,CACHE,MARKS
from sim.group_ledger import read
START=timestamp("2022-01-01")
END=timestamp("2026-12-25")
HOURS=[*range(1,25),48,72,168]
def launch_one(plan):
    folder,name,hour=plan
    digests,models=load_models(folder,[name])
    observed=periods(POOL,CACHE,models,START,END,MARKS)
    dates,net,dd=scan(observed,models,hour,HOURS)
    assert dates[0]==START+hour*3600 and (np.diff(dates)==86400).all()
    print("launch",hour,name,len(dates),flush=True)
    return hour,name,digests[name],dates,net,dd

def combine(runs,key,hour,names,versions):
    data={name:(digest,dates,net,dd) for h,name,digest,dates,net,dd in runs if h==hour}
    assert set(data)==set(names)
    dates=data[names[0]][1]
    for name in names:
        digest,time,_,_=data[name]
        assert digest==versions[name] and np.array_equal(time,dates)
    net=np.concatenate([data[k][2] for k in names],axis=1)
    dd=np.concatenate([data[k][3] for k in names],axis=1)
    if hour==3:
        old=np.load(S/"entry-times/3/paths.npz")
        assert np.array_equal(old["time"],dates)
        for i,name in enumerate(old["groups"]):
            current=names.index(name)
            for j,duration in enumerate(old["hours"]):
                at=HOURS.index(duration)
                np.testing.assert_allclose(net[:,current,:,at],old["net"][:,i,:,j],rtol=1.e-9,atol=1.e-6,equal_nan=True)
    root=OUT/("fresh-"+key)
    root.mkdir(exist_ok=True)
    np.savez_compressed(root/"paths.npz",time=dates,net=net,drawdown=dd,groups=names,hours=HOURS,versions=json.dumps(versions),scenarios=["standard","stress","later"])
    rows=[]
    for start in ('2022-01-01','2025-01-01','2026-10-01'):
        rows.extend(summary(dates,net,dd,names,HOURS,timestamp(start),END))
    write_csv(root/"summary.csv",["账户","统计开始日 UTC","截止日 UTC（不含）","持有小时","起算次数","盈利次数","平均每小时净收益 USDT","每小时中位数","第10百分位","最差每小时","最佳每小时","高成本每小时","信号延迟一小时每小时","最差最大回撤 %","最佳窗口归零每小时"],rows)
    print("finish",key,len(dates),net.shape,len(rows))

def fresh():
    runs=[]
    groups=[]
    for name,hour in (("adaptive",4),("aligned",3)):
        path=E/"live"/name if hour==4 else E/"live"/name/"evidence/d26-03"
        manifest=read(path/"trial.json")
        versions=manifest["versions"]
        groups.append((name,hour,list(versions),versions))
        runs.extend((path,k,hour)for k in versions)
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context("spawn")) as pool:
        result=[]
        for task in pool.map(launch_one,runs):
            result.append(task)
            if len(result)==4:
                combine(result,*groups[0])
    combine(result,*groups[1])

if __name__=='__main__':
    fresh()

