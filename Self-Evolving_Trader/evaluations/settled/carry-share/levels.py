from sim.group_ledger import read
from sim.live_table import write
from sim.basket import timestamp,utc
from pathlib import Path
import json
import numpy as np

def rates(name):
    src=Path("evaluations/live")/name
    trial=read(src/"status.json")
    k=trial["hours"]
    if k==0:return
    path=Path("evaluations/settled/carry-share")/("fresh-"+name)/"paths.npz"
    with np.load(path,allow_pickle=False) as f:
        times=f["time"]
        pos=list(f["hours"]).index(k)
        names=list(f["groups"])
        pnl=f["net"][:,:,:,pos]
        loss=f["drawdown"][:,:,pos]
        versions=json.loads(str(f["versions"]))
    assert all(times%86400==trial["first"]%86400)
    firsts=["2022-01-01","2025-01-01","2026-10-01"]
    records=[]
    lookup={q["group"]:q for q in trial["rows"]}
    upper=timestamp('2026-12-25')
    assert set(names)==set(lookup)
    for q in trial["rows"]:
        group=q["group"]
        j=names.index(group)
        assert versions[group]==q["model"]
        for begin in firsts:
            rows=(times>=timestamp(begin)) & (times+3600*k<=upper)
            values=pnl[rows,j,:]/k
            assert np.isfinite(values).all() and len(values)>0
            d=values[:,0]
            paired=None
            gain=None
            if group.startswith("adaptive-"):
                base=next(group[len(k):]for k in ("adaptive-6h-","adaptive-12h-","adaptive-")if group.startswith(k))
                pi=names.index(base)
                paired=float((d-pnl[rows,pi,0]/k).mean())
                gain=q["rate"]-lookup[base]["rate"]
            records.append([group,utc(trial["first"]),utc(trial["through"]),k,begin,len(values),q["rate"],np.mean(d),np.median(d),np.mean(d<q["rate"])*100,np.mean(d>0)*100,np.quantile(d,.1),np.quantile(d,.9),np.mean(values[:,1]),np.mean(values[:,2]),np.max(loss[rows,j]),paired,gain])
    write(src/"percentiles.csv",["账户","模拟开始 UTC","模拟结束 UTC（不含）","持有小时","历史比较开始日 UTC","历史启动次数","实时模拟每小时净收益","历史每小时均值","历史每小时中位数","实时模拟超过历史启动日比例 %","历史盈利比例 %","历史第10百分位","历史第90百分位","提高成本后均值","信号延后一小时均值","历史最差回撤 %","历史平均较固定占比增益","实时较固定占比增益"],records)
    print(name,k,records[0][0],*[round(v,3) for v in records[2][6:11]])

