from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from sim.rate_audit import write_csv
from statistics_report import resamples

P=Path("evaluations/settled/factor-study")
CAPS=("固定","复投")
MODELS=["adaptive-6h-direction-first-selloff-momentum","relative-adaptive-6h-direction-first-selloff-momentum"]


def frame(kind):
    with (P/("entry-"+kind+".csv")).open(encoding="utf-8-sig")as f:rows=list(csv.reader(f))[1:]
    data={tuple(row[:5]):np.asarray(row[5:15],float)for row in rows}
    assert len(data)==len(rows) and not any(r[15] for r in rows)
    return data


def intervals():
    records=frame("rolling")
    lines=[]
    for family in MODELS:
        label="分批动量"if family==MODELS[0]else"动量与相对收益调仓"
        for cap in CAPS:
            for n in [1,3,6,12]:
                periods=sorted(set(k[1]for k in records if k[1].startswith(str(n)+"m-")))
                def data(name,scenario):
                    return np.stack([records[name,k,cap,"0",scenario]for k in periods])
                def rate(x):
                    return np.average(x[:,1],weights=x[:,0])
                first=data(family,"常规")
                current=data("confirm-"+family,"常规")
                diff=current[:,1]-first[:,1]
                assert len(periods)==60-n
                effects=[]
                for case in ("高成本","延迟"):
                    a,b=data(family,case),data("confirm-"+family,case)
                    effects.extend((rate(a),rate(b),np.median(b[:,1]-a[:,1])))
                lines.append([label,n,cap,len(diff),int(sum(diff>1.e-8)),int(sum(abs(diff)<=1.e-8)),int(sum(diff< -1.e-8)),
                     rate(first),rate(current),rate(current)-rate(first),np.median(diff),np.quantile(diff,.1),
                     np.median(first[:,2]),np.median(current[:,2]),first[:,2].max(),current[:,2].max(),
                     np.sum(first[:,1]>0),np.sum(current[:,1]>0),*effects])
    write_csv(P/"entry-rolling-summary.csv",["组合","持有月数","仓位","起点总数","复核增加收益数","持平数","降低收益数","原规则每小时",
        "复核每小时","时长加权增量","配对增量中位数","第10百分位增量","原规则回撤中位数 %","复核回撤中位数 %","原规则最差回撤 %",
        "复核最差回撤 %","原规则盈利数","复核盈利数","提高成本原规则每小时","提高成本复核每小时","提高成本增量中位数",
        "信号延迟原规则每小时","信号延迟复核每小时","信号延迟增量中位数"],lines)
    return lines


def day_table():
    data=defaultdict(dict)
    for path in sorted(P.glob("entry-days-*.npz")):
        with np.load(path,allow_pickle=False)as src:
            for name in src.files:
                model,span,cap,phase,case=name.split("|")
                ref=data[model,span,cap]
                assert int(phase) not in ref and case=="常规"
                ref[int(phase)]=src[name]
    return {k:np.stack([points[t]for t in range(144)])for k,points in data.items()}


def epochs():
    data=frame("annual")
    daily=day_table()
    rows=[]
    days=[]
    simulations={}
    for family in MODELS:
        label="分批动量"if family==MODELS[0]else"动量与相对收益调仓"
        for cap in CAPS:
            for year in ["2022","2023","2024","2025","2026","latest","all"]:
                def values(key):
                    return np.stack([data[key,year,cap,str(i),"常规"]for i in range(144)])
                a,b=values(family),values("confirm-"+family)
                delta=b[:,1]-a[:,1]
                stress=[]
                for trigger in ("高成本","延迟"):
                    stress.append(data["confirm-"+family,year,cap,"0",trigger][1]-data[family,year,cap,"0",trigger][1])
                amount=b[:,0]
                costs=(b[:,6]-a[:,6])/amount
                carry=(b[:,7]-a[:,7])/amount
                gross=delta+costs+carry
                risk=np.quantile(delta,(.1,.9))
                rows.append([label,year,cap,144,int(sum(delta>1.e-8)),int(sum(abs(delta)<=1.e-8)),int(sum(delta< -1.e-8)),
                  np.median(a[:,1]),np.median(b[:,1]),np.median(delta),delta.mean(),*risk,np.median(b[:,4]-a[:,4]),
                  np.median(a[:,2]),np.median(b[:,2]),max(a[:,2]),max(b[:,2]),gross.mean(),costs.mean(),carry.mean(),*stress])
                if year in ("all","latest"):continue
                da=daily[family,year,cap]
                db=daily["confirm-"+family,year,cap]
                spread=(db-da)/24.
                np.testing.assert_allclose(spread.mean(1),delta,atol=1.e-8)
                mean=spread.mean(0)
                n=len(mean)
                samples=[]
                for span in (7,28):
                    if (n,span) not in simulations:
                        simulations[n,span]=resamples(n,5000,span)
                    draws=simulations[n,span]@mean
                    samples.extend(np.quantile(draws,[.025,.975]).tolist())
                ranked=np.argsort(mean)[::-1]
                strongest=np.datetime64(year+"-01-01")+np.timedelta64(int(ranked[0]),'D')
                days.append([label,year,cap,n,mean.mean(),*samples,int(sum(mean>1.e-8)),int(sum(mean< -1.e-8)),
                         str(strongest),float(mean.max())*24,mean[ranked[1:]].sum()/n,mean[ranked[3:]].sum()/n,
                         mean[ranked[7:]].sum()/n,mean.min()*24])
    write_csv(P/"entry-annual-summary.csv",["组合","时段","仓位","起点总数","复核增加收益数","持平数","减少收益数",
          "原规则每小时中位数","复核每小时中位数","配对每小时增量中位数","配对增量均值","增量第10百分位","增量第90百分位",
          "各方案最佳三日均按零计算后增量中位数","原规则最大回撤中位数 %","复核回撤中位数 %","原规则最差回撤 %","复核最差回撤 %",
          "每小时交易前毛收益增量","每小时交易成本增量","每小时资金费净支出增量","提高成本整点启动增量","延迟一小时整点启动增量"],rows)
    write_csv(P/"entry-day-effects.csv",["组合","时段","仓位","天数","每小时增量均值","7天区块重采样下限","7天区块重采样上限",
          "28天区块重采样下限","28天区块重采样上限","平均增量正天数","平均增量负天数","增量最高日期","最高日增量",
          "增益最高一天归零后每小时增量","最高三天归零后每小时增量","最高七天归零后每小时增量","最差日增量"],days)
    return len(rows),len(days)


if __name__=="__main__":
    print("entry",len(intervals()),epochs())
