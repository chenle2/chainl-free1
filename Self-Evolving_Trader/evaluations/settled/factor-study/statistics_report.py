from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from math import factorial

import numpy as np
from rolling import FLAGS, MASKS, ROOT, name
from sim.rate_audit import write_csv

MODELS={"direction-first-selloff-momentum":"动量","direction-blend-volatility":"波动率","ridge-short":"岭回归空头"}
FACTORS={"F":"主动买卖失衡","I":"未平仓量","B":"合约相对指数溢价","A":"账户多空比"}
STATS=["模型","时段","仓位上限","因子组合","起点数","每小时净收益中位数","同起点每小时增益中位数","增益为正的起点数",
       "最差每小时","最差最大回撤 %","中位最大回撤 %","均值每小时","每小时增益均值","提高成本整点增益",
       "延迟一小时整点增益","最佳三日归零每小时中位数","净值耗尽起点数","每小时交易成本中位数","每小时资金费净支出中位数",
       "平均持仓变化次数","整点每小时","整点回撤 %","每小时平均交易成本增量"]
FIELDS=["模型","时段","仓位上限","交易因素","样本天数","单独加入每小时增益均值","单独加入每小时增益中位数",
        "完整模型移除后损失的每小时净收益","平均边际贡献 USDT每小时","按7天区块重采样下限","按7天区块重采样上限",
        "正增益起点数","参考起点数","其中新增交易成本 USDT每小时","其中新增资金费净支出 USDT每小时",
        "参考每小时净收益均值","全部加入每小时净收益均值","单独加入每小时增益下限","单独加入每小时增益上限"]


def coefficients():
    result=np.zeros((4,16))
    for k in range(4):
        for i in range(16):
            if i & 1<<k: continue
            size=i.bit_count()
            value=factorial(size)*factorial(3-size)/factorial(4)
            result[k,i]-=value
            result[k,i|1<<k]+=value
    return result


def resamples(n, repeat, span):
    rng=np.random.default_rng(4405+n)
    starts=rng.integers(0,n,(repeat,(n+span-1)//span))
    indices=((starts[:,:,None]+np.arange(span))%n).reshape(repeat,-1)[:,:n]
    return np.vstack([np.bincount(row,minlength=n) for row in indices])/n


def read_table(path):
    table=defaultdict(lambda:defaultdict(dict))
    with (path/"accounts.csv").open(encoding="utf-8-sig")as stream:
        for row in list(csv.reader(stream))[1:]:
            series=table[tuple(row[:3])][row[4]]
            if row[3] in series:
                raise ValueError("同一情景重复出现")
            series[row[3]]=np.asarray([*row[5:15],int(bool(row[15])),*row[16:]],dtype=float)
    return table


def daily_returns(path):
    days=defaultdict(dict)
    for file in sorted(path.glob("daily-*.npz")):
        with np.load(file,allow_pickle=False)as data:
            for key in data.files:
                family,year,cap,phase,tag=key.split("|")
                ref=days[family,year,cap,tag]
                if int(phase) in ref:
                    raise ValueError("每日收益路径重复")
                ref[int(phase)]=data[key]/24.
    return days


def summarize(path,required,attribution):
    table=read_table(path)
    daily=daily_returns(path) if attribution else {}
    overview=[]
    analysis=[]
    draws={}
    for (family,year,cap),data in sorted(table.items()):
        header=[MODELS[family],year,cap]
        original=data["core"]
        phases=sorted((int(k)for k in original if k.isdigit()))
        if len(phases)!=required:
            raise ValueError("调仓起点缺失")
        base=np.stack([original[str(i)] for i in phases])
        means=[]
        returns=[]
        for mask in MASKS:
            key=name(mask)
            if key not in data:continue
            scenarios=data[key]
            if scenarios.keys()!=original.keys():
                raise ValueError("起点未匹配")
            values=np.stack([scenarios[str(i)]for i in phases])
            if not np.array_equal(values[:,0],base[:,0]):
                raise ValueError("对照时长不等")
            dif=values[:,1]-base[:,1]
            rate=values[:,1]
            row=[*header,key,len(phases),np.median(rate),np.median(dif),int(np.sum(dif>1.e-8)),
                 rate.min(),values[:,2].max(),np.median(values[:,2]),rate.mean(),dif.mean(),
                 *[scenarios[t][1]-original[t][1]for t in ("stress","later")],np.median(values[:,4]),
                 int(values[:,10].sum()),np.median(values[:,6]/values[:,0]),np.median(values[:,7]/values[:,0]),
                 np.mean(values[:,13]),values[0,1],values[0,2],np.mean((values[:,6]-base[:,6])/values[:,0])]
            overview.append(row)
            if not attribution or mask<0 or year=="continuous":continue
            baseline=year if year!="latest"else "2026"
            pages=daily[family,baseline,cap,key]
            r=np.stack([pages[k]for k in phases])
            if year=="latest":
                if len(r[0])!=358:raise ValueError("年度数据结束时点异常")
                r=r[:,-85:]
            if year!="latest":
                np.testing.assert_allclose(r.mean(1),rate,atol=1.e-8)
            means.append(values)
            returns.append(r.mean(0))
        if len(returns)!=16 or year in ("continuous","latest"):continue
        values=np.stack(means,axis=0)
        cash=np.stack(returns)
        duration=cash.shape[1]
        if duration not in draws:draws[duration]=resamples(duration,4000,7)
        marginals=coefficients()@cash
        np.testing.assert_allclose(marginals.sum(0),cash[-1]-cash[0],atol=1.e-8)
        for i,flag in enumerate(FLAGS):
            score=marginals[i]
            addition=values[1<<i,:,1]-base[:,1]
            single=cash[1<<i]-cash[0]
            np.testing.assert_allclose(np.mean(single),np.mean(addition),atol=1.e-9)
            omitted=np.mean(values[-1,:,1]-values[15-(1<<i),:,1])
            costs=(values[1<<i,:,6:8]-base[:,6:8])/base[:,0:1]
            bounds=np.quantile(draws[duration]@score,[.025,.975])
            individual=np.quantile(draws[duration]@single,[.025,.975])
            analysis.append([*header,FACTORS[flag],duration,np.mean(addition),np.median(addition),omitted,
                             np.mean(score),*bounds,int((addition>1.e-8).sum()),len(addition),
                             *np.mean(costs,axis=0),np.mean(cash[0]),np.mean(cash[-1]),*individual])
    write_csv(path/"summary.csv",STATS,overview)
    if analysis:write_csv(path/"marginals.csv",FIELDS,analysis)
    print("reports",len(overview),len(analysis),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--count",type=int,default=144)
    parser.add_argument("--attribute",action="store_true")
    args=parser.parse_args()
    summarize(ROOT/args.path,args.count,args.attribute)
