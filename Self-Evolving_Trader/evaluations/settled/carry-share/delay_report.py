from pathlib import Path
import numpy as np
import csv
from sim.rate_audit import write_csv
base=Path("evaluations/settled/carry-share")
old=list(csv.reader((base/"matched-pricing.csv").open(encoding="utf-8-sig")))[1:]
reference={(r[2],r[6]):float(r[8]) for r in old if r[3]=='2026-10-01'and r[7]=='否'}
src=base/"execution/execution-delay"
meta=list(csv.reader(src.with_suffix(".csv").open(encoding="utf-8-sig")))[1:]
data={(r[0],r[1],int(r[2])):r for r in meta}
assert len(data)==48 and sum(int(v[11])for v in meta)==0
intervals=[0,60,180]
profiles={"":"固定25%","adaptive-":"动态48小时","adaptive-6h-":"动态6小时分批","adaptive-12h-":"动态12小时分批"}
random=np.random.default_rng(12252026)
starts=random.integers(0,85,size=(20000,13))
index=((starts[:,:,None]+np.arange(7))%85).reshape(len(starts),-1)[:,:85]
comparisons=[]
with np.load(src.with_suffix(".npz"),allow_pickle=False)as evidence:
    for mode in ("复投","固定"):
        for name in ("direction-first-selloff-momentum","direction-blend-volatility"):
            for prefix,label in profiles.items():
                rates=[]
                group=prefix+name
                who="动量"if name.endswith("momentum")else"波动率"
                for lag in intervals:
                    row=data[group,mode,lag]
                    daily=evidence[f"{group}:{int(mode=='复投')}:{lag}"]
                    rates.append(float(row[4]))
                    assert int(row[3])==2040 and len(daily)==85 and abs(daily.sum()-float(row[5]))<1.e-6
                    assert abs(float(row[4])*2040-float(row[5]))<1.e-6
                    if lag==0:assert abs(reference[group,mode]-float(row[4]))<1.e-6
                    peer=evidence[f"{name}:{int(mode=='复投')}:{lag}"]
                    diff=(daily-peer)/24
                    draw=diff[index].mean(1)
                    percentiles=np.quantile(draw,[.025,.975])
                    comparisons.append([mode,who,label,group,lag,row[4],diff.mean(),np.median(diff),sum(diff>1e-9),np.min((diff.sum()-diff)/84),*percentiles,float(row[6]),int(row[10]),float(row[7])/2040,float(row[8])/2040,float(row[9]),row[17],row[16]])
                print(mode,who,label,*np.round(rates,4))
write_csv(base/"execution-delay.csv",["资金配置","选币依据","定仓方式","标识","请求延迟秒","每小时净收益 USDT","较同延迟固定占比增益","每日每小时增益中位数","增益为正天数","去掉任一天的最小增益","按七日区块重采样的增益2.5%分位","按七日区块重采样的增益97.5%分位","最大回撤 %","成交笔数","每小时交易成本","每小时资金费支出","平均持仓额","距整点成交等待秒数95%分位","距整点成交等待秒数最大值"],comparisons)
