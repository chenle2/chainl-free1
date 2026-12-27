from pathlib import Path
from dataclasses import dataclass
from copy import deepcopy
import json
import time
import numpy as np
from sim.basket import utc,timestamp
from sim.engine import ExecutionCosts
from sim.rate_audit import write_csv
from sim.net_rate import rate_summary
from sim.exposure_guard import limit_reversal
from sim.directional import hold
from sim.direction_model import rotate
from sim.market_recovery import reduce_shorts
from sim.validate_accounts import periods,load_models,execution,phases
from sim.signals import changes

E=Path("evaluations")
S=E/"settled"
OUT=S/"carry-share"
M=S/"minute-risk"
POOL={i:E/f"full/liquid-{i}" for i in range(2021,2026)}|{2026:E/"liquid"}
CACHE={2022:E/"winter-ml",2023:E/"prior-ml"}|{i:E/"rate-ml" for i in range(2024,2027)}
MARKS={timestamp(k[:10]):M for k in json.loads((M/"manifest.json").read_text())}
NAMES=("direction-first-selloff-momentum","direction-blend-volatility")
ARCHIVE=S/"library/historical"
DIGEST,DOC=load_models(E/"live/aligned/evidence/d26-03",NAMES)
EXPLORE=(0,1,2,3,4,5,27,51,74,99,121,143)
CONTROL="固定25%"
RULES=(CONTROL,"固定50%","固定75%","固定12.5%","固定0%", "72小时双向10基点","24小时双向10基点","168小时双向10基点","72小时高费加仓","72小时负费减仓","72小时线性调整","72小时相对资金费","72小时差额线性调整")
STD=ExecutionCosts(**DOC[NAMES[0]]['scenario']['costs'])
STRESS=ExecutionCosts(10.,3.,5.)
REF={}

def load_ref(name,path):
    if (name,path) not in REF:
        j=json.loads((ARCHIVE/path/(name+".json")).read_text())
        assert j['model']==DIGEST[name]
        REF[(name,path)]=j['metrics']
    return REF[(name,path)]

def timeline(start,end):
    return periods(POOL,CACHE,DOC,timestamp(start),timestamp(end),MARKS)

def first_plan(mo,name,phase,lag):
    m=mo.models[name]
    base={k:v for k,v in m.items() if k not in ("neutral","short_guard","selloff","direction","direction_score")}
    value,stride=execution(mo.view,mo.initial,phase,lag,base,None,mo.inputs,mo.previous[name],mo.alternative[name],None)
    assert stride==6
    return value

def blend(value,market,fraction):
    one = value*(1-fraction)
    two = market*fraction
    raw=one+two
    gross=(np.abs(one)+np.abs(two)).sum(axis=1,keepdims=True)
    total=np.abs(raw).sum(axis=1,keepdims=True)
    return np.clip(raw*gross/np.maximum(total,1.e-9),-.25,.25)

def finalize(panel,before,m,first,lag):
    limit=limit_reversal(panel,before,first,lag,m["short_guard"])
    trimmed=reduce_shorts(panel,limit,m["selloff"],first,lag) if "selloff" in m else limit
    raw=limit if m["direction"].get("before_selloff") else trimmed
    candidate,active,_=rotate(raw,m,first,lag)
    result=np.where(active[:,None],candidate,trimmed)
    assert np.max(abs(result).sum(axis=1))<=1.+1.e-9
    return result

def shares(primary,neutral,carry,first,lag,label):
    share=.25
    if label.startswith("固定"):
        return np.full((len(primary),1),float(label[2:-1])*.01)
    horizon=int(label.split("小时")[0])
    scope=carry[horizon]
    unit=neutral-primary if '相对' in label or '差额' in label else neutral
    advantage=hold(-np.sum(unit*scope,axis=1,keepdims=True),first,lag,48)
    if '线性' in label:
        direction=np.clip(advantage/10.,-1.,1.)
    else:
        direction=(advantage>=10.).astype(float)-(advantage<=-10.).astype(float)
        if '高费' in label:
            direction=np.maximum(direction,0.)
        if '负费' in label:
            direction=np.minimum(direction,0.)
    return share*(1.+direction)

def funding_bps(panel):
    paid=(panel.funding/panel.open).cumsum(axis=0)
    return {h:changes(paid,h)*1.e4*24./h for h in (24,72,168)}

def score(mo,name,phase,lag,funding,rules,verify):
    first=mo.initial+phase
    m=mo.models[name]
    p=mo.view.panel
    primary=first_plan(mo,name,phase,lag)
    ner=hold(mo.neutral[name],first,lag,m['neutral']['stride'])
    for label in rules:
        fraction=shares(primary,ner,funding,first,lag,label)
        values=finalize(p,blend(primary,ner,fraction),m,first,lag)
        if label==CONTROL and verify:
            ref,cadence=mo.plan(name,phase,lag)
            assert cadence==6 and np.max(abs(ref-values))<1.e-10
        ix=slice(first-1-lag,len(values)-1-lag,48)
        levels=fraction[ix]
        counts=np.array([len(levels),sum((levels>.250001).ravel()),sum((levels<.249999).ravel()),levels.sum()])
        yield label,values,counts

class PathResult:
    def __init__(self):
        self.pnl=[]
        self.fills=0
        self.capital=10000.
        self.impact=0.
        self.charges=0.
        self.paid=0.
        self.volume=0.
        self.calls=np.zeros(4)
        self.failure=None
    def step(self,mo,name,phase,lag,prices,targets,counts):
        if self.failure:
            self.pnl.append(np.zeros((mo.end-mo.start)//3600))
            return
        path,res,lower,cut=mo.settle(name,phase,lag,prices,self.capital,(targets,6))
        if cut<len(path):
            self.failure=utc(mo.start+cut*3600)
        self.pnl.append(path)
        self.capital=max(0.,self.capital+float(path.sum()))
        self.impact+=res[5]
        self.charges+=res[2]
        self.paid+=res[3]
        self.volume+=res[7]
        self.fills+=res[4]
        self.calls+=counts
    def metrics(self):
        seq=np.concatenate(self.pnl)
        r=rate_summary(seq,10000.)
        denominator=r['hours']
        assert abs(10000.+r['net']-self.capital)<1.e-5
        days=seq.reshape(-1,24).sum(1)
        return [denominator,r["usdt_per_hour"],r["max_dd_pct"],(seq.sum()-np.max(days))/denominator,(seq.sum()-np.sum(np.sort(days)[-3:]))/denominator,self.impact,self.charges,self.paid,self.volume/denominator,self.fills,self.failure,int(self.calls[0]),int(self.calls[1]),int(self.calls[2]),self.calls[3]/max(1,self.calls[0])]


def plans(phases,extra):
    for phase in phases:
        yield str(phase),phase,1,STD
    if extra:
        yield "stress",0,1,STRESS
        yield "later",0,2,STD

def collect(start,end,windows,phases,rules,names,extra,producer):
    records={}
    for mo in timeline(start,end):
        included=[f for f,l,r in windows if l<=mo.start and mo.end<=r]
        data=funding_bps(mo.view.panel)
        for name in names:
            for tag,phase,lag,fee in plans(phases,extra):
                for label,values,counts in producer(mo,name,phase,lag,data,rules,True):
                    for band in included:
                        key=(band,name,tag,label)
                        if key not in records:
                            records[key]=PathResult()
                        records[key].step(mo,name,phase,lag,fee,values,counts)
        print("month",utc(mo.start),len(records),flush=True)
    results=[]
    for (band,name,tag,label),state in records.items():
        row=state.metrics()
        if label==CONTROL and band in ("2022","2023","2024","2025","2026","full","latest","validation"):
            ref=load_ref(name,band)[tag]
            assert abs(row[1]-ref["usdt_per_hour"])<1.e-7,(band,name,label,tag,row[1],ref["usdt_per_hour"])
            assert abs(row[2]-ref["max_dd_pct"])<1.e-5
        bounds=next((l,r) for f,l,r in windows if band==f)
        assert row[0]==(bounds[1]-bounds[0])//3600
        results.append([name,band,utc(bounds[0]),utc(bounds[1]),tag,label,*row])
    return results

DETAIL=["原始模型","时段","起始 UTC","截止 UTC（不含）","启动小时或情景","处理方式","自然小时","每小时净收益 USDT","最大回撤 %","剔除最佳日每小时","剔除三个最佳日每小时","调仓名义额","交易成本","资金费净支出","平均名义持仓","成交次数","净值耗尽时间","调仓期数","上调期数","下调期数","平均多空占比"]
SUMMARY=["原始模型","时段","起始 UTC","截止 UTC（不含）","处理方式","时点个数","每小时中位数","配对每小时增益中位数","高于原策略的时点数","最低每小时","最大回撤 %","净值耗尽时点数","剔除最佳日每小时中位数","剔除三个最佳日每小时中位数","平均名义持仓中位数","月初启动每小时","提高成本每小时","延迟信号一小时每小时","月初启动上调期数","月初启动下调期数","月初启动平均多空占比"]
def aggregate(records):
    table={}
    for row in records:
        table.setdefault((row[0],row[1]),{}).setdefault(row[5],{})[row[4]]=row
    out=[]
    for key,arms in table.items():
        ref=arms[CONTROL]
        for label,rows in arms.items():
            normal=[row for tag,row in rows.items() if tag.isdigit()]
            get=lambda j:[r[j] for r in normal]
            med=np.median
            differences=[r[7]-ref[r[4]][7] for r in normal]
            out.append([*key,*rows["0"][2:4],label,len(normal),med(get(7)),med(differences),sum(d>1.e-8 for d in differences),min(get(7)),max(get(8)),sum(1 for d in get(16) if d),med(get(9)),med(get(10)),med(get(14)),rows["0"][7],rows["stress"][7] if "stress" in rows else None,rows["later"][7] if "later" in rows else None,*rows["0"][18:21]])
    return out
def write(tag,results):
    agg=aggregate(results)
    write_csv(OUT/(tag+"-detail.csv"),DETAIL,results)
    write_csv(OUT/(tag+".csv"),SUMMARY,agg)
    for k in dict.fromkeys((r[0],r[1]) for r in agg):
        top=sorted([r for r in agg if (r[0],r[1])==k],key=lambda row:-row[6])[:3]
        print('finish',k[0][-10:],k[1],[(r[4],round(r[6],3),r[8]) for r in top])
def annual(y):
    return str(y),timestamp(str(y)+"-01-01"),timestamp(str(y+1)+"-01-01" if y<2026 else "2026-12-25")
DESIGN=[("2022-24",timestamp("2022-01-01"),timestamp("2025-01-01"))]+[annual(i) for i in (2022,2023,2024)]
COMPARE=[("validation",timestamp("2025-01-01"),timestamp("2026-12-25")),annual(2025),annual(2026),("latest",timestamp("2026-10-01"),timestamp("2026-12-25"))]
if __name__=="__main__":
    write("design",collect('2022-01-01','2025-01-01',DESIGN,EXPLORE,RULES,NAMES,True,score))

