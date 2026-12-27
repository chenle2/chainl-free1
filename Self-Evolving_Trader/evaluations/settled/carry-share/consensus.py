from collections import defaultdict
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import csv
import sys
from study import *
from sim.adaptive import normalized
from sim.net_rate import factors,weights
from sim.neutral_share import configure

REFERENCE="原选币"
RULES_CONSENSUS=(REFERENCE,"两种仓位各半","双方均入选","综合得分","平均名次","较差名次")
WINDOWS=[("full",timestamp("2022-01-01"),timestamp("2026-12-25"))]+DESIGN+COMPARE
class Compare:
    def __init__(self):
        self.month=None
    def setups(self,mo):
        a,b=[mo.alternative[k]for k in NAMES]
        features=factors(mo.view.panel)
        skew=normalized(features["skew",672])
        trend=normalized(features["momentum_carry",336])
        risk=normalized(features["risk",336])
        component_a=skew+.5*trend
        component_b=skew+.5*risk
        assert np.array_equal(a,weights(component_a,1,"short",4))
        assert np.array_equal(b,weights(component_b,1,"short",4))
        ranks=[x.argsort(axis=1,kind="stable").argsort(axis=1,kind="stable")for x in (component_a,component_b)]
        vote=ranks[0]+ranks[1]
        tie=normalized(component_a+component_b)
        self.alternatives={"两种仓位各半":.5*(a+b),"双方均入选":np.maximum(a,b),
                  "综合得分":weights((component_a+component_b)/2,1,"short",4),
                  "平均名次":weights(vote+.0001*tie,1,"short",4),
                  "较差名次":weights(np.maximum(*ranks)+.01*vote+.0001*tie,1,"short",4)}
        self.models={k:configure(v,dict(hours=168,clip=.2,cost_bps=20.,sensitivity=.02,spacing=6))for k,v in mo.models.items()}
        self.month=mo.start
    def __call__(self,mo,name,phase,lag,funding,rules,verify):
        if self.month!=mo.start:self.setups(mo)
        for label in rules:
            hedge=mo.alternative[name] if label==REFERENCE else self.alternatives[label]
            w,stride=execution(mo.view,mo.initial,phase,lag,self.models[name],None,mo.inputs,mo.previous[name],hedge,mo.neutral[name])
            assert stride==6 and np.isfinite(w).all()and np.max(np.abs(w).sum(1))<=1+1.e-9
            yield label,w,np.zeros(4)
def subset(args):
    group,n=args
    return collect('2022-01-01','2026-12-25',WINDOWS,tuple(range(group,144,n)),RULES_CONSENSUS,NAMES,group==0,Compare())
def evaluate(workers):
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        rows=sum(pool.map(subset,[(i,workers)for i in range(workers)]),[])
    prior=list(csv.reader((OUT/"phase-shares-detail.csv").open(encoding='utf-8-sig')))[1:]
    known={(r[0],r[1],r[4]):r for r in prior if r[5]=="6-动态-历史"}
    assert len(rows)==len(known)*len(RULES_CONSENSUS)
    groups=defaultdict(dict)
    for r in rows:
        name,term,_,_,anchor,rule=r[:6]
        if rule==REFERENCE:
            earlier=known[name,term,anchor]
            for field in (7,8,14):
                assert np.isclose(float(earlier[field]),r[field],rtol=1.e-8,atol=1.e-6),(name,term,anchor,earlier[field],r[field])
        groups[name,term,rule][anchor]=r
    result=[]
    for (name,term,rule),detail in sorted(groups.items()):
        base=groups[name,term,REFERENCE]
        records=[detail[str(i)]for i in range(144)]
        med=np.median
        x=np.array([v[7]for v in records])
        diff=np.array([v[7]-base[v[4]][7]for v in records])
        fields=[name,term,rule,med(x),med(diff),sum(diff>1.e-8),min(x),max(v[8]for v in records),sum(bool(v[16])for v in records),med([v[10] for v in records]),med([v[14] for v in records]),detail["stress"][7],detail["later"][7],detail["0"][7],med([v[12]/v[6]for v in records])]
        result.append(fields)
    write_csv(OUT/"consensus-detail.csv",DETAIL[:17],[v[:17]for v in rows])
    write_csv(OUT/"consensus.csv",["基础模型","时段","下跌阶段选币方式","每小时净收益中位数","每小时配对增益中位数","高于原方案启动数","最差每小时","最差最大回撤 %","净值耗尽启动数","最佳三日按零计每小时中位数","平均名义持仓中位数","成本提高后整点启动每小时","信号延后一小时每小时","整点启动每小时","交易成本每小时中位数"],result)
    print("finish",len(rows),len(result),flush=True)
if __name__=="__main__":evaluate(int(sys.argv[1]))

