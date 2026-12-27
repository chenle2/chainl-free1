from study import *
from execution import load_books
from sim.execution_replay import account
from sim.execution_prices import Pricing
from sim.predicted import forecasts
from sim.ridge_signal import prepare
from sim.group_ledger import read
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import csv

CATEGORIES={"原选币":"adaptive-6h-","72小时跟随多空":"relative-adaptive-6h-","72小时择优":"choice-adaptive-6h-"}
def run(inputs):
    family,term,limit=inputs
    reference=list(csv.reader((OUT/"execution"/f"relative{limit}.csv").open(encoding='utf-8-sig')))[1:]
    jobs=[v for v in reference if v[0].endswith(term)and family==v[1]]
    assert len(jobs)==6
    x=load_books(limit)
    memo={}
    def predictors(key,panel,start):
        if key not in memo:memo[key]=prepare(panel,forecasts(CACHE[int(key[:4])],key,panel,start))
        return memo[key]
    cases=[]
    for r in jobs:
        _,name,method,capital,lo,hi=r[:6]
        n=CATEGORIES[method]+name
        file=OUT/("new-models" if method=="原选币" else "relative-models")/n/"model.json"
        model=read(file)
        model["reinvest"]=capital=="复投"
        prices=Pricing(x,model['scenario']['costs'],0,20.)
        excluded=[timestamp("2026-12-04")]if term=='idle' else []
        _,m=account(POOL,model,(timestamp(lo),timestamp(hi)),predictors,prices,(),excluded)
        fields=("hours","usdt_per_hour","net","max_dd_pct","fees","funding","average_nominal","fills")
        data=[m[k]for k in fields]
        difference=m["usdt_per_hour"]-float(r[7])
        cases.append([n,term,capital,limit,*data,len(prices.missing),float(r[7]),difference])
        if abs(difference)>1.e-7 or m['fills']!=int(r[13]):
            print("inconsistent",n,term,capital,limit,difference,m['fills'],r[13],flush=True)
    print("executed",family,term,limit,flush=True)
    return cases
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=12,mp_context=get_context("spawn"))as pool:
        results=sum(pool.map(run,[(n,t,limit)for n in NAMES for limit in (300,900)for t in ("year","quarter","idle")]),[])
    write_csv(OUT/"validated-price.csv",["模型","时期","资金","等待上限秒","自然小时","每小时净收益","累积净收益","最大回撤 %","交易费用","资金费","平均仓位","成交数","估算数","独立模型每小时净收益","实现差值"],results)
    print("finish",len(results),sum(int(v[11])for v in results),max(abs(v[-1])for v in results))

