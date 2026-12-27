from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import csv, json, sys, hashlib
import numpy as np
from sim.basket import timestamp, utc
from sim.execution_replay import account
from sim.execution_prices import SampledPrices, Pricing
from sim.predicted import forecasts
from sim.ridge_signal import prepare
from sim.rate_audit import write_csv
from sim.group_ledger import read
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"carry-share"))
from study import E,OUT,CACHE,POOL
from live_confirmation import ROOT, OUTPUT

initial=timestamp("2026-10-01")
end=timestamp("2026-12-25")
@lru_cache(maxsize=1)
def archive(limit):
    samples=SampledPrices()
    for kind in ("depth-check","tape-check"):
        for folder in sorted(E.rglob(kind)):
            for f in sorted(folder.glob("*.json")):
                if not "2026-10-01"<=f.stem[-10:]<"2026-12-25":continue
                record=read(f)
                for order in record["orders"]:
                    order["slots"]={k:v for k,v in order["slots"].items()if v.get("seconds",30)<=limit}
                samples.add(record)
    return samples

def trial(item):
    name,limit,prefix=item
    root=OUTPUT
    meta=read(root/"trial.json")
    path=root/name/"model.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==meta["versions"][name]
    model=read(path)
    temporal={}
    def signal(key,panel,first):
        if key not in temporal:
            temporal[key]=prepare(panel,forecasts(CACHE[int(key[:4])],key,panel,first))
        return temporal[key]
    samples=archive(limit)
    rows=[]
    missing=[]
    daily={}
    for compound in (True,False):
        for lag in (0,60,180):
            config=dict(model,reinvest=compound)
            prices=Pricing(samples,model["scenario"]["costs"],lag,20.)
            hours,m=account(POOL,config,(initial,end),signal,prices,(),())
            assert m['hours']==2040 and m['fills']==len(prices.records)
            gains=np.asarray([v[1] for v in hours]).reshape(-1,24).sum(1)
            daily[f"{name}:{int(compound)}:{lag}"]=gains
            waits=[timestamp(a[5])-timestamp(a[0]) for a in prices.records if a[5]and timestamp(a[0])%3600==0]
            assert min(waits)>=lag
            rows.append([name,"复投" if compound else "固定",lag,m['hours'],m["usdt_per_hour"],m["net"],m["max_dd_pct"],m["fees"],m["funding"],m["average_nominal"],m['fills'],len(prices.missing),m['missing'],m['best_date'],m['excluding_best'],m['excluding_three'],max(waits),np.quantile(waits,.95)])
            for when,symbol,qty,reference in prices.missing:
                missing.append([name,when,symbol,qty,reference,lag])
    print('done',name,len(missing),[round(r[4],4) for r in rows],flush=True)
    return rows,missing,daily

def group(label,limit):
    names=list(read(OUTPUT/"trial.json")["versions"])
    data=[]
    daily={}
    missing=defaultdict(dict)
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context("spawn"))as pool:
        for rows,miss,days in pool.map(trial,[(n,limit,label)for n in names]):
            data.extend(rows)
            daily.update(days)
            for name,t,s,amount,base,lag in miss:
                record=missing[s+"_"+t[:10]]
                key=t,amount>0
                if key not in record or abs(record[key][3])<abs(amount):
                    record[key]=[name,t,s,amount,base]
    assert len(data)==24
    folder=OUT/"execution"
    write_csv(folder/(label+".csv"),["账户","定仓方式","指定延迟秒数","自然小时","每小时净收益 USDT","累计净收益 USDT","最大回撤 %","交易成本 USDT","资金费支出 USDT","平均名义持仓 USDT","成交次数","估算笔数","估算名义额","最佳日期 UTC","最佳日按零计每小时","最佳三日按零计每小时","从整点算起最长等待秒","从整点算起等待秒第95百分位"],data)
    (folder/(label+".json")).write_text(json.dumps({k:list(v.values())for k,v in missing.items()}))
    (ROOT/(label+".csv")).write_bytes((folder/(label+".csv")).read_bytes())
    np.savez_compressed(ROOT/(label+".npz"),**daily)
    print("finish",len(data),sum(r[10]for r in data),sum(r[11]for r in data),len(missing),sum(map(len,missing.values())),flush=True)
if __name__=="__main__":
    group(sys.argv[1],int(sys.argv[2]))
