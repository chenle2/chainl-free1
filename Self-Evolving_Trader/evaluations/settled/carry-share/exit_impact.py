from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import time,json,sys,zipfile,tempfile,csv
import numpy as np
import pandas as pd
import httpx
from microstructure.transactions import request_archive
from microstructure.watch import atomic_json
from sim.basket import utc,timestamp
from sim.rate_audit import write_csv
from study import OUT

root=OUT/"minute-events"
def select():
    with (root/"activated-exits.csv").open(encoding='utf-8-sig')as f:
        item=list(csv.reader(f))[1:]
    jobs=defaultdict(list)
    for row in item:
        if row[1]!="0" or row[2]!="单币盈利20%回落10%":continue
        day=row[3][:10]
        if day not in ("2025-10-10","2023-12-31")and day<"2026-10-01":continue
        if not row[12] or float(row[9])==0:continue
        t=timestamp(row[3])
        if utc(t+600)[:10]!=day:raise ValueError("需跨日处理")
        jobs[row[4],day].append([row[0],row[3],float(row[5]),float(row[9]),float(row[10])/float(row[9]),float(row[11]),int(row[14])])
    return jobs
def collect(client,task):
    (symbol,day),orders=task
    source=f"https://data.binance.vision/data/futures/um/daily/aggTrades/{symbol}/{symbol}-aggTrades-{day}.zip"
    dest=root/"replay"/(symbol+"_"+day+".json")
    if dest.exists():
        record=json.loads(dest.read_text())
        if record["orders"]==orders:return record["details"]
    start=min(timestamp(r[1])for r in orders)*1000
    stop=max(timestamp(r[1])for r in orders)*1000+600000
    cache=[]
    with tempfile.TemporaryDirectory()as directory:
        tmp=Path(directory)/'input.zip'
        for attempt in range(3):
            try:
                sha=request_archive(client,source,tmp)
                break
            except httpx.HTTPError:
                if attempt==2:raise
                time.sleep(3*(attempt+1))
        with zipfile.ZipFile(tmp)as z:
            fn,=z.namelist()
            with z.open(fn)as handle:
                for block in pd.read_csv(handle,usecols=['price','quantity','transact_time','is_buyer_maker'],chunksize=120000):
                    raw=block.loc[(block.transact_time>=start)&(block.transact_time<stop)]
                    if len(raw):cache.append(raw)
    trades=pd.concat(cache,ignore_index=True)
    assert trades.transact_time.is_monotonic_increasing and (trades.price>0).all()and (trades.quantity>0).all()
    details=[]
    for name,stamp,asked,filled,model_px,fees,held in orders:
        t=timestamp(stamp)*1000
        direction=trades.is_buyer_maker==(filled>0)
        for lag in (60,180,300):
            for seconds in (60,300):
                a=t+lag*1000
                side=trades.loc[direction&(trades.transact_time>=a)&(trades.transact_time<a+seconds*1000)]
                for pct in (.0025,.01,.05):
                    available=side.quantity.to_numpy()*pct
                    used=np.clip(abs(filled)-available.cumsum()+available,0.,available)
                    ok=used.sum()>=abs(filled)*(1-1.e-8)
                    if ok:
                        actual=float(used@side.price.to_numpy()/abs(filled))
                        delta=(actual-model_px)*filled
                        last=(int(side.transact_time.iloc[np.flatnonzero(used>1e-9)[-1]])-t)/1000
                    else:
                        delta=None;actual=None;last=None
                    details.append([name,stamp,symbol,asked,filled,held,lag,seconds,pct,model_px,actual,delta,fees,last,int(ok),float(min(1.,available.sum()/abs(filled)))])
    atomic_json(dest,dict(source=source,sha256=sha,orders=orders,details=details))
    time.sleep(.3)
    print("checked",symbol,day,len(orders),len(trades),flush=True)
    return details
def main():
    jobs=select()
    (root/"replay").mkdir(exist_ok=True)
    print("begin",len(jobs),sum(map(len,jobs.values())),flush=True)
    with httpx.Client(timeout=httpx.Timeout(90,connect=15),trust_env=False)as client, ThreadPoolExecutor(max_workers=3)as pool:
        rows=sum(pool.map(lambda x:collect(client,x),jobs.items()),[])
    write_csv(root/"trade-impact.csv",["模型","发出 UTC","合约","待退出的原始仓位","回放已退出数量","分钟模型执行分钟数","延迟秒","成交窗口秒","同方向参与率","一分钟均价模型退出价","同向成交量加权价","同向成交的价格损益差额 USDT","原估计成交成本","最后一笔距触发秒数","是否覆盖原退出数量","可覆盖比例"],rows)
    print("finish",len(rows),len(jobs),len([v for v in rows if not v[14]]),flush=True)
if __name__=='__main__':main()
