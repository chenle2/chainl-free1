from extreme_history import alternate_source
from study import POOL,CACHE,OUT,E,utc,timestamp
from sim.validate_accounts import periods,load_models
from sim.rate_audit import write_csv
from minute_panel import dataset
from microstructure.watch import atomic_json
from collections import defaultdict,Counter
import numpy as np
from pathlib import Path

def inventory():
    orders=defaultdict(list)
    rows=[]
    _,models=load_models(E/"live/staggered",["direction-blend-volatility"])
    price_dump=OUT/"minute-events"/"possible"
    price_dump.mkdir(exist_ok=True)
    for mo in periods(POOL,CACHE,models,timestamp("2022-01-01"),timestamp("2026-12-25"),{}):
        tape=dataset(mo)
        actual,_=alternate_source(mo,tape)
        p=actual.view.panel
        for h in range(len(tape)):
            stop=min(len(tape),h+6)
            data=tape[h:stop].reshape(-1,20,5)
            valid=data[:,:,2]>0.
            movement=data[:,:,0]/p.open[h+actual.initial]-1.
            active=np.repeat(actual.view.live[h+actual.initial:stop+actual.initial],60,axis=0)
            for side in (-1,1):
                ret=movement*side
                counts=((ret>.1)&valid&active).sum(1)
                if np.max(counts)<3:continue
                maximum=np.maximum.accumulate(np.where(active,ret,-1.),axis=0)
                event=(np.maximum.accumulate(counts)[:,None]>=3)&(maximum>=.20)&(maximum-ret>=.10)&active
                for i in np.flatnonzero(event[:-2].any(0)):
                    u=int(np.argmax(event[:,i]))
                    origin=mo.start+h*3600
                    first=origin+(u+2)*60
                    limit=mo.start+stop*3600
                    s=p.symbols[i]
                    rows.append([utc(origin),s,side,utc(first),utc(limit),float(maximum[u,i]),float(ret[u,i])])
                    for day in range(first//86400*86400,limit,86400):
                        orders[s,day].append([max(first,day),min(limit,day+86400),side])
        print('market',utc(mo.start)[:7],len(orders),flush=True)
    names={f"{s}_{utc(day)[:10]}":segments for (s,day),segments in orders.items()}
    atomic_json(price_dump/"input.json",names)
    write_csv(price_dump/"candidates.csv",["调仓锚点 UTC","标的","方向","可减仓起始 UTC","截止 UTC（不含）","最大有利幅度","触发收益"],rows)
    print("finish",len(names),len(rows),Counter(x[1] for x in rows).most_common(8))
if __name__=="__main__":inventory()

