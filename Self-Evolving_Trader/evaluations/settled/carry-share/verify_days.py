from minute_data import *
from sim.basket import timestamp
from sim.liquid_panel import liquid_market
import csv
def digest(path):
    with np.load(path,allow_pickle=False)as f: return f['values']
def verify_day(sym,date):
    t=timestamp(date)
    key=timestamp(date[:7]+"-01")
    day=digest(path_for(sym,t,"daily")[0])
    prior=digest(path_for(sym,key,"monthly")[0])
    j=(t-key)//60
    earlier=prior[j:j+1440]
    current=day.reshape(24,60,7)
    change=abs(earlier-day)>1.e-10
    return int(change.any(1).sum()),current
def collect(name):
    r=list(csv.reader((ROOT/(name+".csv")).open(encoding="utf-8-sig")))[1:]
    requested=sorted(set((a[1],a[2][:10])for a in r))
    records=[]
    with httpx.Client(timeout=httpx.Timeout(40,connect=10),trust_env=False)as client:
        def get(item):
            sym,date=item
            t=timestamp(date)
            return acquire(client,(sym,t,t+86400,"daily"))
        with ThreadPoolExecutor(max_workers=3)as pool:results=list(pool.map(get,requested))
    mapping={}
    for i,(sym,date) in enumerate(requested):
        if not results[i][1]:
            print('missing',sym,date,results[i][-1],flush=True)
            continue
        n,x=verify_day(sym,date)
        t=timestamp(date)
        month=date[:7]
        if month not in mapping:
            start=timestamp(month+"-01")
            end=next((r for l,r in month_edges(start,timestamp("2026-12-25")) if l==start))
            mapping[month]=liquid_market(POOL[int(date[:4])],start,end,20).panel
        p=mapping[month]
        j=p.symbols.index(sym)
        slot=p.time.searchsorted(t)
        want=np.column_stack([getattr(p,k)[slot:slot+24,j]for k in ("open","high","low","close","volume")])
        got=np.column_stack((x[:,0,0],x[:,:,1].max(1),x[:,:,2].min(1),x[:,-1,3],x[:,:,4].sum(1)))
        bad=np.abs(want-got)>np.maximum(np.array([5.e-10]*4+[1.e-7]),abs(want)*np.array([1.e-9]*4+[1.e-6]))
        records.append([sym,date,n,int(bad[:,:4].sum()),int(bad[:,4].sum()),",".join(str(v)for v in np.where(bad.any(1))[0])])
    write_csv(ROOT/("daily-"+name+".csv"),["合约","日期 UTC","日档和月档不一致分钟数","日档与小时基准的价格差异个数","成交量差异数","受影响小时"],records)
    print("finish",len(records),sum(v[2]for v in records),sum(v[3]for v in records),sum(v[4]for v in records))
if __name__=="__main__":collect(sys.argv[1])
