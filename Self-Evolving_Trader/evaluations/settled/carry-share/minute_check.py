from minute_data import *
import hashlib
from sim.basket import timestamp
from datetime import datetime,timezone
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from sim.liquid_panel import liquid_market

def store_month(info):
    left,right=info
    key=utc(left)[:7]
    sample_root=POOL[int(key[:4])]
    v=liquid_market(sample_root,left,right,20)
    p=v.panel
    start=int(np.searchsorted(p.time,left))
    assert len(p.time)-start==(right-left)//3600 and start==960
    r=(right-left)//3600
    m=len(p.symbols)
    d=ROOT/"checked";d.mkdir(parents=True,exist_ok=True)
    path=d/(key+".npy")
    cache=np.zeros((r,60,m,5),dtype=np.float64)
    compare=[]
    for i,sym in enumerate(p.symbols):
        n=int(v.live[start:,i].sum())
        assert n>0 and v.live[start:start+n,i].all()
        stop=left+n*3600
        kind='daily' if right==timestamp("2026-12-25")else'monthly'
        steps=range(left,stop,86400) if kind=='daily' else [left]
        rows=[];verified=[]
        for phase in steps:
            name,_=path_for(sym,phase,kind)
            with np.load(name,allow_pickle=False)as file:
                assert str(file["symbol"])==sym and int(file["first"])==phase
                assert int(file["stop"])==min(phase+86400,stop) if kind=="daily" else int(file["stop"])==stop
                verified.append(str(file["sha"]))
                rows.append(file["values"])
        x=np.concatenate(rows).reshape(n,60,7)
        assert x.shape==(n,60,7)
        stats=np.column_stack((x[:,0,0],x[:,:,1].max(1),x[:,:,2].min(1),x[:,-1,3]))
        earlier=np.column_stack([getattr(p,k)[start:start+n,i]for k in ("open","high","low","close")])
        error=abs(stats-earlier)
        bad=error>np.maximum(5.05e-10,abs(earlier)*1e-9)
        for a,b in np.argwhere(bad):
            rowtime=utc(left+int(a)*3600)
            compare.append([key,sym,rowtime,["open","high","low","close"][b],stats[a,b],earlier[a,b],error[a,b]/earlier[a,b]])
        qty=x[:,:,4]
        value=x[:,:,5]
        vwap=np.divide(value,qty,out=x[:,:,3].copy(),where=qty>0)
        outside=(vwap<x[:,:,2]-1.e-7*np.maximum(1.,vwap))|(vwap>x[:,:,1]+1.e-7*np.maximum(1.,vwap))
        for a,b in np.argwhere(outside):
            compare.append([key,sym,utc(left+int(a)*3600+int(b)*60),"vwap",float(vwap[a,b]),x[a,b,2],x[a,b,1]])
        q=qty.sum(1)
        ref=p.volume[start:start+n,i]
        for a in np.flatnonzero(abs(q-ref)>np.maximum(1.e-7,1.e-6*ref)):
            compare.append([key,sym,utc(left+int(a)*3600),"volume",q[a],ref[a],(q[a]-ref[a])/max(1.,ref[a])])
    return compare

if __name__=="__main__":
    first,stop=map(timestamp,sys.argv[1:3])
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context("spawn"))as pool:
        rows=sum(pool.map(store_month,month_edges(first,stop)),[])
    write_csv(ROOT/(sys.argv[3]+".csv"),["月份","币种","时间 UTC","字段","分钟汇总","小时源","相对差"],rows)
    print("finish",len(rows),Counter(x[3]for x in rows),len(set((x[1],x[2][:10])for x in rows)))

