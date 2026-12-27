import csv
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
    overrides=defaultdict(list)
    uncertain=[]
    differences=[]
    year=key[:4]
    catalog=ROOT/("repairs-"+year+".json")
    if catalog.exists():
        records=json.loads(catalog.read_text())
        for record in records:
            if record["date"][:7]==key:
                path=ROOT/record['path']
                if record.get("matched") is False:
                    uncertain.append([record["symbol"],record["date"],int(record["hour"])])
                overrides[record["symbol"]].append((timestamp(record["date"]),int(record["hour"]),path))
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
        for date,hour,source in overrides[sym]:
            index=(date-left)//3600+hour
            with np.load(source,allow_pickle=False) as tape:
                assert len(str(tape['digest' if 'digest'in tape else 'sha']))==64
                verified.append(str(tape['digest' if 'digest'in tape else 'sha'])+"-"+str(index))
                x[index]=tape['values'][hour*60:hour*60+60]
        if len(overrides[sym])!=len(set((d,h)for d,h,_ in overrides[sym])):raise ValueError("重复修复")
        stats=np.column_stack((x[:,0,0],x[:,:,1].max(1),x[:,:,2].min(1),x[:,-1,3]))
        earlier=np.column_stack([getattr(p,k)[start:start+n,i]for k in ("open","high","low","close")])
        valid=x[:,:,4]>0
        at=valid.argmax(1)
        defer=(at>0)&(abs(stats[:,0]-earlier[:,0])>np.maximum(5.e-10,abs(earlier[:,0])*1.e-9))
        deferred=np.flatnonzero(defer)
        stats[deferred,0]=x[deferred,at[deferred],0]
        error=abs(stats-earlier)
        bad=error>np.maximum(5.05e-10,abs(earlier)*1e-9)
        unresolved={timestamp(date)+h*3600 for name,date,h in uncertain if name==sym}
        for a in np.flatnonzero(bad.any(1)):
            at_time=left+int(a)*3600
            if at_time in unresolved:
                differences.append([sym,at_time,stats[a].tolist(),earlier[a].tolist()])
                bad[a]=False
        if bad.any():
            a,b=np.argwhere(bad)[0]
            raise ValueError(("OHLC",key,sym,utc(left+int(a)*3600),int(b),int(np.sum(bad)),float(stats[a,b]),float(earlier[a,b])))
        qty=x[:,:,4]
        value=x[:,:,5]
        vwap=np.divide(value,qty,out=x[:,:,3].copy(),where=qty>0)
        outside=(vwap<x[:,:,2]-1.e-7*np.maximum(1.,vwap))|(vwap>x[:,:,1]+1.e-7*np.maximum(1.,vwap))
        if outside.any():
            raise ValueError(("VWAP",key,sym,int(outside.sum()),float(np.max(vwap-x[:,:,1])),float(np.max(x[:,:,2]-vwap))))
        cache[:n,:,i,:]=np.stack((x[:,:,3],vwap,qty,x[:,:,1],x[:,:,2]),axis=-1)
        qtyerror=np.abs(qty.sum(1)-p.volume[start:start+n,i])
        delta=qtyerror/np.maximum(1.,p.volume[start:start+n,i])
        gap=[int(g)for g in np.flatnonzero(delta>1.e-6) if left+int(g)*3600 not in unresolved]
        if gap:raise ValueError((key,sym,"未识别的成交量差异",gap[:3]))
        compare.append([key,sym,n,n*60,float(error.max()),int((delta>1.e-6).sum()),float(delta.max()),len(verified),hashlib.sha256("".join(verified).encode("ascii")).hexdigest(),int(defer.sum()),int(at.max()),int((qty==0.).sum())])
    assert np.isfinite(cache).all()
    temp=path.with_suffix(".part")
    with temp.open("wb")as f:np.save(f,cache)
    temp.replace(path)
    atomic_json(d/(key+".json"),dict(uncertain=uncertain,differences=differences,first=left,stop=right,symbols=list(p.symbols),checks=compare))
    print("checked",key,sum(r[3]for r in compare),sum(r[5]for r in compare),flush=True)
    return compare
def dataset(mo):
    key=utc(mo.start)[:7]
    d=ROOT/"checked"
    meta=json.loads((d/(key+".json")).read_text())
    assert mo.start==meta["first"] and mo.end==meta["stop"] and list(mo.view.panel.symbols)==meta['symbols']
    a=np.load(d/(key+".npy"),mmap_mode="r",allow_pickle=False)
    assert a.shape==((mo.end-mo.start)//3600,60,20,5)
    return a
if __name__=="__main__":
    first,stop=map(timestamp,sys.argv[1:3])
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context("spawn"))as pool:
        rows=sum(pool.map(store_month,month_edges(first,stop)),[])
    write_csv(ROOT/(sys.argv[3]+".csv"),["月份","合约","有效小时","有效分钟","小时价格最大绝对差","累计成交量相对差超百万分之一小时数","成交量相对差最大值","档案个数","来源校验值汇总","首个成交分钟延后并修正开盘的小时数","开盘时最长未成交分钟数","未成交分钟数"],rows)
    print("finish",len(rows),sum(r[3]for r in rows),sum(r[5]for r in rows),max(r[6]for r in rows))

