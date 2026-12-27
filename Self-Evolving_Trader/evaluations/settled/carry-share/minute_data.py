from __future__ import annotations
from pathlib import Path
import zipfile,sys,time,json,os,re
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from collections import Counter
import numpy as np
import pandas as pd
import httpx
from sim.basket import utc,timestamp
from sim.rate_fit import sample,month_edges
from microstructure.transactions import request_archive
from microstructure.watch import atomic_json
from sim.rate_audit import write_csv

E=Path("evaluations")
ROOT=E/"settled/minute-paths"
POOL={y:E/("full/liquid-"+str(y))for y in range(2021,2026)}|{2026:E/"liquid"}
COLS=(0,1,2,3,4,5,7,9)
def selection(first,end):
    for l,r in month_edges(first,end):
        view,ix=sample(POOL[int(utc(l)[:4])],"20",l,r)
        for i,sym in enumerate(view.panel.symbols):
            live=view.live[ix:,i]
            assert np.array_equal(live,np.arange(len(live))<live.sum())
            cutoff=l+int(live.sum())*3600
            assert cutoff>l
            if r==timestamp("2026-12-25"):
                for day in range(l,cutoff,86400):yield sym,day,min(day+86400,cutoff),"daily"
            else:
                yield sym,l,cutoff,"monthly"
def path_for(sym,stamp,mode):
    key=utc(stamp)[:10 if mode=="daily" else 7]
    return ROOT/"slices"/f"{sym}-{key}.npz",key
def decode(file,start,stop):
    with zipfile.ZipFile(file)as z:
        name,=z.namelist()
        with z.open(name)as source:
            has_header=not source.readline().split(b",")[0].isdigit()
        with z.open(name)as source:
            raw=pd.read_csv(source,header=0 if has_header else None,usecols=list(COLS),dtype='float64',float_precision='round_trip').to_numpy()
    assert len(raw) and np.isfinite(raw).all()
    assert np.all(raw[:,0]==np.round(raw[:,0]))
    dates=raw[:,0].astype("int64")
    stop_at=dates.searchsorted(stop*1000)
    raw=raw[:stop_at]
    assert np.array_equal(dates[:stop_at],np.arange(start*1000,stop*1000,60000)),("clock",stop_at,(stop-start)//60)
    op,hi,lo,cl,qty,quote,buy=raw[:,1:].T
    assert np.all(lo>0) and np.all(lo<=np.minimum(op,cl))and np.all(hi>=np.maximum(op,cl))
    assert np.all((qty>=0)&(quote>=0)&(buy>=0)&(buy<=qty+1.e-5))
    assert np.all((qty>0)==(quote>0))
    return np.ascontiguousarray(raw[:,1:])
def acquire(client,item):
    sym,l,r,kind=item
    assert re.fullmatch(r"[0-9A-Z\u4e00-\u9fff]+USDT",sym)
    out,key=path_for(sym,l,kind)
    url=f"https://data.binance.vision/data/futures/um/{kind}/klines/{sym}/1m/{sym}-1m-{key}.zip"
    if out.is_file():
        with np.load(out,allow_pickle=False) as data:
            assert int(data["first"])==l and int(data["stop"])==r and str(data["url"])==url
            return out.name,(r-l)//60,str(data["sha"]),0,"cached"
    with TemporaryDirectory(prefix="chainl-minutes-")as tmp:
        f=Path(tmp)/"bars.zip"
        for attempt in range(3):
            try:
                digest=request_archive(client,url,f)
                matrix=decode(f,l,r)
                part=out.with_suffix('.tmp')
                with part.open("wb") as fh:np.savez_compressed(fh,first=l,stop=r,symbol=sym,url=url,sha=digest,values=matrix)
                part.replace(out)
                time.sleep(.25)
                return out.name,len(matrix),digest,f.stat().st_size,"ok"
            except httpx.HTTPError as exc:
                status=exc.response.status_code if isinstance(exc,httpx.HTTPStatusError)else type(exc).__name__
                if status==404 or attempt==2:return out.name,0,"",0,str(status)
                time.sleep((attempt+1)*(30 if status in (429,418)else 3))
            except (AssertionError,ValueError,zipfile.BadZipFile) as exc:
                return out.name,0,"",0,type(exc).__name__+str(exc)[:90]
def run(begin,end,workers,name):
    assert 0<workers<=5
    (ROOT/"slices").mkdir(exist_ok=True,parents=True)
    tasks=list(selection(begin,end))
    assert len({path_for(s,l,k)[0] for s,l,r,k in tasks})==len(tasks)
    print("begin",len(tasks),sum((r-l)//60 for s,l,r,k in tasks),flush=True)
    results=[]
    with httpx.Client(timeout=httpx.Timeout(60,connect=15),trust_env=False)as client, ThreadPoolExecutor(max_workers=workers)as pool:
        for i,rec in enumerate(pool.map(lambda t:acquire(client,t),tasks),1):
            results.append(rec)
            if i%40==0:print("progress",i,len(tasks),sum(row[3]for row in results),flush=True)
            if rec[1]==0:print("skip",rec,flush=True)
    write_csv(ROOT/(name+".csv"),["文件","分钟数","官方摘要","本次读取字节数","状态"],results)
    bad=[r for r in results if r[1]==0]
    print("finish",len(results),sum(r[1] for r in results),len(bad),Counter(r[4] for r in bad),flush=True)
if __name__=="__main__":
    run(timestamp(sys.argv[1]),timestamp(sys.argv[2]),int(sys.argv[3]),sys.argv[4])

