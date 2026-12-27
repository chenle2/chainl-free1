from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from pathlib import Path
import csv,json,hashlib,zipfile,re,sys,time
import numpy as np
import pandas as pd
import httpx
from microstructure.transactions import request_archive
from microstructure.watch import atomic_json
from sim.rate_audit import write_csv
from sim.basket import timestamp
from sim.group_ledger import read
from study import OUT
folder=OUT/"minute-events"/"possible"
def prepare(order,day):
    ok=np.zeros(2880,np.bool_)
    for first,end,side in order:
        assert day<=first<end<=day+86400 and side in (-1,1)
        assert first%60==end%60==0
        ok[(first-day)//60*2+int(side>0):(end-day)//60*2:2]=True
    return ok
def curve(file,day,ok):
    chunks=[]
    previous=day*1000-1
    count=0
    with zipfile.ZipFile(file)as z:
        member,=z.namelist()
        with z.open(member)as stream:
            header=None if stream.readline().split(b',')[0].isdigit()else 0
        with z.open(member)as stream:
            for a in pd.read_csv(stream,header=header,usecols=[1,2,5,6],chunksize=150000):
                price,size,tick,maker=(a.iloc[:,i].to_numpy()for i in range(4))
                assert np.isfinite(price).all() and (size>0).all()and (price>0).all() and maker.dtype==bool
                count+=len(price)
                assert previous<=tick[0] and np.all(np.diff(tick)>=0)
                previous=tick[-1]
                minute=(tick-day*1000)//60000
                assert minute.min()>=0 and minute.max()<1440
                code=(2*minute+maker).astype("int32")
                take=ok[code]
                if not np.any(take):continue
                selected=code[take];px=price[take];q=size[take]
                starts=np.r_[0,np.flatnonzero((px[:-1]!=px[1:])|(selected[:-1]!=selected[1:]))+1]
                quantities=np.add.reduceat(q,starts)
                chunks.append((selected[starts],px[starts],quantities))
    assert count>0
    if not chunks:return np.empty(0,dtype='int32'),np.empty((0,2)),count
    codes,prices,quantities=(np.concatenate(data)for data in zip(*chunks))
    perm=codes.argsort(kind="stable")
    c=codes[perm];p=prices[perm];q=quantities[perm]
    indices=np.r_[0,np.flatnonzero((p[:-1]!=p[1:])|(c[:-1]!=c[1:]))+1]
    amounts=np.add.reduceat(q,indices)
    return c[indices],np.stack([p[indices],amounts],axis=1),count

def build(client,job):
    key,windows=job
    assert re.fullmatch(r"[0-9A-Z\u4e00-\u9fff]+USDT_\d{4}-\d{2}-\d{2}",key)
    symbol,date=key.split("_")
    day=timestamp(date)
    mark=prepare(windows,day)
    source=f"https://data.binance.vision/data/futures/um/daily/aggTrades/{symbol}/{symbol}-aggTrades-{date}.zip"
    out=folder/'trades'/(key+".npz")
    if out.is_file():
        with np.load(out,allow_pickle=False)as stored:
            assert np.array_equal(stored["expected"],mark) and str(stored["source"])==source
            return [key,str(stored["sha256"]),int(stored["count"]),len(stored["orders"]),int(stored["size"]),"cached"]
    try:
        with TemporaryDirectory(prefix='chainl-impact-')as d:
            tmp=Path(d)/"archive.zip"
            for attempt in range(3):
                try:
                    digest=request_archive(client,source,tmp)
                    break
                except httpx.HTTPError as ex:
                    if attempt==2:raise
                    time.sleep((attempt+1)*(25 if getattr(getattr(ex,"response",None),"status_code",None)==429 else 4))
            slots,orders,count=curve(tmp,day,mark)
            size=tmp.stat().st_size
        temp=out.with_suffix('.tmp')
        with temp.open("wb")as file:
            np.savez_compressed(file,source=source,sha256=digest,slots=slots,orders=orders,count=count,expected=mark,size=size)
        temp.replace(out)
        time.sleep(.35)
        return [key,digest,count,len(orders),size,"ok"]
    except (AssertionError,ValueError,zipfile.BadZipFile,httpx.HTTPError)as ex:
        print("issue",key,repr(ex)[:128],flush=True)
        return [key,"",0,0,0,repr(ex)[:128]]
def run(workers):
    pairs=read(folder/'input.json')
    (folder/'trades').mkdir(exist_ok=True)
    archive=[]
    assert 1<=workers<=4
    with httpx.Client(timeout=httpx.Timeout(80.,connect=15.),trust_env=False)as client,ThreadPoolExecutor(max_workers=workers)as pool:
        for j,row in enumerate(pool.map(lambda z:build(client,z),pairs.items()),1):
            archive.append(row)
            if j%10==0:print("progress",j,len(pairs),sum(x[4]for x in archive),flush=True)
    write_csv(folder/"trades.csv",["合约日期","官方摘要","总成交条数","所用成交数量段数","字节数","状态"],archive)
    print("finish",len(pairs),sum(not bool(x[1])for x in archive),sum(x[4]for x in archive),flush=True)
if __name__=="__main__":run(int(sys.argv[1]))

