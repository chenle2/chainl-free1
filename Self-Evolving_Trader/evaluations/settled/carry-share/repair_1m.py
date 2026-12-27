from minute_data import *
import hashlib
from daily_raw import reconstruct
from collections import defaultdict
from sim.basket import utc
from concurrent.futures import ThreadPoolExecutor
def source(client,link,where):
    for tries in range(3):
        try:
            return request_archive(client,link,where)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code==404:return None
            if tries==2: raise
        except (httpx.HTTPError,ValueError):
            if tries==2: raise
        time.sleep(3*(tries+1))
def repair(job):
    sym,first,end,kind=job
    assert kind=="monthly"
    path,mon=path_for(sym,first,kind)
    if path.is_file(): return path.stem,"cached",0
    url=f"https://data.binance.vision/data/futures/um/monthly/klines/{sym}/1m/{sym}-1m-{mon}.zip"
    sources=[];chunks=[];restored=[]
    with httpx.Client(timeout=httpx.Timeout(90.,connect=12.),trust_env=False)as client,TemporaryDirectory(prefix="chainl-recovery-") as d:
        raw=Path(d)/"part.zip"
        digest=source(client,url,raw)
        if digest:
            sources.append([url,digest])
            with zipfile.ZipFile(raw) as z:
                member,=z.namelist()
                with z.open(member)as f:header=f.readline().split(b",")[0].isdigit()
                with z.open(member)as f:table=pd.read_csv(f,header=None if header else 0,usecols=list(COLS),dtype="float64",float_precision="round_trip").to_numpy()
            dates=table[:,0].astype(np.int64)
        else:dates=np.empty(0,dtype=np.int64)
        for t in range(first,end,86400):
            stop=min(end,t+86400)
            a=np.flatnonzero((dates>=t*1000)&(dates<stop*1000))
            if len(a) and np.array_equal(dates[a],np.arange(t*1000,stop*1000,60000)):
                vals=table[a,1:]
                op,hi,lo,cl,base,cost,buy=vals.T
                valid=np.isfinite(vals).all() and np.all(lo>0.) and np.all((hi>=np.maximum(op,cl))&(lo<=np.minimum(op,cl)))
                valid=valid and np.all((base>=0)&(cost>=0)&(buy>=0)&(buy<=base+1.e-6))
                valid=valid and np.all((base==0.)==(cost==0.))
                if valid:
                    chunks.append(vals)
                    continue
            key=utc(t)[:10]
            sub=f"https://data.binance.vision/data/futures/um/daily/klines/{sym}/1m/{sym}-1m-{key}.zip"
            h=source(client,sub,raw)
            good=False
            if h:
                try:
                    x=decode(raw,t,stop)
                    good=True
                except (AssertionError,ValueError):pass
            if not good:
                sub=f"https://data.binance.vision/data/futures/um/daily/trades/{sym}/{sym}-trades-{key}.zip"
                h=source(client,sub,raw)
                if h is None: return path.stem,"missing-"+key,0
                old=np.zeros((1440,7))
                if chunks:old[:,3]=chunks[-1][-1,3]
                x,count=reconstruct(raw,t,old)
                x=x[:(stop-t)//60]
                assert np.all(x[:,:4]>0.) and count>0
            sources.append([sub,h])
            restored.append(key)
            chunks.append(x)
            time.sleep(.25)
        values=np.concatenate(chunks)
        op,hi,lo,cl,base,cost,buy=values.T
        assert len(values)==(end-first)//60 and np.isfinite(values).all()
        assert np.all((hi>=np.maximum(op,cl))&(lo<=np.minimum(op,cl))&(lo>0.))
        assert np.all((base>=0.)&(cost>=0.)&(buy>=0.)&(buy<=base+1.e-6))
        sig=hashlib.sha256(json.dumps(sources,separators=(",",":")).encode()).hexdigest()
        tmp=path.with_suffix('.restored')
        with tmp.open("wb")as f:
            np.savez_compressed(f,first=first,stop=end,values=values,url=url,symbol=sym,sha=sig,sources=json.dumps(sources),replaced=restored)
        tmp.replace(path)
        return path.stem,"/".join(restored),len(restored)
if __name__=="__main__":
    log=Path("../logs/minute-calibration.log").read_text()
    missing=set(re.findall(r"skip \('([^']+\.npz)'",log))
    tasks=[job for job in selection(timestamp("2022-01-01"),timestamp("2025-01-01"))if path_for(job[0],job[1],job[3])[0].name in missing]
    print("begin",len(tasks),flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        completed=[]
        for result in pool.map(repair,tasks):
            completed.append(result)
            print("market",result,flush=True)
    write_csv(ROOT/(sys.argv[1]+".csv"),["文件","补取日档","日数"],completed)
    print("finish",len(completed),sum(v[-1]for v in completed),sum(v[1].startswith("missing-")for v in completed))

