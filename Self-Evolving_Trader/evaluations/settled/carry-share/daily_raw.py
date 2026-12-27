from minute_data import *
from verify_days import digest
from sim.liquid_panel import liquid_market
from concurrent.futures import ThreadPoolExecutor
import csv
def reconstruct(path,first,base):
    op=np.full(1440,np.nan)
    hi=np.zeros(1440)
    lo=np.full(1440,np.inf)
    close=np.full(1440,np.nan)
    qty=np.zeros(1440);quote=np.zeros(1440);buy=np.zeros(1440)
    last=first*1000-1
    total=0
    with zipfile.ZipFile(path)as z:
        member,=z.namelist()
        with z.open(member) as firstline:
            header=None if firstline.readline().split(b",")[0].isdigit()else 0
        fields=["id","price","qty","quote_qty","time","is_buyer_maker"]
        with z.open(member) as src:
            for chunk in pd.read_csv(src,header=header,names=fields,usecols=["price","qty","time","is_buyer_maker"],chunksize=150000):
                price=chunk["price"].to_numpy()
                size=chunk['qty'].to_numpy()
                stamp=chunk['time'].to_numpy().astype(np.int64)
                maker=chunk['is_buyer_maker'].to_numpy()
                assert maker.dtype==bool and np.all(size>0.)and np.all(price>0.)
                assert stamp[0]>=last and np.all(np.diff(stamp)>=0)
                last=stamp[-1]
                keep=(stamp>=first*1000)&(stamp<(first+86400)*1000)
                if not keep.any():continue
                stamp=stamp[keep];price=price[keep];size=size[keep];maker=maker[keep]
                index=(stamp-first*1000)//60000
                unique,left=np.unique(index,return_index=True)
                right=np.r_[left[1:],len(index)]-1
                ok=np.isnan(op[unique])
                op[unique[ok]]=price[left[ok]]
                close[unique]=price[right]
                np.maximum.at(hi,index,price)
                np.minimum.at(lo,index,price)
                qty+=np.bincount(index,size,minlength=1440)
                quote+=np.bincount(index,size*price,minlength=1440)
                buy+=np.bincount(index,size*(~maker),minlength=1440)
                total+=len(index)
    no=qty==0
    for j in np.flatnonzero(no):
        op[j]=hi[j]=lo[j]=close[j]=base[j,3] if j==0 else close[j-1]
    return np.column_stack((op,hi,lo,close,qty,quote,buy)),total

def check(client,params):
    sym,token,need,want=params
    start=timestamp(token)
    folder=ROOT/"raw";folder.mkdir(exist_ok=True)
    dest=folder/f"{sym}-{token}.npz"
    raw=digest(path_for(sym,start,"daily")[0])
    url=f"https://data.binance.vision/data/futures/um/daily/trades/{sym}/{sym}-trades-{token}.zip"
    if not dest.is_file():
        with TemporaryDirectory(prefix='chainl-aggregate-')as tmp:
            file=Path(tmp)/'data.zip'
            for turn in range(3):
                try:
                    seed=ROOT/"trade-check"/(dest.stem+".zip")
                    if seed.exists():
                        file=seed
                        verify=seed.with_suffix(".sha256").read_text()
                        assert __import__('hashlib').sha256(file.read_bytes()).hexdigest()==verify
                    else:
                        verify=request_archive(client,url,file)
                    break
                except httpx.HTTPError as err:
                    if turn==2:raise
                    time.sleep(5*(turn+1))
            values,n=reconstruct(file,start,raw)
            size=file.stat().st_size
            temp=dest.with_suffix(".tmp")
            with temp.open("wb")as fh:np.savez_compressed(fh,values=values,digest=verify,source=url,count=n,size=size)
            temp.replace(dest)
            time.sleep(.3)
    with np.load(dest,allow_pickle=False)as ch:
        x=ch["values"].reshape(24,60,7);n=int(ch['count']);size=int(ch['size'])
    new=np.column_stack((x[:,0,0],x[:,:,1].max(1),x[:,:,2].min(1),x[:,-1,3],x[:,:,4].sum(1)))
    tol=np.maximum(np.array([5.e-10]*4+[1.e-7]),abs(want)*np.array([1.e-9]*4+[1.e-6]))
    miss=(abs(new-want)>tol)
    good=[k for k in need if not miss[k].any()]
    different=[k for k in need if miss[k].any()]
    flag=np.abs(raw-x.reshape(1440,7))>1.e-7
    return [sym,token,len(need),len(good),int((x[:,:,4]==0).sum()),n,size,int(flag.any(1).sum()),",".join(map(str,good)),",".join(map(str,different))]
def run(date_label,pairs,workers,name):
    rows=list(csv.reader((ROOT/(date_label+".csv")).open(encoding="utf-8-sig")))[1:]
    seen={}
    tasks=[]
    for entry in rows:
        s,date=entry[:2]
        h=entry[-1]
        if pairs!="all" and s not in pairs.split(","):continue
        if not h:continue
        t=timestamp(date)
        mon=timestamp(date[:7]+"-01")
        if mon not in seen:
            right=next(r for l,r in month_edges(mon,timestamp("2026-12-25"))if l==mon)
            seen[mon]=liquid_market(POOL[int(date[:4])],mon,right,20).panel
        frame=seen[mon]
        i=frame.time.searchsorted(t)
        j=frame.symbols.index(s)
        want=np.column_stack([getattr(frame,k)[i:i+24,j]for k in ("open","high","low","close","volume")])
        tasks.append((s,date,list(map(int,h.split(","))),want))
    result=[]
    with httpx.Client(timeout=httpx.Timeout(65,connect=12),trust_env=False)as client, ThreadPoolExecutor(max_workers=workers)as pool:
        for val in pool.map(lambda p:check(client,p),tasks):
            result.append(val)
            print("verified",*val,flush=True)
    write_csv(ROOT/(name+".csv"),["合约","日期 UTC","待核对小时数","解决小时数","分钟无成交数","原始交易数","源压缩字节","和原一分钟数据不同的分钟数","一致小时","剩余差异小时"],result)
    print("finish",len(result),sum(r[2]for r in result),sum(r[3]for r in result),sum(r[6]for r in result))
if __name__=="__main__":run(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4])

