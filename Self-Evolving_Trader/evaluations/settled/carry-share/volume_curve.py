from minute_data import *
from side_liquidity import folder,prepare
from sim.group_ledger import read
from sim.basket import timestamp,utc
from sim.liquid_panel import liquid_market

def compile_book(left,right,pairs):
    key=utc(left)[:7]
    prices=liquid_market(POOL[int(key[:4])],left,right,20)
    names=prices.panel.symbols
    location=folder/"windows"
    location.mkdir(exist_ok=True)
    count=(right-left)//3600
    index=np.full((count*60,20,2,2),-1,np.int32)
    table=[];start=0
    for name in sorted(pairs):
        symbol,date=name.split("_")
        t=timestamp(date)
        if not left<=t<right:continue
        pos=names.index(symbol)
        with np.load(folder/"trades"/(name+".npz"),allow_pickle=False)as sample:
            expected,orders,codes=sample["expected"],sample["orders"],sample["slots"]
            assert np.array_equal(expected,prepare(pairs[name],t)) and len(str(sample["sha256"]))==64
            assert len(orders)==len(codes)and (not len(codes)or expected[codes].all())
        beg=(t-left)//60
        edges=np.searchsorted(codes,np.arange(2881))
        assert not len(codes) or edges[-1]==len(codes) and np.all(np.diff(codes)>=0)
        for k in np.flatnonzero(expected):
            minute=beg+k//2
            lo,high=edges[k],edges[k+1]
            a=orders[lo:high]
            if len(a):
                price=a[:,0]
                size=a[:,1]
                assert (size>0.).all()
                tape=np.stack((price,np.cumsum(size),np.cumsum(size*price)),axis=1)
                assert np.isclose(tape[-1,1],size.sum(),rtol=1.e-8)
                assert np.isclose(tape[-1,2],np.sum(size*price),rtol=1.e-8)
                table.append(tape)
            index[minute,pos,k%2]=[start,start+len(a)]
            start+=len(a)
    assert start < np.iinfo(np.int32).max
    values=np.concatenate(table,axis=0)if table else np.empty((0,3),dtype=float)
    assert np.isfinite(values).all()
    np.save(location/(key+"-index.npy"),index.reshape(count,60,20,2,2),allow_pickle=False)
    np.save(location/(key+"-curve.npy"),values,allow_pickle=False)
    return [key,start,int((index[:,:,:,0]>=0).sum()),int(((index[:,:,:,0]>=0)&(index[:,:,:,1]==index[:,:,:,0])).sum())]

def get_book(mo):
    path=folder/"windows"
    key=utc(mo.start)[:7]
    index,curve=[np.load(path/(key+"-"+suffix+".npy"),mmap_mode="r",allow_pickle=False) for suffix in ("index","curve")]
    assert index.shape[0]==(mo.end-mo.start)//3600 and curve.shape[1]==3
    return index,curve

if __name__=="__main__":
    begin,end=map(timestamp,sys.argv[1:3])
    jobs=read(folder/"input.json")
    data=[]
    for t,b in month_edges(begin,end):
        data.append(compile_book(t,b,jobs))
        print("built",*data[-1],flush=True)
    write_csv(folder/(sys.argv[3]+".csv"),["月份","成交段数","已核验买卖方向的分钟数","没有同向成交的分钟数"],data)
    print("finish",len(data),np.sum(np.array([v[1:] for v in data]),axis=0))

