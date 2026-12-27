from timing import *
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
LAYERS=(CONTROL,"7日线性")
def components(x,edge,spacing,delay,cold):
    indices=np.arange(len(x))
    start=np.minimum(indices,edge) if cold else np.zeros(len(x),dtype=int)
    return x[np.maximum(start,indices-(indices-edge)%spacing-delay)]
def variant(p,ner,score,first,lag,spacing,dynamic,cold):
    edge=first-1-lag
    shares=[]
    net=[]
    for delay in range(0,48,spacing):
        signal=components(ner,edge,spacing,delay,cold)
        change=components(score,edge,spacing,delay,cold)
        fraction=.25+.25*np.clip(change/.02,-1.,1.) if dynamic else np.full((len(p),1),.25)
        shares.append(fraction)
        net.append(fraction*signal)
    allocation=np.mean(shares,axis=0)
    one=(1-allocation)*p
    two=np.mean(net,axis=0)
    target=one+two
    nominal=(np.abs(one)+np.abs(two)).sum(1,keepdims=True)
    scale=nominal/np.maximum(np.abs(target).sum(axis=1,keepdims=True),1.e-9)
    return np.clip(target*scale,-.25,.25),allocation

def research(mo,name,phase,lag,funding,rules,verify):
    panel=mo.view.panel
    m=mo.models[name]
    raw=mo.neutral[name]
    first=mo.initial+phase
    base=first_plan(mo,name,phase,lag)
    score=shadow(panel,raw,lag)[7]
    for rule in rules:
        if rule in LAYERS:
            yield from graded(mo,name,phase,lag,funding,[rule],verify)
            continue
        spacing,method,usage=rule.split('-')
        first_step=int(spacing)
        target,share=variant(base,raw,score,first,lag,first_step,method=='动态',usage=='空仓')
        result=finalize(panel,target,m,first,lag)
        age=share[first-1-lag:len(share)-1-lag:first_step]
        yield rule,result,np.array([len(age),int((age>.250001).sum()),int((age<.249999).sum()),age.sum()])

OPTIONS=(*LAYERS,*[f"{x}-{style}-{entry}" for style in ("固定","动态") for entry in ("历史","空仓") for x in (24,12,6)])
BANDS=[("full",timestamp("2022-01-01"),timestamp("2026-12-25"))]+DESIGN+COMPARE
def worker(piece):
    phases,rules,extra=piece
    return collect("2022-01-01","2026-12-25",BANDS,phases,rules,NAMES,extra,research)

def stacked(prefix,phases,rules):
    jobs=[(phases[k::4],rules,k==0)for k in range(4)]
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context("spawn")) as pool:
        rows=sum(pool.map(worker,jobs),[])
    assert len(rows)==len(BANDS)*len(NAMES)*len(rules)*(len(phases)+2)
    write(prefix,rows)
if __name__=="__main__":
    stacked("layers",EXPLORE,OPTIONS)

