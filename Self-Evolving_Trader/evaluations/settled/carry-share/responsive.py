from consensus import *
from sim.exposure_guard import limit_reversal
from sim.net_rate import factors,signals
from sim.ridge_signal import protected
from sim.validate_accounts import load_models

MODELS=(REFERENCE,"空头25%","多空25%","两组各12.5%","72小时跟随空头","72小时跟随多空","72小时择优","168小时择优","两窗口确认","两窗口确认逆向","168小时反转","72小时反转")
def adjusted_gain(pnl,phase,window):
    left=np.arange(len(pnl))+1-window
    values=np.zeros(len(pnl))
    use=left>=phase
    stops=np.arange(len(pnl))[use]+1
    total=np.r_[0.,np.cumsum(pnl)]
    risk=np.r_[0.,np.cumsum(pnl**2)]
    val=total[stops]-total[left[use]]
    denominator=np.sqrt(np.maximum(1.,risk[stops]-risk[left[use]]))
    values[use]=val/denominator
    return values
def choose(ref,alternative,other,relative1,relative2,mode,active):
    zero=np.zeros(len(ref))
    ua,ub=zero,zero
    c1,c2=relative1;v1,v2=relative2
    h=lambda x:.25*np.clip(x-.25,0.,1.)
    if mode==MODELS[1]:ua=zero+.25
    if mode==MODELS[2]:ub=zero+.25
    if mode==MODELS[3]:ua=ub=zero+.125
    if mode==MODELS[4]:ua=h(c1)
    if mode==MODELS[5]:ub=h(v1)
    if mode in MODELS[6:]:
        if mode==MODELS[6]:short,neutral=c1,v1
        elif mode==MODELS[7]:short,neutral=c2,v2
        elif mode==MODELS[8]:short,neutral=np.minimum(c1,c2),np.minimum(v1,v2)
        elif mode==MODELS[9]:short,neutral=np.minimum(-c1,-c2),np.minimum(-v1,-v2)
        elif mode==MODELS[10]:short,neutral=-c2,-v2
        else:short,neutral=-c1,-v1
        ua=np.where(short>neutral,h(short),0.)
        ub=np.where(neutral>=short,h(neutral),0.)
    ua=np.where(active,ua,0.)[:,None]
    ub=np.where(active,ub,0.)[:,None]
    w=ref*(1-ua-ub)+alternative*ua+other*ub
    assert np.all(abs(w).sum(1)<=1.00000001)and np.max(abs(w))<=0.2500001
    return w
class Response:
    def __init__(self):
        self.month=None
        _,self.templates=load_models(E/"live/aligned/evidence/d26-03",["ridge-short","rate"])
    def reset(self,mo):
        self.month=mo.start
        self.models={k:configure(v,dict(hours=168,clip=.2,cost_bps=20.,sensitivity=.02,spacing=6))for k,v in mo.models.items()}
    def __call__(self,mo,name,phase,lag,funding,rules,verify):
        if self.month!=mo.start:self.reset(mo)
        m=self.models[name]
        first=mo.initial+phase
        base,cadence=execution(mo.view,mo.initial,phase,lag,m,None,mo.inputs,mo.previous[name],mo.alternative[name],mo.neutral[name])
        p=mo.view.panel
        bench=replace(mo,models={**self.templates,name:dict(m,reinvest=False)})
        rule=self.templates["ridge-short"]["spec"]["members"][0]
        short=protected(mo.inputs,first,lag,rule)
        neutral=hold(mo.neutral[name],first,lag,48)
        control=bench.settle(name,phase,lag,STD,10000.,(base,6))[0]
        a=bench.settle("ridge-short",phase,lag,STD,10000.,(short,6))[0]
        b=bench.settle("rate",phase,lag,STD,10000.,(neutral,48))[0]
        scores=[]
        for pnl in (a,b):
            scores.append([np.r_[np.zeros(mo.initial),adjusted_gain(pnl-control,phase,h)]for h in (72,168)])
        active=(base.sum(axis=1)<-.05)
        for label in rules:
            if label==REFERENCE:
                yield label,base,np.zeros(4)
                continue
            mark=choose(base,short,neutral,scores[0],scores[1],label,active)
            restricted=limit_reversal(p,mark,first,lag,m["short_guard"])
            target=np.where(active[:,None],restricted,base)
            yield label,target,np.zeros(4)
def subset(args):
    group,n=args
    return collect('2022-01-01','2026-12-25',WINDOWS,tuple(range(group,144,n)),MODELS,NAMES,group==0,Response())
def evaluate(workers):
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        rows=sum(pool.map(subset,[(i,workers)for i in range(workers)]),[])
    prior=list(csv.reader((OUT/"phase-shares-detail.csv").open(encoding='utf-8-sig')))[1:]
    known={(r[0],r[1],r[4]):r for r in prior if r[5]=="6-动态-历史"}
    assert len(rows)==len(known)*len(MODELS)
    groups=defaultdict(dict)
    for r in rows:
        name,term,_,_,anchor,rule=r[:6]
        if rule==REFERENCE:
            earlier=known[name,term,anchor]
            for field in (7,8,14):
                assert np.isclose(float(earlier[field]),r[field],rtol=1.e-8,atol=1.e-6),(name,term,anchor,earlier[field],r[field])
        groups[name,term,rule][anchor]=r
    result=[]
    for (name,term,rule),detail in sorted(groups.items()):
        base=groups[name,term,REFERENCE]
        records=[detail[str(i)]for i in range(144)]
        med=np.median
        x=np.array([v[7]for v in records])
        diff=np.array([v[7]-base[v[4]][7]for v in records])
        fields=[name,term,rule,med(x),med(diff),sum(diff>1.e-8),min(x),max(v[8]for v in records),sum(bool(v[16])for v in records),med([v[10] for v in records]),med([v[14] for v in records]),detail["stress"][7],detail["later"][7],detail["0"][7],med([v[12]/v[6]for v in records])]
        result.append(fields)
    write_csv(OUT/"allocation-detail.csv",DETAIL[:17],[v[:17]for v in rows])
    write_csv(OUT/"allocation.csv",["基础模型","时段","资金分配方式","每小时净收益中位数","每小时配对增益中位数","高于原方案启动数","最差每小时","最差最大回撤 %","净值耗尽启动数","最佳三日按零计每小时中位数","平均名义持仓中位数","成本提高后整点启动每小时","信号延后一小时每小时","整点启动每小时","交易成本每小时中位数"],result)
    print("finish",len(rows),len(result),flush=True)
if __name__=="__main__":evaluate(int(sys.argv[1]))

