from responsive import *
from sim.start_dates import starts
from functools import partial

ADDED='72小时跟随多空'
CANDIDATES={REFERENCE:None,ADDED:(72,.25,.25),"两天":(48,.25,.25),"四天":(96,.25,.25),"五天":(120,.25,.25),"半额":(72,.125,.25),"增加一半":(72,.375,.25),"较低门槛":(72,.25,0.),"较高门槛":(72,.25,.50)}
def series(mo,name,phase,lag,compare,check):
    if compare.month!=mo.start:compare.reset(mo)
    spec=compare.models[name]
    first=mo.initial+phase
    raw,cadence=execution(mo.view,mo.initial,phase,lag,spec,None,mo.inputs,mo.previous[name],mo.alternative[name],mo.neutral[name])
    assert cadence==6
    reference=replace(mo,models={**compare.templates,name:dict(spec,reinvest=False)})
    neutral=hold(mo.neutral[name],first,lag,48)
    x=reference.settle(name,phase,lag,STD,10000.,(raw,6))[0]
    n=reference.settle("rate",phase,lag,STD,10000.,(neutral,48))[0]
    relative=n-x
    active=raw.sum(axis=1)<-.05
    if check:
        base=next(compare(mo,name,phase,lag,{},[ADDED],True))[1]
    for label,args in CANDIDATES.items():
        if args is None:
            yield label,raw,0.
            continue
        span,limit,minimum=args
        score=np.r_[np.zeros(mo.initial),adjusted_gain(relative,phase,span)]
        scale=limit*np.clip(score-minimum,0.,1.)*active
        blend=raw*(1.-scale[:,None])+neutral*scale[:,None]
        target=limit_reversal(mo.view.panel,blend,first,lag,spec['short_guard'])
        target=np.where(active[:,None],target,raw)
        if label==ADDED and check:
            np.testing.assert_allclose(target,base,atol=1.e-12,rtol=1.e-10)
        change=float(np.sum(scale[first-1-lag:len(scale)-lag-1:6]>1.e-9))
        yield label,target,change

def selected(job):
    phase,frozen=job
    limits=WINDOWS
    calendar=[(str(n)+"m-"+utc(l)[:7],l,r)for n,l,r in starts(timestamp("2022-01-01"),timestamp("2026-12-01"),[1,3,6,12])] if phase==0 and not frozen else []
    compare=Response()
    active=defaultdict(PathResult)
    hit=defaultdict(float)
    for mo in timeline('2022-01-01','2026-12-25'):
        used=replace(mo,models={k:dict(v,reinvest=False)for k,v in mo.models.items()})if frozen else mo
        same=[x for x,l,r in limits if l<=mo.start and mo.end<=r]
        extra=[x for x,l,r in calendar if l<=mo.start and mo.end<=r]
        scenarios=[("常规",STD,1),("延迟",STD,2),("高成本",STRESS,1)]
        for name in NAMES:
            for scenario,cost,lag in scenarios:
                for label,weights,changes in series(mo,name,phase,lag,compare,scenario=="常规"):
                    for period in same+(extra if label in (REFERENCE,ADDED)else[]):
                        key=name,phase,"上限一万"if frozen else"再投入",period,scenario,label
                        active[key].step(used,name,phase,lag,cost,weights,np.zeros(4))
                        hit[key]+=changes
    rows=[[*key,*path.metrics()[:11],hit[key]]for key,path in active.items()]
    print("progress",phase,frozen,len(rows),flush=True)
    return rows
def run():
    with ProcessPoolExecutor(max_workers=16,mp_context=get_context("spawn"))as pool:
        rows=sum(pool.map(selected,[(p,m)for p in EXPLORE for m in (False,True)]),[])
    doc=["模型","调仓相位","资金配置","起始情景","回放方式","规则",*DETAIL[6:17],"调仓时择优次数"]
    write_csv(OUT/"relative-full.csv",doc,rows)
    points=[v for v in rows if 'm-' not in v[3]]
    table=defaultdict(dict)
    for r in points:
        table[r[0],r[2],r[3],r[4],r[5]][r[1]]=r
    result=[]
    for key,items in sorted(table.items()):
        anchor=table[(*key[:4],REFERENCE)]
        d=[v[7]-anchor[k][7] for k,v in items.items()]
        intervals=list(items.values())
        result.append([*key,len(d),np.median([r[7] for r in intervals]),np.median(d),np.mean(d),sum(v>1.e-7 for v in d),max(r[8] for r in intervals),np.median([r[14] for r in intervals]),np.median([r[17]for r in intervals])])
    write_csv(OUT/"relative-sensitivity.csv",["模型","资金配置","时期","执行情景","规则","启动时点数","每小时收益中位数","配对增益中位数","配对增益均值","胜过原规则的启动数","最差最大回撤 %","平均仓位中位数","触发次数中位数"],result)
    actual=[v for v in rows if "m-" in v[3]]
    groups=defaultdict(dict)
    for r in actual:groups[r[0],r[3].split('-')[0],r[4]][r[5],r[3]]=r
    summary=[]
    for key,full in sorted(groups.items()):
        base=[v for (rule,_),v in full.items() if rule==REFERENCE]
        paired=[full[ADDED,r[3]]for r in base]
        diffs=[p[7]-r[7]for p,r in zip(paired,base)]
        summary.append([*key,len(base),np.median([r[7]for r in base]),np.median([p[7]for p in paired]),np.median(diffs),sum(p[7]*p[6]-r[7]*r[6]for p,r in zip(paired,base))/sum(r[6]for r in base),sum(v>1.e-7 for v in diffs),max(r[8]for r in base),max(p[8]for p in paired)])
    write_csv(OUT/"relative-starts.csv",["模型","完整月数","情景","窗口数","原规则每小时中位数","择优后中位数","配对增益中位数","按时长加权每小时增益","增益为正窗口数","原最差回撤 %","调整后最差回撤 %"],summary)
    print("finish",len(rows),len(result),len(summary))
if __name__=="__main__":run()
