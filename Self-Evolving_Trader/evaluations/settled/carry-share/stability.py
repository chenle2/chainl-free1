from timing import *
from functools import lru_cache
CONTROL_VARY=(CONTROL,"7日线性","5日线性","9日线性","收益截断10%","收益截断30%","预估成本10基点","预估成本30基点","斜率100基点","斜率300基点","一半幅度")
def perturb(panel,neutral,lag):
    n=48
    idx=np.arange(n+lag,len(neutral))
    start=idx-n+1
    cash=panel.funding.cumsum(axis=0)
    base=panel.open[start]
    total=(panel.close[idx]-base-cash[idx]+cash[start])/base
    masks={}
    for cap in (.1,.2,.3):
        path=np.zeros(len(neutral))
        path[idx]=(neutral[start-1-lag]*np.clip(total,-cap,cap)).sum(axis=1)-.002
        for d in ((5,7,9) if cap==.2 else (7,)):
            masks[cap,d]=changes(path.cumsum(),24*d)[:,None]/(24*d)
    recent=masks[.2,7]
    return {"7日线性":recent,"5日线性":masks[.2,5],"9日线性":masks[.2,9],"收益截断10%":masks[.1,7],"收益截断30%":masks[.3,7],"预估成本10基点":recent+.001,"预估成本30基点":recent-.001,"斜率100基点":recent*2,"斜率300基点":recent*2/3,"一半幅度":recent}
def perturbation(mo,name,phase,lag,funding,rules,verify):
    first=mo.initial+phase
    m=mo.models[name]
    p=mo.view.panel
    base=first_plan(mo,name,phase,lag)
    n=mo.neutral[name]
    ner=hold(n,first,lag,m['neutral']['stride'])
    paths=perturb(p,n,lag)
    for label in rules:
        level=.125 if label=="一半幅度" else .25
        fraction=.25+level*np.clip(hold(paths[label],first,lag,48)/.02,-1.,1.) if label!=CONTROL else np.full((len(n),1),.25)
        values=finalize(p,blend(base,ner,fraction),m,first,lag)
        if label==CONTROL and verify:
            ref,cadence=mo.plan(name,phase,lag)
            assert cadence==6 and np.max(abs(ref-values))<1.e-10
        if label=="7日线性":
            assert np.max(abs(fraction-adaptive_shares(label,shadow(p,n,lag),first,lag,base,ner,funding)))<1e-10
        used=fraction[first-1-lag:len(values)-1-lag:48]
        yield label,values,np.array([len(used),sum((used>.250001).ravel()),sum((used<.249999).ravel()),used.sum()])
def test():
    windows=DESIGN+COMPARE+[("full",timestamp("2022-01-01"),timestamp("2026-12-25"))]
    write("stability",collect("2022-01-01","2026-12-25",windows,EXPLORE,CONTROL_VARY,NAMES,True,perturbation))
if __name__=="__main__":
    test()

