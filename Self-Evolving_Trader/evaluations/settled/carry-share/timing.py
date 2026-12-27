from study import *
from functools import lru_cache

ROLL=(CONTROL,"固定12.5%","固定0%","72小时双向10基点","168小时双向10基点","72小时线性调整","7日强弱","14日强弱","7日减仓","14日减仓","7日增强","14日增强","7日线性","14日线性","7日反向","14日反向")
def shadow(panel,neutral,lag):
    size=48
    history=np.zeros(len(neutral))
    c=np.cumsum(panel.funding,axis=0)
    done=np.arange(size+lag,len(history))
    entry=done-(size-1)
    begin=panel.open[entry]
    gross=panel.close[done]-begin-(c[done]-c[entry])
    earned=neutral[entry-1-lag]*np.clip(gross/begin,-.2,.2)
    history[done]=earned.sum(axis=1)-.002
    path=history.cumsum()
    return {n:changes(path,24*n)[:,None]/(24*n) for n in (7,14)}
def adaptive_shares(label,levels,first,lag,base,ner,funding):
    if '日' not in label:
        return shares(base,ner,funding,first,lag,label)
    n=int(label.split("日")[0])
    smooth=hold(levels[n],first,lag,48)
    up=smooth>.005
    down=smooth<-.005
    if label.endswith("反向"):
        up,down=down,up
    if label.endswith("减仓"):
        up=np.zeros_like(up)
    if label.endswith("增强"):
        down=np.zeros_like(down)
    if label.endswith("线性"):
        return .25+.25*np.clip(smooth/.02,-1.,1.)
    return np.where(up,.50,np.where(down,.125,.25))

def graded(mo,name,phase,lag,funding,rules,verify):
    first=mo.initial+phase
    m=mo.models[name]
    p=mo.view.panel
    primary=first_plan(mo,name,phase,lag)
    raw=mo.neutral[name]
    ner=hold(raw,first,lag,m['neutral']['stride'])
    levels=shadow(p,raw,lag)
    for label in rules:
        fraction=adaptive_shares(label,levels,first,lag,primary,ner,funding)
        values=finalize(p,blend(primary,ner,fraction),m,first,lag)
        if label==CONTROL and verify:
            ref,cadence=mo.plan(name,phase,lag)
            assert cadence==6 and np.max(abs(ref-values))<1.e-10
        ix=slice(first-1-lag,len(values)-1-lag,48)
        used=fraction[ix]
        counts=np.array([len(used),sum((used>.250001).ravel()),sum((used<.249999).ravel()),used.sum()])
        yield label,values,counts

if __name__=="__main__":
    write('momentum-design',collect('2022-01-01','2025-01-01',DESIGN,EXPLORE,ROLL,NAMES,True,graded))

