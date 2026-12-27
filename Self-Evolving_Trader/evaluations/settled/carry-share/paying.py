from consensus import *
from sim.signals import volatility
OPTIONS=(REFERENCE,"反弹且空头付费","周跌且空头付费","上涨且空头付费","上涨且空头付费减半","付费超过10基点减半","付费超过10基点清空","上涨且付费超过10基点","上涨且付费超过10基点减半","付费超过30基点减半","付费超过30基点清空")
class Drawdown:
    def __init__(self):
        self.month=None
    def __call__(self,mo,name,phase,lag,funding,rules,verify):
        if self.month!=mo.start:
            self.models={k:configure(v,dict(hours=168,clip=.2,cost_bps=20.,sensitivity=.02,spacing=6)) for k,v in mo.models.items()}
            self.month=mo.start
            log=np.log(mo.view.panel.close)
            week=changes(log,168)
            day=changes(log,24)
            risk=volatility(changes(log,1),168)
            charge=changes((mo.view.panel.funding/mo.view.panel.open).cumsum(axis=0),24)
            funded=charge<0.
            pressure=charge<-.001
            red=week<np.log(.85)
            up=day>np.log(1.05)
            self.masks={
                OPTIONS[1]:(funded&red&up,.5),
                OPTIONS[2]:(funded&red&(day>0.),.5),
                OPTIONS[3]:(funded&up,0.),
                OPTIONS[4]:(funded&up,.5),
                OPTIONS[5]:(pressure,.5),
                OPTIONS[6]:(pressure,0.),
                OPTIONS[7]:(pressure&(day>np.log(1.10)),0.),
                OPTIONS[8]:(pressure&(day>np.log(1.10)),.5),
                OPTIONS[9]:(charge<-.003,.5),
                OPTIONS[10]:(charge<-.003,0.)
            }
        p,stride=execution(mo.view,mo.initial,phase,lag,self.models[name],None,mo.inputs,mo.previous[name],mo.alternative[name],mo.neutral[name])
        assert stride==6
        for rule in rules:
            if rule==REFERENCE:
                yield rule,p,np.zeros(4)
                continue
            mask,amount=self.masks[rule]
            w=np.where(mask&(p<0.),amount*p,p)
            assert np.all(np.abs(w)<=np.abs(p)+1.e-10)
            yield rule,w,np.zeros(4)
def subset(args):
    group,n=args
    return collect('2022-01-01','2026-12-25',WINDOWS,tuple(range(group,144,n)),OPTIONS,NAMES,group==0,Drawdown())
def evaluate(workers):
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        rows=sum(pool.map(subset,[(i,workers)for i in range(workers)]),[])
    prior=list(csv.reader((OUT/"phase-shares-detail.csv").open(encoding='utf-8-sig')))[1:]
    known={(r[0],r[1],r[4]):r for r in prior if r[5]=="6-动态-历史"}
    assert len(rows)==len(known)*len(OPTIONS)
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
    write_csv(OUT/"paying-detail.csv",DETAIL[:17],[v[:17]for v in rows])
    write_csv(OUT/"paying-positions.csv",["基础模型","时段","空头承担资金费时的处理方式","每小时净收益中位数","每小时配对增益中位数","高于原方案启动数","最差每小时","最差最大回撤 %","净值耗尽启动数","最佳三日按零计每小时中位数","平均名义持仓中位数","成本提高后整点启动每小时","信号延后一小时每小时","整点启动每小时","交易成本每小时中位数"],result)
    print("finish",len(rows),len(result),flush=True)
if __name__=="__main__":evaluate(int(sys.argv[1]))

