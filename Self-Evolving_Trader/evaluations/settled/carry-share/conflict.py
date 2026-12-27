from consensus import *
class Conflict:
    def __init__(self):
        self.month=None
    def __call__(self,mo,name,phase,lag,funding,rules,verify):
        if self.month!=mo.start:
            self.models={k:configure(v,dict(hours=168,clip=.2,cost_bps=20.,sensitivity=.02,spacing=6))for k,v in mo.models.items()}
            self.month=mo.start
        def base(other):
            w,stride=execution(mo.view,mo.initial,phase,lag,self.models[name],None,mo.inputs,mo.previous[name],mo.alternative[other],mo.neutral[name])
            assert stride==6
            return w
        p=base(name)
        alt=base(next(k for k in NAMES if k!=name))
        threshold=mo.models[name]["threshold"]
        discrepancy=(p*alt<0)&(np.minimum(abs(p),abs(alt))>threshold)
        conflict=discrepancy&(p<0)
        opposite=discrepancy&(p>0)
        for rule in rules:
            if rule==REFERENCE:w=p
            elif rule=="空头减半":w=np.where(conflict,p*.5,p)
            elif rule=="不持有冲突空头":w=np.where(conflict,0.,p)
            elif rule=="不持有冲突多头":w=np.where(opposite,0.,p)
            elif rule=="双方均退出":w=np.where(discrepancy,0.,p)
            elif rule=="取较小规模":w=np.where(discrepancy,np.sign(p)*np.minimum(abs(p),abs(alt)),p)
            elif rule=="冲突仓位减半":w=np.where(discrepancy,p*.5,p)
            else:raise ValueError(rule)
            assert np.all(np.abs(w)<=np.abs(p)+1.e-10)
            yield rule,w,np.zeros(4)

OPTIONS=(REFERENCE,"空头减半","不持有冲突空头","不持有冲突多头","双方均退出","取较小规模","冲突仓位减半")
def subset(args):
    group,n=args
    return collect('2022-01-01','2026-12-25',WINDOWS,tuple(range(group,144,n)),OPTIONS,NAMES,group==0,Conflict())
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
    write_csv(OUT/"conflict-detail.csv",DETAIL[:17],[v[:17]for v in rows])
    write_csv(OUT/"conflict.csv",["基础模型","时段","差异仓位处理方式","每小时净收益中位数","每小时配对增益中位数","高于原方案启动数","最差每小时","最差最大回撤 %","净值耗尽启动数","最佳三日按零计每小时中位数","平均名义持仓中位数","成本提高后整点启动每小时","信号延后一小时每小时","整点启动每小时","交易成本每小时中位数"],result)
    print("finish",len(rows),len(result),flush=True)
if __name__=="__main__":evaluate(int(sys.argv[1]))

