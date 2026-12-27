from dataclasses import replace
from collections import defaultdict
import csv,sys
from vintages import *

CHOSEN=(CONTROL,"7日线性","6-动态-历史","12-动态-历史","6-固定-历史")
RISKS=("原条件","本金上限1万","不持有三种历史剧烈波动合约","市场成交量降低60%","报价与冲击成本上调","信号延后一小时")
CALENDAR=[("五年","full",0),("2025年以来","validation",36),("2026年","2026",48),("近85天","latest",57)]

def run_cases(assigned):
    current=defaultdict(PathResult)
    for t,mo in enumerate(timeline("2022-01-01","2026-12-25")):
        p=mo.view.panel
        funding=funding_bps(p)
        capped=replace(mo,models={k:dict(v,reinvest=False)for k,v in mo.models.items()})
        lower=replace(mo,view=replace(mo.view,volume=mo.view.volume*.4))
        skip=np.isin(p.symbols,("LABUSDT","LUNAUSDT","EVAAUSDT"))
        for name in NAMES:
            for phase in assigned:
                for lag in (1,2):
                    scenarios=RISKS[:-1] if lag==1 else RISKS[-1:]
                    for label,values,cnt in research(mo,name,phase,lag,funding,CHOSEN,True):
                        for risk in scenarios:
                            frame=lower if risk==RISKS[3] else capped if risk==RISKS[1] else mo
                            target=values
                            if risk==RISKS[2] and skip.any():
                                target=values.copy()
                                target[:,skip]=0.
                            cost=STRESS if risk==RISKS[4] else STD
                            for title,period,start in CALENDAR:
                                if t<start:continue
                                state=current[name,phase,label,risk,title,period]
                                state.step(frame,name,phase,lag,cost,target,cnt)
        if not t%6:
            print(assigned[0],t,len(current),flush=True)
    rows=[]
    for (name,phase,label,risk,title,period),state in current.items():
        m=state.metrics()
        if label==CONTROL and risk==RISKS[0]:
            ref=load_ref(name,period)[str(phase)]
            assert abs(m[1]-ref['usdt_per_hour'])<1e-7
        rows.append([title,name,phase,label,risk,*m])
    return rows
def summarize_stress(rows):
    grouped=defaultdict(dict)
    for row in rows:
        grouped[row[0],row[1],row[3],row[4]][row[2]]=row
    report=[]
    for (period,name,label,risk),sample in grouped.items():
        ref=grouped[period,name,CONTROL,risk]
        assert set(sample)==set(range(144))
        controls=[sample[k][6]-ref[k][6]for k in sample]
        v=np.asarray([r[6]for r in sample.values()])
        cash=np.asarray([r[13]for r in sample.values()])
        med=np.median
        report.append([period,name,label,risk,len(v),med(v),med(controls),sum(x>1e-8 for x in controls),min(v),max(r[7]for r in sample.values()),sum(bool(r[15])for r in sample.values()),med(cash),med(v*10000./cash),med([r[9]for r in sample.values()]),med([r[11]/r[5]for r in sample.values()]),med([r[12]/r[5]for r in sample.values()])])
    write_csv(OUT/"layer-stress.csv",["区间","基础模型","仓位方案","情景","调仓时点数","每小时净收益中位数","较原策略每小时净增益中位数","优于原策略起点数","最低每小时","最差回撤 %","净值耗尽时点数","平均名义持仓中位数","每万名义持仓每小时净收益中位数","最佳三日归零每小时中位数","每小时交易成本中位数","每小时资金费支出中位数"],sorted(report))
    write_csv(OUT/"layer-stress-detail.csv",["区间","基础模型","启动小时","仓位方案","情景",*DETAIL[6:]],sorted(rows))
    print("finish",len(rows),len(report))
if __name__=="__main__":
    n=int(sys.argv[1])
    jobs=[tuple(range(i,144,n))for i in range(n)]
    with ProcessPoolExecutor(max_workers=n,mp_context=get_context("spawn")) as executor:
        raw=sum(executor.map(run_cases,jobs),[])
    summarize_stress(raw)

