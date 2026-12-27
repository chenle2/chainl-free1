from extreme_history import *
from gates_core import intrabar
from collections import defaultdict
import csv,sys
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
from sim.basket import utc,timestamp
def simulate(mo, name, plan, phase, start, table, method, variant, blocked, permitted):
    a = mo.view
    f = a.panel
    m = mo.models[name]
    first = mo.initial + phase
    w, stride = plan
    assert stride == 6
    scenario, wait, cap = VARIANTS[variant]
    tape = np.zeros(12)
    limit = np.inf if m.get("reinvest") else m["capital"]
    lag = m["lag_hours"]
    x = intrabar(
        f.open,
        f.close,
        a.volume,
        f.funding,
        np.broadcast_to(f.ticks, f.open.shape),
        a.step,
        a.minimum,
        a.min_amount,
        a.live,
        w,
        first,
        stride,
        start,
        limit,
        scenario.spread,
        scenario.slippage,
        scenario.commission,
        lag,
        m["threshold"],
        0.0025,
        0.25,
        (0.0, False, 1, lag, 0.0),
        np.empty((0, 0)),
        table,
        mo.initial,
        tape,
        wait,
        CHECKS[method],
        cap,
        blocked,
        permitted,
    )
    path = np.r_[np.zeros(phase), x[0]]
    assert x[6] <= 1.0001 and np.isfinite(path).all()
    if method == CONTROL:
        rp, meta, _, cut = mo.settle(name, phase, lag, scenario, start, plan)
        assert len(path) == len(rp)
        safe = min(cut, (int(tape[11]) - 1) // 60 + phase if tape[11] else len(rp))
        np.testing.assert_allclose(rp[:safe], path[:safe], atol=1.0e-7, rtol=1.0e-10)
        if safe == len(rp):
            np.testing.assert_allclose(meta[1:], x[1:8], rtol=1.0e-10, atol=1.0e-7)
        assert not tape[0] and not tape[1]
    return path, np.r_[x[2], x[3], x[4], x[5], tape]



def gate(mo,table,phase):
    p=mo.view.panel
    bars=table[:,:,:,0]
    n=len(bars)
    long=np.zeros((n,60,2),dtype='bool')
    few=long.copy()
    for r in range(phase,n,6):
        upper=min(n,r+6)
        open_=p.open[r+mo.initial]
        reliable=mo.view.live[r+mo.initial:upper+mo.initial]
        rel=bars[r:upper]/open_-1.
        valid=reliable[:,None,:] & (table[r:upper,:,:,2]>0)
        for pos,d in enumerate((-1.,1.)):
            moving=((d*rel>.05)&valid).sum(axis=2)
            shock=((d*rel>.10)&valid).sum(axis=2)
            long[r:upper,:,pos]=np.maximum.accumulate((moving>=10).ravel()).reshape(-1,60)
            few[r:upper,:,pos]=np.maximum.accumulate((shock>=3).ravel()).reshape(-1,60)
    tick=mo.start+np.arange(1,n*60+1).reshape(-1,60,1)*60
    omit=tick//86400!=timestamp("2025-10-10")//86400
    exclude=omit & (tick//86400!=timestamp("2023-12-31")//86400)
    full=np.ones_like(long)
    return {"维持仓位":full,"常规止盈":full,"跳过首要日期":full&omit,"跳过两个日期":full&exclude,
            "十个币同向超5%":long,"三个币同向超10%":few,"跳过两个日期且十个币同向超5%":long&exclude,"跳过两个日期且三个币同向超10%":few&exclude}

def test(options):
    index,step,quick=options
    members={"adaptive-6h-"+n:lineup()["adaptive-6h-"+n]for n in NAMES}
    checks=dict(MARKS)
    for d in ("2022-05-11","2022-05-12"):checks[timestamp(d)]=E/"extreme"
    paths={}
    for source in periods(POOL,CACHE,members,timestamp("2022-01-01"),timestamp("2026-12-25" if not quick else "2022-02-01"),checks):
        table=dataset(source)
        if source.stress:
            table=table.copy()
            for t,values in source.stress.items():
                idx=(t-source.start)//3600
                marks=values.reshape(24,60,20,3)
                table[idx:idx+24,:,:,3]=np.maximum(table[idx:idx+24,:,:,3],marks[:,:,:,0])
                table[idx:idx+24,:,:,4]=np.minimum(table[idx:idx+24,:,:,4],marks[:,:,:,1])
        mo,_=alternate_source(source,table)
        blocked=np.zeros(len(table),np.bool_)
        for ph in range(index,144,step):
            gates=gate(mo,table,ph)
            for symbol in members:
                procedure=source.plan(symbol,ph,1)
                for label,usable in gates.items():
                    key=(symbol,ph,label)
                    state=paths.setdefault(key,dict(continue_cash=1.e4,prior=1.e4,standalone=[],all=[],strikes=0,fees=0.,volume=0.))
                    method=CONTROL if label=="维持仓位" else "单币盈利20%回落10%"
                    path,s=simulate(mo,symbol,procedure,ph,state['continue_cash'],table,method,"常规",blocked,usable)
                    assert not s[-1],(key,utc(mo.start))
                    state["continue_cash"]+=path.sum()
                    state["all"].append(path)
                    state["strikes"]+=s[4];state["fees"]+=s[7];state["volume"]+=s[13]
                    if label.startswith("跳过"):continue
                    segment,q=simulate(mo,symbol,procedure,ph,10000.,table,method,"常规",blocked,usable)
                    assert not q[-1]
                    state["standalone"].append(float(segment.sum()))
    records=[]
    for (name,phase,label),values in paths.items():
        curve=np.concatenate(values['all'])
        metrics=rate_summary(curve,1.e4)
        fresh=values['standalone']
        cashrates=[sum(fresh[j:k])/hours for j,k,hours in ((0,60,43656),(36,60,17352),(48,60,8592),(57,60,2040))] if len(fresh)==60 else [None]*4
        records.append([name,phase,label,metrics['usdt_per_hour'],metrics['max_dd_pct'],values["strikes"],values['fees'],values["volume"]/len(curve),*cashrates])
    print('part',index,len(records),flush=True)
    return records
def main(n,quick):
    table=[]
    if quick:
        print(test((0,144,True))[:1])
        return
    old=list(csv.reader((OUT/"long-trail-detail.csv").open(encoding="utf-8-sig")))[1:]
    prev={(r[0],int(r[1]),r[4]):float(r[6])for r in old if r[2]=="常规"and r[3]=="逐笔源"}
    with ProcessPoolExecutor(max_workers=n,mp_context=get_context("spawn"))as pool:
        for records in pool.map(test,[(i,n,False)for i in range(n)]):
            table.extend(records)
    summary=[]
    collected=defaultdict(dict)
    for r in table:
        if r[2]in(CONTROL,"常规止盈"):
            m=r[2] if r[2]==CONTROL else "单币盈利20%回落10%"
            assert abs(prev[r[0],r[1],m]-r[3])<1.e-7
        collected[r[0],r[2]][r[1]]=r
    for (name,label),points in collected.items():
        assert len(points)==144
        med=lambda col:np.median([v[col]for v in points.values()])if points[0][col]is not None else None
        gains=[v[3]-collected[name,CONTROL][j][3]for j,v in points.items()]
        summary.append([name,label,med(3),np.median(gains),sum(d>1.e-7 for d in gains),max(v[4]for v in points.values()),med(5),med(6),med(7),*[med(k)for k in range(8,12)]])
    write_csv(OUT/"gated-exits.csv",["模型","退出条件","五年连续每小时中位数","配对每小时增益中位数","高于原策略的时点数","最差回撤 %","触发次数中位数","退出成本中位数","平均持仓额中位数","每月重置五年均值的中位数","每月重置2025年起均值中位数","每月重置2026年均值中位数","每月重置近85天均值中位数"],sorted(summary))
    write_csv(OUT/"gated-paths.csv",["模型","起始相位","方式","五年每小时","最大回撤 %","触发次数","费用","平均持仓","重置全部","重置2025起","重置2026","重置85天"],sorted(table))
    print("finish",len(table),len(summary))
if __name__=="__main__":main(int(sys.argv[1]),int(sys.argv[2]))

