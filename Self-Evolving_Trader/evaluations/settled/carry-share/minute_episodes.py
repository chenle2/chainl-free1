from extreme_history import *
from marked_guard import intrabar
def measure(mo, name, plan, phase, start, table, method, variant, blocked):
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
    receipts = np.zeros((len(f.time)-first,len(f.symbols),11))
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
        receipts,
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
    return path, np.r_[x[2], x[3], x[4], x[5], tape], receipts



from pathlib import Path
from sim.rate_audit import write_csv
from sim.live_table import aggregate
from sim.basket import timestamp
from collections import Counter
import hashlib
import csv
def replay(job):
    part,workers,quick=job
    selected={"adaptive-6h-"+n:lineup()["adaptive-6h-"+n]for n in NAMES}
    extremes=dict(MARKS)
    for d in ("2022-05-11","2022-05-12"):extremes[timestamp(d)]=E/"extreme"
    stop=timestamp("2026-12-25") if not quick else timestamp("2022-03-01")
    start=timestamp("2022-01-01")
    variants=[CONTROL,"单币盈利10%回落5%","单币盈利20%回落10%"]
    accounts={}
    interventions=[]
    months=[]
    days=[]
    for mo in periods(POOL,CACHE,selected,start,stop,extremes):
        book=dataset(mo)
        if mo.stress:
            book=np.array(book,copy=True)
            for date,quotes in mo.stress.items():
                first=(date-mo.start)//3600
                marks=quotes.reshape(24,60,20,3)
                book[first:first+24,:,:,3]=np.maximum(book[first:first+24,:,:,3],marks[:,:,:,0])
                book[first:first+24,:,:,4]=np.minimum(book[first:first+24,:,:,4],marks[:,:,:,1])
        actual,unused=alternate_source(mo,book)
        for name in selected:
            for phase in range(part,144,workers):
                plan=mo.plan(name,phase,1)
                for compounding in (True,False):
                    initial=mo.start+phase*3600
                    for rule in variants:
                        key=(name,phase,compounding,rule)
                        capital=accounts.get(key,10000.) if compounding else 10000.
                        path,totals,events=measure(actual,name,plan,phase,capital,book,rule,"常规",np.zeros_like(unused))
                        assert totals[-1]==0,(name,phase,rule,mo.start)
                        selected_events=np.argwhere(events[:,:,0]>0)
                        assert len(selected_events)==int(totals[4]) and abs(events[:,:,7].sum()-totals[7])<1.e-6
                        assert int(events[:,:,10].sum())==int(totals[5])
                        accounts[key]=capital+float(path.sum())
                        daysums=path.reshape(-1,24).sum(1)
                        prior=capital+np.r_[0.,np.cumsum(daysums)[:-1]]
                        months.append([name,phase,"连续" if compounding else "月初重置",rule,utc(mo.start)[:7],len(path),capital,float(path.sum()),float(path.mean()),totals[0],totals[1],int(totals[4]),totals[7],totals[13]/len(path),totals[9]])
                        if compounding:
                            days.append((name,phase,rule,mo.start,daysums/prior))
                        for i,j in selected_events:
                            x=events[i,j]
                            first_fill=int(initial+x[8]*60) if x[8] else None
                            last_fill=int(initial+x[9]*60) if x[9] else None
                            trigger=int(initial+x[0]*60)
                            if first_fill is not None:assert trigger+60<=first_fill<=last_fill
                            if not compounding:continue
                            interventions.append([name,phase,rule,utc(trigger),mo.view.panel.symbols[j],x[1],x[2],x[3],x[4],x[5],x[6],x[7],utc(first_fill) if first_fill else '',utc(last_fill)if last_fill else '',int(x[10])])
    print('part',part,len(interventions),len(months),flush=True)
    return months,interventions,days
def main(n,stem,quick):
    jobs=[(i,n,quick)for i in range(n)]if not quick else[(0,144,True)]
    results=[replay(jobs[0])] if quick else ProcessPoolExecutor(max_workers=n,mp_context=get_context("spawn")).map(replay,jobs)
    aggregation=[]
    changes=[]
    ratios=defaultdict(list)
    for months,orders,days in results:
        aggregation.extend(months)
        changes.extend(orders)
        for model,phase,rule,stamp,path in days:
            ratios[model,phase,rule].append(path)
    folder=OUT/"minute-events";folder.mkdir(exist_ok=True)
    write_csv(folder/(stem+"-months.csv"),["模型","启动小时","资金","规则","月份 UTC","小时数","月初本金","本月净收益","每小时净收益","成本","资金费支出","触发次数","提前退出成本","平均仓位","未完成减仓名义额"],sorted(aggregation))
    write_csv(folder/(stem+"-exits.csv"),["模型","启动小时","规则","触发 UTC","标的","持仓数量","本期开始参考价","有利方向最大变化","触发时价格","已退出的原持仓数量","有符号名义额","交易费用","首笔 UTC","末笔 UTC","执行分钟数"],sorted(changes))
    ordered=sorted(ratios)
    np.savez_compressed(folder/(stem+'-daily.npz'),labels=np.asarray(ordered),returns=np.stack([np.concatenate(ratios[k])for k in ordered]))
    print("finish",stem,len(aggregation),len(changes),len(ordered),flush=True)
if __name__=="__main__":main(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]))

