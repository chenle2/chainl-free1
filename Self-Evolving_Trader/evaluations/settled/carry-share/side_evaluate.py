from extreme_history import *
from taker_guard import intrabar
from guard_market import gate
from volume_curve import get_book
from collections import defaultdict
import csv,sys
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
from sim.basket import utc,timestamp
def simulate(mo, name, plan, phase, start, table, method, variant, blocked, permitted, pair):
    a = mo.view
    f = a.panel
    m = mo.models[name]
    first = mo.initial + phase
    w, stride = plan
    assert stride == 6
    scenario, wait, cap = TERMS[variant]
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
        *pair,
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




TERMS={"1分钟1%":(STD,1,.01),"1分钟0.25%":(STD,1,.0025),"5分钟1%":(STD,5,.01),"5分钟0.25%且成本上调":(STRESS,5,.0025)}

def account_set(job):
    worker,total,first,end=job
    selected={"adaptive-6h-"+n:lineup()["adaptive-6h-"+n]for n in NAMES}
    risk=dict(MARKS)
    for day in ("2022-05-11","2022-05-12"):risk[timestamp(day)]=E/"extreme"
    data=defaultdict(lambda:dict(funds=1.e4,trail=[],starts=0,exits=0,paid=0.,remaining=0.,turnover=0.,traded=0.,nominal=0.,floor=1.e4,stop=None))
    for mo in periods(POOL,CACHE,selected,first,end,risk):
        source=dataset(mo)
        if mo.stress:
            source=np.array(source,copy=True)
            for t,m in mo.stress.items():
                i=(t-mo.start)//3600
                levels=m.reshape(24,60,20,3)
                source[i:i+24,:,:,3]=np.maximum(source[i:i+24,:,:,3],levels[:,:,:,0])
                source[i:i+24,:,:,4]=np.minimum(source[i:i+24,:,:,4],levels[:,:,:,1])
        actual,_=alternate_source(mo,source)
        idle=np.zeros(len(source),np.bool_)
        pair=get_book(mo)
        for phase in range(worker,144,total):
            mask=gate(actual,source,phase)
            for name in selected:
                plan=mo.plan(name,phase,1)
                for setting in TERMS:
                    options=[("常态","三个币同向超10%")]
                    if setting in ("1分钟1%","5分钟0.25%且成本上调"):
                        options.extend([("原方案",CONTROL),("两日不触发","跳过两个日期且三个币同向超10%")])
                    for action,rule in options:
                        marker=name,phase,setting,action
                        state=data[marker]
                        method=CONTROL if action=='原方案'else "单币盈利20%回落10%"
                        try:
                            pnl,stats=simulate(actual,name,plan,phase,state['funds'],source,method,setting,idle,mask[rule],pair)
                        except ValueError as exc:
                            raise ValueError((mo.start,marker,str(exc)))
                        assert not stats[-1],(mo.start,marker)
                        state['trail'].append(pnl)
                        state['funds']+=float(pnl.sum())
                        state["starts"]+=int(stats[4])
                        state["exits"]+=int(stats[5])
                        state["paid"]+=float(stats[7])
                        state["remaining"]+=float(stats[9])
                        state["traded"]+=float(stats[6])
                        state["turnover"]+=stats[3]
                        state["nominal"]+=stats[13]
                        state["floor"]=min(state["floor"],stats[11])
    rows=[]
    for (name,phase,setting,action),item in data.items():
        x=np.concatenate(item["trail"])
        stats=rate_summary(x,10000.)
        assert np.isclose(item["funds"],10000+stats["net"],rtol=1.e-10)
        rows.append([name,phase,setting,action,utc(first),utc(end),len(x),stats['usdt_per_hour'],stats['max_dd_pct'],item['starts'],item['exits'],item['traded'],item['paid'],item['remaining'],item['turnover'],item['nominal']/len(x),item['floor']])
    print("part",worker,len(rows),flush=True)
    return rows
def main(count,name,first,end,test):
    if test:
        rows=account_set((0,144,first,end))
    else:
        with ProcessPoolExecutor(max_workers=count,mp_context=get_context("spawn"))as pool:
            rows=sum(pool.map(account_set,[(i,count,first,end)for i in range(count)]),[])
    by=defaultdict(dict)
    for r in rows:by[r[0],r[2],r[3]][r[1]]=r
    result=[]
    for (model,setting,mode),samples in sorted(by.items()):
        base=setting if setting=="5分钟0.25%且成本上调" else "1分钟1%"
        ref=by[model,base,"原方案"]
        assert len(samples)==(1 if test else 144)
        arr=lambda i:np.array([r[i]for r in samples.values()])
        extra=[r[7]-ref[ph][7]for ph,r in samples.items()]
        result.append([model,setting,mode,utc(first),utc(end),len(samples),np.median(arr(7)),np.median(extra),sum(x>1.e-7 for x in extra),min(arr(7)),max(arr(8)),np.median(arr(9)),np.median(arr(11)),np.median(arr(12)),np.median(arr(13)),np.median(arr(15)),min(arr(16))])
    write_csv(OUT/(name+'-detail.csv'),["模型","调仓相位","情景","规则","开始 UTC","截至 UTC","自然小时","净收益每小时","回撤 %","触发次数","退出成交笔数","退出金额","退出费用","未完成金额","累计换手","平均持仓","分钟不利权益下限"],sorted(rows))
    write_csv(OUT/(name+'.csv'),["模型","延迟和参与率","适用情况","开始 UTC","截至 UTC","启动相位数","每小时净收益中位数","对照每小时增益中位数","优于原规则次数","最差每小时","最差回撤 %","触发次数中位数","退出金额中位数","退出费用中位数","未完成金额中位数","平均名义持仓中位数","最低分钟不利估值"],result)
    print("finish",name,len(rows),len(result))
if __name__=="__main__":main(int(sys.argv[1]),sys.argv[2],timestamp(sys.argv[3]),timestamp(sys.argv[4]),int(sys.argv[5]))

