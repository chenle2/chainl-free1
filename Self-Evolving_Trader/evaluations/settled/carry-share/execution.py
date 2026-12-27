from sim.execution_prices import SampledPrices, Pricing
from sim.execution_replay import account
from sim.predicted import forecasts
from sim.ridge_signal import prepare
from pathlib import Path
from sim.basket import timestamp,utc
from sim.net_rate import rate_summary
from sim.rate_audit import trace_orders,write_csv
import json,numpy as np
from collections import defaultdict
from study import E,S,POOL,CACHE,DOC,OUT,NAMES,timeline
def load_books(seconds):
    samples=SampledPrices()
    for name in ("depth-check","tape-check"):
        folders=[d for d in E.rglob(name) if d.is_dir()]
        for folder in sorted(folders):
            for path in sorted(folder.glob("*.json")):
                record=json.loads(path.read_text())
                if "orders" not in record:
                    raise ValueError(path)
                for order in record["orders"]:
                    order["slots"]={k:v for k,v in order["slots"].items() if int(k)==0 and v.get('seconds',30)<=seconds}
                    order["bands"]={k:v for k,v in order.get("bands",{}).items() if int(k)==0}
                samples.add(record)
    print("loaded",len(samples.depth),len(samples.tape),flush=True)
    return samples

def previous(samples,begin,end):
    inputs={}
    def data(key,panel,first):
        if key not in inputs:
            inputs[key]=prepare(panel,forecasts(CACHE[int(key[:4])],key,panel,first))
        return inputs[key]
    for name in NAMES:
        model=DOC[name]
        prices=Pricing(samples,model['scenario']['costs'],0,20.)
        h,details=account(POOL,model,(timestamp(begin),timestamp(end)),data,prices,(),())
        print("finish",name,begin,round(details["usdt_per_hour"],7),details["fills"],len(prices.missing),flush=True)


def compare_cost(samples,begin,end,rules,producer,names,save,skip):
    panels={}
    from study import funding_bps
    for mo in timeline(begin,end):
        for n in names:
            for label,pos,count in producer(mo,n,0,1,funding_bps(mo.view.panel),rules,True):
                panels[mo.start,n,label]=(mo.view.panel.symbols,pos)
    result=[]
    missing=defaultdict(dict)
    for n in names:
        for label in rules:
            def tracker(frame,first):
                syms,w=panels[int(frame.time[first]),n,label]
                assert syms==frame.symbols
                z=w.copy()
                if skip:
                    entry=frame.time+7200
                    z[np.isin(entry//86400*86400,skip)]=0.0
                return z,6
            model=DOC[n]
            for reinvest in (True,False):
                tag=f"{n}-{label}-"+("复投" if reinvest else "固定")
                pricing=Pricing(samples,model['scenario']['costs'],0,20.)
                model=dict(model,reinvest=reinvest)
                seq,orders,contrib=trace_orders(POOL,model,timestamp(begin),timestamp(end),tracker,None,pricing)
                pnl=np.array([x[1]for x in seq])
                stats=rate_summary(pnl,model['capital'])
                assert len(pricing.records)==len(orders)
                assert np.isclose(sum(contrib.values()),stats["net"]) and stats["max_dd_pct"]<100
                assert len(seq)==(timestamp(end)-timestamp(begin))//3600
                days=pnl.reshape(-1,24).sum(1)
                peak=int(days.argmax())
                net=stats["net"]
                numerator=sum(x[3] for x in seq)
                gaps=pricing.missing
                result.append([n,label,"复投" if reinvest else "固定",begin,end,len(pnl),stats["usdt_per_hour"],stats["max_dd_pct"],numerator/len(pnl),net/numerator*10000.,sum(x[4] for x in orders),sum(x[5] for x in seq),len(orders),len(gaps),pricing.totals.get("estimated",0.),utc(timestamp(begin)+peak*86400)[:10],float(days.max()),(net-days.max())/len(pnl),(net-np.sort(days)[-3:].sum())/len(pnl),min(days)])
                for date,sym,delta,price in gaps:
                    key=sym+"_"+date[:10]
                    slot=(date,delta>0)
                    if slot not in missing[key] or abs(missing[key][slot][3])<abs(delta):
                        missing[key][slot]=[tag,date,sym,delta,price]
                print("finish",n[-10:],label,reinvest,begin,round(stats["usdt_per_hour"],4),round(stats["max_dd_pct"],2),len(orders),len(gaps),flush=True)
    folder=OUT/"execution"
    folder.mkdir(exist_ok=True)
    write_csv(folder/(save+".csv"),["模型","调仓方案","资金规模","开始 UTC","截止 UTC（不含）","自然小时","每小时净收益 USDT","最大回撤 %","平均名义仓位 USDT","每万名义持仓每小时 USDT","调仓及跨月平仓成本","资金费支出","总笔数","未匹配笔数","未匹配名义金额","最佳日期 UTC","最佳日净收益","最佳日归零每小时","前三日归零每小时","最差日净收益"],result)
    (folder/(save+".json")).write_text(json.dumps({key:list(v.values())for key,v in missing.items()}))
    return result

