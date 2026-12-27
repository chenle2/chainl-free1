from pathlib import Path
from collections import defaultdict
from math import isclose
from sim.attribution import account,midpoint
from sim.live_table import write
from sim.group_ledger import read
from sim.basket import utc
import numpy as np

def analysis(folder,dest):
    trial=read(folder/"trial.json")
    state=read(folder/"status.json")
    n=state["hours"]
    if not n:return
    groups={r['group']:r for r in state["rows"]}
    names=trial["symbols"]
    start=trial["start"]
    periods=range(start,state["through"],3600)
    assert n==len(periods)
    market={t:read(folder/f"events/{t}/market.json") for t in [*periods,state["through"]]}
    before={t:np.asarray([midpoint(m["before"][s]) for s in names]) for t,m in market.items()}
    deployed={t:np.asarray([midpoint(market[t]["entries"][s]["book"]) for s in names]) for t in periods}
    summaries=[]
    per_hour=[]
    equivalent=defaultdict(list)
    for group,r in groups.items():
        acct=read(folder/group/"paper.json")
        old=np.zeros(len(names))
        stamp=[]
        total=[]
        for t in periods:
            source=market[t]["before"]
            end=market[t+3600]["before"]
            a=before[t]
            b=deployed[t]
            c=before[t+3600]
            changes=np.zeros(len(names))
            for trade in acct["trades"]:
                if not t*1000<=trade["ts"]<(t+3600)*1000:continue
                asset=trade["symbol"]
                assert trade["ts"]==market[t]["entries"][asset]["time"]
                changes[names.index(asset)]+=trade["quantity"]
            held=old+changes
            detail,book=account(folder/group,acct,t,t+3600,source,end)
            assert book.missing==0
            expected=old@(b-a)+held@(c-b)
            assert isclose(expected,book.price_pnl+book.spread,abs_tol=1.e-6)
            signed=held@b
            gross=abs(held)@b
            direction=old@a*np.mean(b/a-1)+signed*np.mean(c/b-1)
            selection=expected-direction
            expense=book.spread+book.fee+book.reserve
            assert isclose(direction+selection-expense-book.funding,book.net,abs_tol=1.e-6)
            total.append([book.net,direction,selection,expense,book.funding,gross,signed])
            per_hour.append([group,utc(t),utc(t+3600),*total[-1]])
            old=held
            stamp.append(tuple(np.round(held,10)))
        averages=np.mean(total,axis=0)
        assert isclose(averages[0],r["rate"],abs_tol=1.e-6)
        h=tuple(stamp)
        summaries.append([group,utc(start),utc(state["through"]),n,*averages,h])
        equivalent[h].append(group)
    for record in summaries:
        record[-1]="、".join(sorted(equivalent[record[-1]]))
    main=["每小时净收益 USDT","等权市场涨跌贡献 USDT","个币与市场涨跌差异贡献 USDT","交易及预计退出成本变化 USDT","资金费净支出 USDT","调仓后平均持仓名义额 USDT","调仓后平均净敞口 USDT"]
    rate_header=["账户","起始 UTC","截止 UTC（不含）","自然小时",*main,"已结算小时持仓相同的账户"]
    timeline=["账户","起始 UTC","截止 UTC（不含）",*main]
    summaries.sort(key=lambda row:-row[4])
    for path in dict.fromkeys((dest,folder)):
        write(path/"market-impact.csv",rate_header,summaries)
        write(path/"market-hours.csv",timeline,per_hour)
    print("exposures",n,len(equivalent),"groups",len(summaries))
    for record in summaries[:2]:
        print(record[0],*[round(v,4)for v in record[4:9]],len(record[-1].split("、")))

