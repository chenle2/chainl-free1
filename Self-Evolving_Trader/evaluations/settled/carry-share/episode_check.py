from study import *
from sim.neutral_share import configure
from sim.exposure_guard import exceeds_net_short
from sim.validate_accounts import execution
from collections import defaultdict
from statistics import median

def recipe(mo,name,hedge,direction):
    doc=configure(mo.models[name],dict(hours=168,clip=.2,cost_bps=20.,sensitivity=.02,spacing=6))
    if not direction:
        doc={k:v for k,v in doc.items() if k not in ('direction','direction_score')}
    weights,stride=execution(mo.view,mo.initial,0,1,doc,None,mo.inputs,mo.previous[name],mo.alternative[hedge],mo.neutral[name])
    assert stride==6
    return weights

def evaluate():
    details=[]
    edges=(-.15,0.,.15,.25,.35)
    risky=defaultdict(list)
    bydate=defaultdict(list)
    market=defaultdict(list)
    for mo in timeline("2022-01-01","2026-12-25"):
        frame=mo.view.panel
        period="2022–24" if utc(mo.start)[:4]<'2025' else "2025–26"
        begin=np.arange(mo.initial,len(frame.time)-6,6)
        end=begin+6
        times=frame.time[begin]
        cutoff=begin-2
        carry=np.cumsum(frame.funding,axis=0)
        returns=(frame.open[end]-frame.open[begin]-(carry[end]-carry[begin]))/frame.open[begin]
        active=mo.view.live[begin]&mo.view.live[end]
        returns=np.where(active,returns,0.)
        equal=returns.mean(1)
        score=mo.models[NAMES[0]]["direction_score"][cutoff]
        band=np.searchsorted(edges,score)
        for i,ts in enumerate(times):
            market[period,band[i]].append(equal[i])
        for name in NAMES:
            other=next(n for n in NAMES if n!=name)
            raw=recipe(mo,name,name,False)[cutoff]
            final=recipe(mo,name,name,True)[cutoff]
            alt=recipe(mo,name,other,True)[cutoff]
            signed=raw.sum(1)
            paired=(alt*final<0)&(np.minimum(abs(alt),abs(final))>.005)
            orig=(raw*returns).sum(1)
            hedge=(np.minimum(raw,0.)*returns).sum(1)
            for i,t in enumerate(times):
                short=exceeds_net_short(raw[i:i+1],.25)[0]
                if short:
                    risky[period,name,band[i]].append((equal[i],orig[i],hedge[i],signed[i]))
                if paired[i].any():
                    for j in np.flatnonzero(paired[i]):
                        bydate[period,name,('long' if final[i,j]>0 else 'short')].append((utc(t),frame.symbols[j],final[i,j]*returns[i,j]*1.e4))
                details.append([name,utc(t),score[i],band[i],signed[i],equal[i]*1e4,orig[i]*1.e4,hedge[i]*1.e4,int(short),int(np.sum(paired[i]))])
    output=[]
    labels=("≤ -0.15","-0.15～0","0～0.15","0.15～0.25","0.25～0.35","> 0.35")
    for (period,name,idx),values in sorted(risky.items()):
        a=np.array(values)
        m=np.asarray(market[period,idx])
        output.append([period,name,labels[idx],len(m),m.mean()*1.e4,len(a),np.mean(a[:,0]>0),np.mean(a[:,0])*1.e4,np.median(a[:,0])*1.e4,np.mean(a[:,1])*1.e4,np.mean(a[:,2])*1.e4,np.median(a[:,2])*1.e4,np.mean(a[:,3])])
    write_csv(OUT/"score-regimes.csv",["时段","模型","方向分数范围","全部6小时区间数","等权市场平均涨跌基点","净空头超过25%的区间数","这些区间等权市场上涨频率","这些区间等权涨跌均值基点","这些区间等权涨跌中位数基点","按目标仓位估算原行情损益基点","空头部分的贡献均值基点","空头部分贡献中位数基点","判断前平均净敞口"],output)
    write_csv(OUT/"signal-episodes.csv",["原模型","开始 UTC","方向分数","分组编号","触发前净敞口","等权行情收益基点","基础组合行情收益基点","空头部分收益基点","净空头超过25%","冲突币种数"],details)
    counts=[]
    for (period,name,side),rows in sorted(bydate.items()):
        sums=defaultdict(float)
        for ts,s,amount in rows:sums[ts[:10]]+=amount
        counts.append([period,name,side,len(sums),len(rows),len(set(v[1] for v in rows)),sum(sums.values()),median(sums.values()),max(sums.values()),min(sums.values())])
    write_csv(OUT/"disagreement-days.csv",["时段","模型","方向","触发天数","合约区间数","涉及币种数","目标仓位对应的累计毛损益基点","触发日中位数基点","最高日基点","最低日基点"],counts)
    print("finish",len(output),len(details),len(counts))
if __name__=='__main__':evaluate()
