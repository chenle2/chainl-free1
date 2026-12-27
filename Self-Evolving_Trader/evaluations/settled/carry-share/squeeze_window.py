from paying import *
from sim.start_dates import starts
import csv

def probe():
    extra=OPTIONS[7]
    assert extra=="上涨且付费超过10基点"
    windows=[(f"{k}-{utc(a)[:7]}",a,b) for k,a,b in starts(timestamp("2022-01-01"),timestamp("2026-12-01"),(1,3,6,12))]
    full={k:PathResult()for k in []}
    active=[]
    for mo in timeline('2022-01-01','2026-12-25'):
        positions=Drawdown()
        for name in NAMES:
            items=list(positions(mo,name,0,1,{},(REFERENCE,extra),True))
            at,after=[v[1] for v in items]
            idx=np.arange(mo.initial,len(at),6)
            pick=idx-2
            for i,j in np.argwhere((at[pick]<0)&(after[pick]==0)):
                p=mo.view.panel
                active.append([name,utc(p.time[idx[i]]),p.symbols[j],at[pick[i],j],p.close[pick[i],j]/p.close[pick[i]-24,j]-1,np.sum(p.funding[pick[i]-23:pick[i]+1,j]/p.open[pick[i]-23:pick[i]+1,j])])
        for name in NAMES:
            for tag,phase,lag,cost in plans((0,),True):
                for label,values,cnt in positions(mo,name,phase,lag,{},(REFERENCE,extra),True):
                    for win,start,end in windows:
                        if not start<=mo.start<end:continue
                        full.setdefault((name,label,tag,win),PathResult()).step(mo,name,phase,lag,cost,values,cnt)
    write_csv(OUT/"funding-entry-dates.csv",["模型","调仓 UTC","合约","减仓前目标占比","过去24小时涨幅","过去24小时资金费率合计"],active)
    rows=[]
    for name in NAMES:
        for band,left,right in windows:
            before=full[name,REFERENCE,'0',band].metrics()
            after=full[name,extra,'0',band].metrics()
            stress=full[name,extra,'stress',band].metrics()
            lag=full[name,extra,'later',band].metrics()
            original_count=full[name,REFERENCE,'stress',band].metrics()
            earlier=full[name,REFERENCE,'later',band].metrics()
            rows.append([name,utc(left),utc(right),int(band.split('-')[0]),before[0],before[1],after[1],after[1]-before[1],before[2],after[2],stress[1]-original_count[1],lag[1]-earlier[1]])
    write_csv(OUT/"funding-restarts.csv",["模型","开始 UTC","截至 UTC（不含）","月数","自然小时","原每小时净收益","调整后每小时净收益","配对每小时增益","原回撤 %","调整后回撤 %","提高成本后增益","信号延后一小时增益"],rows)
    print('finish',len(rows),len(active))
if __name__=='__main__':probe()
