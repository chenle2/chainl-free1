from pathlib import Path
import csv
from collections import defaultdict
import numpy as np
from sim.rate_audit import write_csv
from sim.basket import utc,timestamp
from study import OUT

folder=OUT/"minute-events"
def load_file(path):
    return list(csv.reader(path.open(encoding="utf-8-sig")))[1:]
previous={(v[0],int(v[1]),v[4]):float(v[6])for v in load_file(OUT/"long-trail-detail.csv") if v[2]=='常规' and v[3]=='逐笔源'}
months=load_file(folder/'activated-months.csv')
orders=load_file(folder/'activated-exits.csv')
stats=defaultdict(list)
for row in months:
    stats[row[0],int(row[1]),row[2],row[3]].append(row)
assert all(len(v)==60 for v in stats.values()) and len(stats)==1728
for (name,phase,mode,rule),series in stats.items():
    if mode=='连续':
        speed=sum(float(x[7]) for x in series)/43656.
        assert abs(previous[name,phase,rule]-speed)<1e-6,(name,phase,rule,speed)
dates=np.arange(timestamp("2022-01-01"),timestamp("2026-12-25"),86400)
totals=[];components=[]
with np.load(folder/"activated-daily.npz",allow_pickle=False)as z:
    clocks={tuple(tag):data for tag,data in zip(z["labels"],z['returns'])}
assert all(len(v)==len(dates) for v in clocks.values())
regimes=[("2022–24","2022-01-01","2025-01-01"),("2025年","2025-01-01","2026-01-01"),("2026年","2026-01-01","2026-12-25"),("近85天","2026-10-01","2026-12-25"),("完整","2022-01-01","2026-12-25")]
for group in sorted(set(x[0] for x in months)):
    control="维持仓位"
    for rule in ("单币盈利10%回落5%","单币盈利20%回落10%"):
        for period,lo,hi in regimes:
            left,right=timestamp(lo),timestamp(hi)
            columns=[k for k,row in enumerate(stats[group,0,"连续",control])if left<=timestamp(row[4]+"-01")<right]
            mask=(dates>=left)&(dates<right)
            selected=dates[mask]
            diff=np.array([np.log1p(clocks[group,str(i),rule][mask])-np.log1p(clocks[group,str(i),control][mask])for i in range(144)])
            mean=diff.mean(0)*10000
            best=int(mean.argmax());worst=int(mean.argmin())
            ordinary=[]
            changed=[]
            for p in range(144):
                hours=sum(int(stats[group,p,"月初重置",rule][k][5]) for k in columns)
                assert hours==mask.sum()*24
                ordinary.append(sum(float(stats[group,p,"月初重置",control][k][7])for k in columns)/hours)
                changed.append(sum(float(stats[group,p,"月初重置",rule][k][7])for k in columns)/hours)
            event=[e for e in orders if e[0]==group and e[2]==rule and lo<=e[3][:10]<hi]
            n=len({e[3][:10]for e in event})
            nfilled=len({e[3][:10]for e in event if e[12]})
            dollar=np.array(changed)-np.array(ordinary)
            totals.append([group,rule,period,len(columns),n,nfilled,np.median(ordinary),np.median(changed),np.median(dollar),np.mean(dollar),int(sum(dollar>1.e-8)),mean.sum(),utc(selected[best])[:10],mean[best],mean.sum()-mean[best],utc(selected[worst])[:10],mean[worst],np.median((diff.sum(1)-diff[:,best])*1e4)])
            if period=="完整":
                for k in np.argsort(-abs(mean))[:20]:
                    components.append([group,rule,utc(selected[k])[:10],mean[k],int(sum(diff[:,k]>1.e-10)),int(sum(diff[:,k]<-1.e-10))])
            if rule.startswith('单币盈利20%'):
                print(group[-10:],period,"cash",round(np.median(dollar),4),"wins",int(sum(dollar>1.e-8)),"logbp",round(mean.sum(),1),"top",utc(selected[best])[:10],round(mean[best],1),"adjusted",round(mean.sum()-mean[best],1),flush=True)
write_csv(folder/"checkpoints.csv",["模型","止盈规则","期间","月数","触发日期数","实际退出日期数","月初重置原每小时中位数","月初重置止盈后每小时中位数","每小时配对增益中位数","配对增益均值","优于原规则启动数","连续路径平均对数增益基点","最大贡献日期","该日增益基点","扣该日增益后的平均对数差基点","最差日期","该日损失基点","扣除同一最佳日后配对中位数基点"],totals)
write_csv(folder/"influential-days.csv",["模型","止盈规则","日期 UTC","日对数差平均基点","增益为正启动数","增益为负启动数"],components)
print('finish',len(totals),len(components),len(orders),len(previous))

