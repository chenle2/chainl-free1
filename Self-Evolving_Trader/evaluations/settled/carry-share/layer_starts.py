from timing import *
from vintages import research
from validated_entries import WIDE
from sim.start_dates import starts
import csv
variants=tuple(WIDE)
durations=(1,3,6,12)
def rolling():
    windows=[(f"{k}-{utc(a)[:7]}",a,b) for k,a,b in starts(timestamp('2022-01-01'),timestamp('2026-12-01'),durations)]
    raw=collect('2022-01-01','2026-12-01',windows,(0,),variants,NAMES,True,research)
    assert len(raw)==len(windows)*len(variants)*len(NAMES)*3
    write_csv(OUT/"layer-start-detail.csv",DETAIL,raw)
    agg=aggregate(raw)
    write_csv(OUT/"layer-start.csv",SUMMARY,agg)
    reference={(r[0],r[2],r[3]):r for r in list(csv.reader((S/"complete/restarts.csv").open(encoding='utf-8-sig')))[1:]}
    for r in agg:
        if r[4]!=CONTROL:
            continue
        orig=reference[(r[0],r[2],r[3])]
        for i,j in ((15,6),(16,7),(17,8),(10,9)):
            assert abs(float(orig[j])-r[i])<1.e-6,(r[0],r[2],r[3],orig[j],r[i])
    table=[]
    for n in NAMES:
        for label in variants:
            for d in durations:
                subset=[r for r in agg if r[0]==n and r[4]==label and r[1].startswith(str(d)+'-')]
                assert len(subset)==60-d
                med=np.median
                v=np.array([r[6] for r in subset])
                extra=np.array([r[7] for r in subset])
                length=np.array([timestamp(r[3])-timestamp(r[2]) for r in subset])/3600
                sums=[n,label,d,len(v),med(v),sum(v*length)/sum(length),med(extra),sum(extra*length)/sum(length),sum(extra>1.e-8),sum(v>1.e-8),min(v),max(r[10] for r in subset),med([r[16]for r in subset]),med([r[17]for r in subset]),med([r[14]for r in subset]),sum(r[11]for r in subset)]
                table.append(sums)
                if d==12:print("finish",n,label,round(sums[4],4),round(sums[5],4),round(sums[6],4),sums[8],sums[9],round(sums[11],2),flush=True)
    write_csv(OUT/"layer-start-summary.csv",["模型","方案","完整月数","起点数","每小时中位数","每小时按时长加权","较原策略每小时增益中位数","较原策略每小时按时长加权增益","优于原策略数","盈利起点数","每小时最差","最差最大回撤 %","高成本每小时中位数","信号延后一小时每小时中位数","平均名义持仓中位数","净值耗尽数"],table)

if __name__=='__main__':
    rolling()

