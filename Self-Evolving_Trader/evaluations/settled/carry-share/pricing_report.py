from pathlib import Path
import csv
import json
import math
from sim.rate_audit import write_csv
out=Path("evaluations/settled/carry-share")
source=out/"execution"

def table(file):
    rows=list(csv.reader((source/f"{file}.csv").open(encoding="utf-8-sig")))[1:]
    records={(r[0].split('-')[-1],r[1],r[2],r[3]):r for r in rows}
    assert len(records)==len(rows)==32
    print(file,len(rows),sum(int(r[13]) for r in rows),sum(int(r[14])for r in rows),len(json.loads((source/(file+".json")).read_text())))
    return records

def assess(standard,expanded):
    original=table(standard)
    longer=table(expanded)
    keys={"year":"2026 年初至 12 月 25 日前","quarter":"近 85 天","idle":"近 85 天中 12 月 4 日空仓"}
    rows=[]
    for term in ("quarter","idle","year"):
        for mode in ("复投","固定"):
            for name in dict.fromkeys(k[1] for k in original):
                ref=original[term,name,"固定25%",mode]
                wide=longer[term,name,"固定25%",mode]
                for label in (["7日线性","7日强弱"] if term!="idle" else ["7日线性"]):
                    changed=original[term,name,label,mode]
                    compare=longer[term,name,label,mode]
                    assert len(set(x[6]for x in (ref,wide,changed,compare)))==1
                    data=[keys[term],name,label,mode,ref[4],ref[5],int(ref[6]),float(ref[7]),float(changed[7]),float(changed[7])-float(ref[7]),float(ref[8]),float(changed[8]),float(ref[9]),float(changed[9]),float(ref[10]),float(changed[10]),int(ref[13]),int(changed[13]),int(ref[14]),int(changed[14]),float(wide[7]),float(compare[7]),float(compare[7])-float(wide[7]),int(wide[14]),int(compare[14]),float(ref[11])/int(ref[6]),float(changed[11])/int(ref[6]),float(ref[12])/int(ref[6]),float(changed[12])/int(ref[6])]
                    rows.append(data)
                    if label=="7日线性":print(term,name[-10:],mode,*[round(data[i],4)for i in (7,8,9,11,18,19,21,24)])
    write_csv(out/"pricing.csv",["区间","策略","占比调整","仓位方式","开始 UTC","截至 UTC（不含）","自然小时","原每小时净收益 USDT","调整后每小时净收益 USDT","每小时净增益","原最大回撤 %","调整后最大回撤 %","原平均名义持仓","调整后平均名义持仓","原每万元持仓每小时净收益","调整后每万元持仓每小时净收益","原成交数","调整后成交数","原未匹配笔数","调整后未匹配笔数","最长15分钟原每小时","最长15分钟调整后每小时","最长15分钟净增益","最长15分钟原未匹配笔数","最长15分钟调整后未匹配笔数","原每小时成交成本","调整后每小时成交成本","原每小时资金费支出","调整后每小时资金费支出"],rows)

