from timing import *
import csv
def ranked():
    raw=list(csv.reader((OUT/"momentum-design-detail.csv").open(encoding="utf-8-sig")))[1:]
    table={(n,label,w):{x[4]:[float(x[i])for i in (7,8,10)] for x in raw if x[0]==n and x[1]==w and x[5]==label} for n in NAMES for label in ROLL for w,_,_ in DESIGN}
    scores=[]
    for label in ROLL:
        stats=[]
        for w,_,_ in DESIGN:
            raw_gain=[]
            trimmed_gain=[]
            adverse=[]
            count=0
            for n in NAMES:
                focus=table[n,label,w]
                baseline=table[n,CONTROL,w]
                for key,v in focus.items():
                    inc=v[0]-baseline[key][0]
                    if key.isdigit():
                        raw_gain.append(inc)
                        trimmed_gain.append(v[2]-baseline[key][2])
                        count+=inc>1.e-8
                    else:
                        adverse.append(inc)
            stats.append([np.median(raw_gain),np.median(trimmed_gain),np.mean(adverse),count])
        values=np.array(stats)
        year=values[1:,:3].mean(axis=0)
        full=values[0,:3]
        criterion=(.7*year+.3*full)@np.array([.65,.25,.10])
        scores.append([label,criterion,*year,*full,*values[1:,0],int(values[1:,3].sum())])
    scores.sort(key=lambda v:-v[1])
    write_csv(OUT/"ranking.csv",["方案","排序分值","年度配对每小时净增益均值","年度剔除三日后净增益均值","年度成本和延迟压力增益","连续配对每小时净增益","连续剔除三日后净增益","连续压力增益","2022年增益","2023年增益","2024年增益","年度时点胜出数"],scores)
    chosen=[]
    for family in ("固定","小时","日"):
        rows=[r[0] for r in scores if r[0]!=CONTROL and family in r[0]]
        chosen.extend(rows[:2] if family=="日" else rows[:1])
    return tuple(dict.fromkeys([CONTROL,"72小时双向10基点",*chosen]))
if __name__=="__main__":
    options=ranked()
    print("finish","选取",options)
    write("next",collect("2025-01-01","2026-12-25",COMPARE,EXPLORE,options,NAMES,True,graded))

