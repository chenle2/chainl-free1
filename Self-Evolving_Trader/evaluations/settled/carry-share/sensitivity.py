from pathlib import Path
import csv,statistics
p=Path("evaluations/settled/carry-share")
def analyze(label):
    with (p/(label+"-detail.csv")).open(encoding='utf-8-sig') as f:
        data=list(csv.reader(f))[1:]
    allpos={(r[0],int(r[1]),r[2],r[3],r[4]):r for r in data}
    assert len(allpos)==len(data)
    numbers=[]
    for name in sorted({r[0]for r in data}):
        for scenario in sorted({r[2] for r in data}):
            source="逐笔源"
            acts=[r for r in data if r[0]==name and r[2]==scenario and r[3]==source]
            legacy=[x for x in acts if x[4]=="维持仓位"]
            for mode in sorted({r[4]for r in acts}):
                batch=[allpos[name,int(b[1]),scenario,source,mode] for b in legacy]
                ref=[float(b[6])for b in legacy]
                speeds=[float(v[6]) for v in batch]
                changes=[y-x for y,x in zip(speeds,ref)]
                lagged=[float(allpos[name,int(r[1]),scenario,"小时源",mode][6])for r in batch] if scenario=="常规" else []
                strict=[float(r[6])-float(b[6])for r,b in zip(batch,legacy) if not b[8]]
                med=statistics.median
                numbers.append([name,scenario,mode,len(batch),med(speeds),med(ref),med(changes),sum(d>1.e-7 for d in changes),sum(d< -1.e-7 for d in changes),max(float(v[7])for v in batch),sum(bool(v[8])for v in batch),sum(bool(b[8])for b in legacy),med(strict) if strict else None,med(lagged) if lagged else None,med(speeds)-med(lagged) if lagged else None,med([float(r[13])for r in batch]),med([float(r[14]) for r in batch])])
    with (p/(label+"-pairs.csv")).open("w",encoding="utf-8-sig",newline='')as f:
        output=csv.writer(f)
        output.writerow(["模拟策略","执行假设","提前退出规则","月初启动时点数","按逐笔行情的每小时净收益中位数","原方案中位数","配对增益中位数","更优时点数","更差时点数","最差回撤 %","极端分时估值触零时点数","原规则触零时点数","原规则未触零样本的配对增益中位数","按小时口径的每小时净收益中位数","仅改行情口径的中位数变化","触发次数中位数","未执行的退出额中位数"])
        output.writerows(numbers)
    print('aggregate',len(numbers),len(data),max(abs(v[14]) for v in numbers if v[14]!=None))
    for row in numbers:
        if row[1]!="常规":continue
        print(row[0][-13:],row[2],row[3],*[round(float(row[j]),4)for j in (4,6,7,9,10,11)])
if __name__=="__main__":
    import sys
    analyze(sys.argv[1])
