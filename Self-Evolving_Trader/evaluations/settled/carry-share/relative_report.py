from pathlib import Path
import csv,json
from sim.rate_audit import write_csv
base=Path("evaluations/settled/carry-share")
rows=lambda n:list(csv.reader((base/(n+".csv")).open(encoding="utf-8-sig")))[1:]
primary={k[0:][0]+'-'+k[1]:k for k in rows("layer-checked20/summary")}
updated={r[0]+'-'+r[1]:r for r in rows("relative-reused18/summary")}
assert len(primary)==len(updated)==16
lags={(v[0],v[1],int(v[2])):v for v in rows("execution/joint-timing")}
assert len(lags)==36 and sum(int(v[11]) for v in lags.values())==0
advice={(v[0],v[1],v[2],int(v[3])):v for v in rows("recomputed-price")}
results=[]
def get(n,band,mode,cap):
    v=advice[n,band,mode,cap]
    assert abs(float(v[14]))<1.e-8
    return v
for key in ("direction-first-selloff-momentum","direction-blend-volatility"):
    parent="adaptive-6h-"+key
    family="动量" if key.endswith("momentum")else"波动率"
    for policy,prefix in (("原组合",""),("向多空组合调整","relative-"),("多空和空头择优","choice-")):
        name=prefix+parent
        assist=updated if prefix else primary
        orig=get(name,"quarter","复投",300)
        latest=get(name,"year","复投",300)
        cleared=get(name,"year","复投",900)
        assert int(orig[12])==0 and int(cleared[12])==0
        check=float(lags[name,"复投",0][4])
        assert abs(check-float(orig[5]))<1e-7
        cash=get(name,"quarter","固定",300)
        idle=get(name,"idle","复投",300)
        annual=assist[name+"-12"]
        q=assist[name+"-3"]
        full=next(v for v in rows("allocation")if v[0]==key and v[1]=="full" and v[2]=={"":"原选币","relative-":"72小时跟随多空","choice-":"72小时择优"}[prefix])
        result=[family,policy,name,orig[5],float(orig[5])-float(get(parent,"quarter","复投",300)[5]),orig[7],lags[name,"复投",60][4],lags[name,"复投",180][4],idle[5],cash[5],latest[5],latest[7],latest[12],cleared[5],cleared[12],q[4],annual[4],annual[5],annual[3],annual[2],full[3],full[7]]
        results.append(result)
        print(family,policy," ".join(str(round(float(result[i]),3))for i in (3,4,5,6,7,8,9,10,13,15,16,17,18,20)))
fields=["参考选币","仓位规则","实现标识","近85天每小时净收益 USDT","较同组选币基准每小时增益","近85天最大回撤 %","延迟60秒每小时","延迟180秒每小时","12月4日空仓后每小时","固定一万上限每小时","2026年1月1日至12月24日复投每小时","年内最大回撤 %","年内估算成交笔数","年内15分钟成交时限每小时","延至15分钟后估算笔数","57个三月窗口按时长加权每小时","48个一年窗口按时长加权每小时","一年窗口每小时净收益中位数","一年窗口盈利数","一年窗口数","2022年以来144个相位每小时中位数","最差最大回撤 %"]
write_csv(base/"relative-comparison.csv",fields,[[*row[:3],*[round(float(x),7) for x in row[3:]]]for row in results])

