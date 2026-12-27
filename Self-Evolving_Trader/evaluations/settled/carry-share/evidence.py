from pathlib import Path
import csv,json,math
from sim.rate_audit import write_csv

base=Path("evaluations/settled/carry-share")
def records(name):
    return list(csv.reader((base/(name+".csv")).open(encoding="utf-8-sig")))[1:]
def data_table(name):
    items=records("execution/"+name)
    data={(r[0].split("-")[-1],r[1],r[2],r[3]):r for r in items}
    total=sum(int(r[13]) for r in items)
    absent=sum(int(r[14]) for r in items)
    assert len(data)==len(items)==84
    assert absent==(20 if name=='layers300' else 0)
    assert all(int(v[14])==0 for k,v in data.items() if k[0]!="year")
    print('coverage',name,total,absent)
    return data
def write():
    normal=data_table("layers300")
    extended=data_table("layers900")
    phases={(r[0],r[1],r[4]):r for r in records("phase-shares")}
    restarts={(r[0],int(r[2]),r[1]):r for r in records("layer-start-summary")}
    stress={(r[1],r[0],r[2],r[3]):r for r in records("layer-stress")}
    tags={"固定25%":("","固定占比"),"7日线性":("adaptive-","动态占比，每48小时更新"),"6-动态-历史":("adaptive-6h-","动态占比，每6小时更新1/8"),"12-动态-历史":("adaptive-12h-","动态占比，每12小时更新1/4")}
    summary=[]
    dates=[]
    y=[]
    for family in ("direction-first-selloff-momentum","direction-blend-volatility"):
        title="动量" if family.endswith('momentum') else "波动率"
        for rule,(prefix,label) in tags.items():
            model=prefix+family
            pos=phases[family,"full",rule]
            validation=phases[family,"validation",rule]
            baseline=normal["quarter",family,"固定25%","复投"]
            price=normal["quarter",family,rule,"复投"]
            annual=normal["year",family,rule,"复投"]
            nopeak=normal["idle",family,rule,"复投"]
            roll=restarts[family,12,rule]
            entry=restarts[family,1,rule]
            assert int(pos[5])==144 and int(roll[3])==48 and int(entry[3])==59
            assert int(annual[6])==8592 and int(price[6])==2040
            stress0=stress[family,'五年',rule,"原条件"]
            assert math.isclose(float(pos[6]),float(stress0[5]),abs_tol=1e-8)
            gain=float(price[7])-float(baseline[7])
            summary.append([title,label,model,price[7],gain,price[8],nopeak[7],annual[7],annual[8],extended["year",family,rule,"复投"][7],validation[6],pos[6],pos[10],pos[14],stress[family,"五年",rule,"本金上限1万"][5],stress[family,"五年",rule,"不持有三种历史剧烈波动合约"][5],entry[5],roll[4],roll[5],roll[9],roll[3]])
            for horizon in (1,3,6,12):
                r=restarts[family,horizon,rule]
                dates.append([title,label,model,*r[2:]])
            for band in ("quarter","idle","year"):
                for mode in ("固定","复投"):
                    a=normal[band,family,rule,mode]
                    b=extended[band,family,rule,mode]
                    peer=normal[band,family,"固定25%",mode]
                    y.append([title,label,model,a[4],a[5],a[6],mode,"是" if band=="idle" else "否",a[7],float(a[7])-float(peer[7]),*a[8:17],b[7],b[8],b[13],b[14]])
    def clean(data):
        return [[round(float(v),7) if isinstance(v,float) or (type(v)is str and v.replace("-","",1).replace(".","",1).isdigit() and "." in v) else v for v in r]for r in data]
    write_csv(base/"models.csv",["选币依据","多空组合","模型标识","近85天每小时净收益 USDT","近85天较固定占比增益","近85天最大回撤 %","12月4日空仓重算每小时","2026年前358天每小时","2026年前358天最大回撤 %","2026年等待15分钟上限每小时","2025年以来144起点中位数","2022年以来144起点中位数","2022年以来最差最大回撤 %","2022年以来平均持仓额中位数","不追加盈利时每小时中位数","不持有LAB、LUNA和EVAA每小时中位数","59个单月等本金启动加权每小时","一年期重新起算每小时中位数","一年期重新起算按时长加权每小时","一年期盈利起点数","相互重叠的一年期起点数"],clean(summary))
    write_csv(base/"matched-pricing.csv",["选币依据","多空组合","模型标识","开始 UTC","截止 UTC（不含）","自然小时数","盈利投入","12月4日全日空仓","最长5分钟每小时净收益 USDT","较同组固定占比每小时净增益","最大回撤 %","平均持仓额 USDT","每一万持仓每小时净收益","成交费用 USDT","资金费净支出 USDT","成交数","估算价笔数","估算名义金额","贡献最高日期","最长15分钟每小时净收益 USDT","最长15分钟最大回撤 %","最长15分钟成交数","最长15分钟估算笔数"],clean(y))
    print("checked",len(y),len(summary),flush=True)
if __name__=="__main__":
    write()

