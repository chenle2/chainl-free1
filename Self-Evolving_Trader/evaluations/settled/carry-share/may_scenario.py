from large_stops import *
from sim.net_rate import rate_summary
from sim.basket import utc
from sim.mark_risk import minute_path
SCENES={"growth-short":(61,64),"growth-skew":(1,4)}
if __name__=="__main__":
    models={k:lineup()[k]for k in SCENES}
    amounts={(name,phase):10000. for name,offsets in SCENES.items()for phase in offsets}
    result=[]
    for stamp in ('2022-05-11','2022-05-12'):
        MARKS[timestamp(stamp)]=E/'extreme'
    for mo in periods(POOL,CACHE,models,timestamp('2022-01-01'),timestamp("2022-06-01"),MARKS):
        last=mo.start==timestamp("2022-05-01")
        for (name,phase),before in list(amounts.items()):
            plan=mo.plan(name,phase,1)
            path,out,minimal,bound=mo.settle(name,phase,1,STD,before,plan)
            if not last:
                assert bound==len(path)
                amounts[name,phase]=before+float(path.sum())
                continue
            reference=utc(mo.start+bound*3600) if bound<len(path) else ""
            print('original',name,phase,round(before,2),reference,flush=True)
            assert reference and reference.startswith("2022-05-1")
            data=np.array(dataset(mo),copy=True)
            for start,f in mo.stress.items():
                slot=(start-mo.start)//3600
                x=f.reshape(24,60,20,3)
                data[slot:slot+24,:,:,3]=np.maximum(data[slot:slot+24,:,:,3],x[:,:,:,0])
                data[slot:slot+24,:,:,4]=np.minimum(data[slot:slot+24,:,:,4],x[:,:,:,1])
            for setting in CHECKS:
                for stage in VARIANTS:
                    try:
                        changes,counts=simulate(mo,name,plan,phase,before,data,setting,stage)
                        stat=rate_summary(changes,before)
                        row=[before+stat["net"],stat["usdt_per_hour"],stat["max_dd_pct"],counts[11],counts[12],counts[4],counts[9]]
                        status="通过"
                    except ValueError as ex:
                        if '已耗尽权益' not in str(ex):raise
                        row=[None]*7
                        status="触及风险下限"
                    result.append([name,phase,reference,before,setting,stage,status,*row])
    write_csv(OUT/"may-crash.csv",["账户","月初等待小时","原规则资金耗尽时间 UTC","5月初继承净值","5月新规则","执行情景","分钟检查","月末权益","每小时净收益","最大小时回撤 %","同分钟不利价格下限","分钟末最低权益","触发数","定期调仓前未完成的退出额"],result)
    print("finish",len(result),sum(1 for r in result if r[6]=="通过"))

