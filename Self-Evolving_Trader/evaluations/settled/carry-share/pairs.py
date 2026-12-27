from pathlib import Path
from hashlib import sha256
from datetime import datetime, timezone
from sim.group_ledger import read,cohorts,commit,initialize,verify
from sim.attribution import compare,FIELDS
from sim.basket import timestamp,utc
from sim.live_table import write

def stamp(k):
    return timestamp(f'2026-12-{k[1:3]}T{k[4:]}:00:00Z')
def dated(stamp):
    return datetime.fromtimestamp(stamp,timezone.utc).strftime("d%d-%H")
def boot():
    target=Path("evaluations/live/adaptive")
    source=Path("evaluations/settled/carry-share/models")
    baseline=read(Path("evaluations/live/aligned/evidence/d26-03/trial.json"))
    models,identity=cohorts(source,["direction-first-selloff-momentum","adaptive-direction-first-selloff-momentum","direction-blend-volatility","adaptive-direction-blend-volatility"],stamp("d26-04"),baseline["end"])
    assert read(source/"versions.json")==identity["versions"]
    for k in ("symbols","asof","capital"):
        assert baseline[k]==identity[k]
    manifest=dict(identity,delay=baseline["delay"],timeout=baseline["timeout"],lead=baseline["lead"])
    for name in ["direction-first-selloff-momentum","direction-blend-volatility"]:
        assert manifest["versions"][name]==baseline["versions"][name]
    initialize(target,source,manifest)
    return target,models,manifest
def settle(key):
    path,models,manifest=boot()
    ref=Path("evaluations/live/aligned/evidence")/key
    last=stamp(key)
    assert read(ref/"status.json")["through"]==last
    for t in range(manifest["start"],last+1,3600):
        node=ref/"events"/str(t)
        final=t==manifest["end"]
        data=read(node/"market.json")
        if final:
            decision=pay=None
        else:
            receipt=read(path/"locked"/(dated(t)+".json"))
            assert receipt["source"]==sha256((node/"decision.json").read_bytes()).hexdigest()
            assert receipt["model"]==manifest["versions"]
            old=read(node/"decision.json")
            decision=receipt["signal"]
            pay=read(node/"funding.json")
            assert decision["due"]==old["due"] and old["issued_ms"]<=decision["issued_ms"]<t*1000
            assert decision["boundary"]==t
        if (path/"status.json").exists() and read(path/"status.json")["through"]>=t:
            if not final:
                assert read(path/"events"/str(t)/"decision.json")==decision
                assert read(path/"events"/str(t)/"funding.json")==pay
            assert read(path/"events"/str(t)/"market.json")==data
            continue
        commit(path,manifest,models,decision,data,pay)
    state=verify(path)
    rows={e["group"]:e for e in state["rows"]}
    assert state["through"]==last and len(rows)==4
    n=state["hours"]
    if n:
        costs,detail=compare(path,sorted(rows),None,None)
        assert len(detail)==80 and not any(r[5] for r in costs)
        write(path/"costs.csv",["策略",*FIELDS],costs)
        write(path/"instrument-costs.csv",["策略","币种",*FIELDS],detail)
    diff=[]
    for k in ["direction-first-selloff-momentum","direction-blend-volatility"]:
        a,b=rows[k],rows["adaptive-"+k]
        v=read(path/("adaptive-"+k)/"paper.json")
        current=v["forecasts"][-1]["allocation"]
        delta=b["net"]-a["net"]
        diff.append([k,utc(manifest["start"]),utc(last),n,current["neutral_share"],a["net"],b["net"],a["rate"],b["rate"],delta/n if n else None,a["drawdown"],b["drawdown"],a["fills"],b["fills"]])
        print("pair",k,n,round(current["neutral_share"],5),round(a["net"],4),round(b["net"],4),round(delta/n,4) if n else None,a["fills"],b["fills"])
    write(path/"compare.csv",["模型","启动 UTC","截止 UTC（不含）","自然小时","最新动态多空占比","原累计净收益","动态累计净收益","原每小时净收益","动态每小时净收益","每小时净增益","原回撤 %","动态回撤 %","原成交数","动态成交数"],diff)

