from pathlib import Path
from hashlib import sha256
import sys, time, json
from sim import neutral_share
from sim.basket import timestamp,utc
from sim.group_ledger import cohorts,initialize,verify,read,frozen,commit
from sim.model_set import save
from sim.synchronized import targets
from sim.live_table import write
from sim.attribution import compare,FIELDS

base=Path("evaluations/settled/carry-share")
output=Path("evaluations/live/staggered")
names=["direction-first-selloff-momentum","direction-blend-volatility"]
groups=[prefix+model for model in names for prefix in ("","adaptive-","adaptive-6h-","adaptive-12h-")]
first=timestamp("2026-12-26T05:00:00Z")
def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def setup(market):
    reference=market/"synchronized"
    source=read(reference/"trial.json")
    assert source["start"]<first<source["end"] and first%3600==0
    templates={}
    files={}
    for directory in (base/"models",base/"new-models"):
        revisions=read(directory/"versions.json")
        for name in groups:
            file=directory/name/"model.json"
            if not file.is_file():continue
            assert name not in templates and digest(file)==revisions[name]
            templates[name]=read(file)
            files[name]=digest(file)
    home=base/"paired-models"
    assert save(home,templates)==files
    models,identity=cohorts(home,groups,first,source["end"])
    program=Path(neutral_share.__file__).resolve().parent.parent
    signatures=read(program/"evaluations/settled/source.sha256.json")
    assert signatures["sha256"].startswith("07fa0b385eb3")
    for path,value in signatures["files"].items():
        assert digest(program/path)==value
    for k in ("symbols","capital","asof"):
        assert source[k]==identity[k]
    for name in names:
        assert source["versions"][name]==identity["versions"][name]
        for prefix in ("adaptive-","adaptive-6h-","adaptive-12h-"):
            doc=models[prefix+name]
            params=doc["neutral"]["adaptive"]
            assert neutral_share.configure(models[name],params)==doc
            assert models[name]['neutral']['share']==0.25 and params['hours']==168
    manifest=dict(identity,code=signatures["sha256"],parent=digest(reference/"trial.json"),delay=source["delay"],timeout=source["timeout"],lead=source["lead"])
    initialize(output,home,manifest)
    return reference,models,manifest

def freeze(market,at,ref,models,manifest):
    assert manifest["start"]<=at<manifest['end'] and at%3600==0
    parent=ref/"events"/str(at)/"decision.json"
    old=read(parent)
    assert old["boundary"]==at and old["input_end"]==at-3600
    path=output/"events"/str(at)/"decision.json"
    if not path.exists():
        assert old["issued_ms"]<=time.time_ns()//1000000<at*1000
        planned=targets(market,manifest,models,at)
        issued=time.time_ns()//1000000
        assert issued<at*1000
        for proposal in planned.values():
            assert proposal["volume"]==old["targets"]["rate"]["volume"]
            assert proposal["due"]==((at-first)%(6*3600)==0)
        signature=dict(boundary=at,issued_ms=issued,input_end=at-3600,due=old["due"],targets=planned,parent=digest(parent))
        frozen(path,signature)
    sig=read(path)
    assert sig["parent"]==digest(parent) and old["issued_ms"]<=sig["issued_ms"]<at*1000
    print("fixed",utc(at),round(at-sig["issued_ms"]*.001,1),digest(path),flush=True)
    plans=sig["targets"]
    for name in names:
        print(name,plans[name]['due'],[round(plans[prefix+name]['neutral_share'],6) for prefix in ("adaptive-","adaptive-6h-","adaptive-12h-")],sum(abs(plans["adaptive-6h-"+name]["weights"][s]-w)for s,w in plans[name]["weights"].items()))

def settle(at,ref,models,manifest):
    end=manifest["end"]
    assert first<=at<=end and at%3600==0 and read(ref/'status.json')["through"]>=at
    for t in range(first,at+1,3600):
        home=output/'events'/str(t)
        feed=ref/'events'/str(t)
        sig=None if t==end else read(home/"decision.json")
        if sig:
            actual=read(feed/"decision.json")
            assert sig["parent"]==digest(feed/"decision.json")
            assert actual['issued_ms']<=sig["issued_ms"]<t*1000
            assert actual['due']==sig['due']
        payment=None if t==end else read(feed/"funding.json")
        market=read(feed/"market.json")
        if (output/"status.json").exists() and read(output/'status.json')['through']>=t:
            assert market==read(home/"market.json")
            if payment:assert payment==read(home/"funding.json")
            continue
        commit(output,manifest,models,sig,market,payment)
    status=verify(output)
    assert status["through"]==at and len(status["rows"])==8
    n=status["hours"]
    if n:
        cost,stats=compare(output,groups,None,None)
        assert all(r[5]==0 for r in cost) and len(stats)==160
        write(output/"costs.csv",["模型",*FIELDS],cost)
        write(output/"instrument-costs.csv",["模型","合约",*FIELDS],stats)
    rows={r["group"]:r for r in status["rows"]}
    pairs=[]
    for name in names:
        for prefix,period in (("","固定25%"),("adaptive-","动态48小时"),("adaptive-6h-","动态6小时分批"),("adaptive-12h-","动态12小时分批")):
            account=prefix+name
            record=rows[account]
            pnl=record["net"]
            proposal=read(output/account/"paper.json")["forecasts"][-1]["allocation"]
            pairs.append([name,period,utc(first),utc(at),n,pnl,record["rate"],(pnl-rows[name]["net"])/n if n else None,(pnl-rows["adaptive-"+name]["net"])/n if n else None,record["drawdown"],record["fills"],proposal.get("neutral_share",models[name]["neutral"]["share"])])
        print("paired",name,n,[round(row[5],5)for row in pairs[-4:]],flush=True)
    write(output/"compare.csv",["模型","定仓方式","起始 UTC","截至 UTC（不含）","自然小时","净收益 USDT","每小时净收益 USDT","每小时较固定增益","每小时较动态48小时增益","最大回撤 %","累计成交笔数","最新多空占比"],pairs)
    print("verified",len(rows),n,sum(r["fills"] for r in rows.values()),digest(output/"compare.csv"))

if __name__=="__main__":
    action,src,stamp=sys.argv[1:4]
    root=Path(src)
    ref,models,manifest=setup(root)
    if action=="prepare":
        freeze(root,int(stamp),ref,models,manifest)
    elif action=="settle":
        settle(int(stamp),ref,models,manifest)
    elif action=="init":
        print("ready",len(models),utc(first),utc(manifest["end"]),manifest["code"])
    else:
        raise ValueError(action)

