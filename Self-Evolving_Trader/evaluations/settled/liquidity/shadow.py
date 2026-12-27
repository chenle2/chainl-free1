from pathlib import Path
import json
from hashlib import sha256
from copy import deepcopy
from tempfile import TemporaryDirectory
import numpy as np
from impact import outdir,modes,compensate
from sim.group_ledger import read, advance,compare_data
from sim.paper import new_account
from sim.net_rate import rate_summary
from sim.basket import utc
from sim.rate_audit import write_csv

def select(source):
    obs=read(outdir/'ranks.json')
    path=source/'events'/str(obs['boundary'])/'decision.json'
    assert sha256(path.read_bytes()).hexdigest()==obs["decision"]
    assert obs["input_last"]+3600==obs["cut"]==obs["boundary"]-3600
    original=read(path)['targets']['rate']
    syms=list(original['weights'])
    w=np.array(list(original['weights'].values()))
    rank=np.array([obs["ranks"][x] for x in syms])
    volume=np.array([original['volume'][x] for x in syms])
    assert np.array_equal(w,np.where(rank<2,-.25,np.where(rank>=18,.25,0.)))
    amount=9800.
    out=[]
    for k in range(len(modes)):
        cap=np.minimum(amount*.25,volume*.0025)
        targets=np.clip(w*amount,-cap,cap)
        hit=compensate.py_func(w,targets,rank,volume,amount,np.ones_like(w,dtype=bool),k,.0025,.25)
        assert hit and (abs(targets)<=cap+1.e-7).all() and sum(abs(targets))<=amount+1.e-7
        out.append(dict(zip(syms,w.tolist() if k==0 else (targets/amount).tolist())))
    return out

def replay(key):
    folder=Path('evaluations/live/aligned/evidence')/key
    manifest=read(folder/'trial.json')
    latest=read(folder/'status.json')["through"]
    profiles=select(folder)
    version=manifest["versions"]["rate"]
    start=manifest["start"]
    names=manifest["symbols"]
    states=[new_account(read(folder/'rate/model.json'),version,start) for _ in profiles]
    with TemporaryDirectory() as temp:
        for boundary in range(start,latest+1,3600):
            end=boundary==manifest["end"]
            root=folder/'events'/str(boundary)
            signal=read(root/'decision.json') if not end else None
            charges=read(root/'funding.json') if not end else None
            event=read(root/'market.json')
            for i,s in enumerate(states):
                arm=deepcopy(signal)
                if boundary==start:
                    arm['targets']['rate']['weights']=profiles[i]
                elif not end:
                    assert not arm["targets"]["rate"]["due"]
                advance(s,Path(temp)/str(i),"rate",arm,event,charges,end)
        compare_data(read(folder/'rate/paper.json'),states[0],"rate")
    result=[]
    for i,s in enumerate(states):
        for h in s['hours']:
            assert not h['invalid']
        seq=[sum(h["pnl"].values()) for h in s["hours"]]
        chosen=s["forecasts"][0]["allocation"]["weights"]
        opening={sym:round(w*1.e4,2) for sym,w in chosen.items() if w}
        if seq:
            report=rate_summary(seq,10000)
            assert abs(report["net"]-sum(s["mark"]["nav"].values()))<1e-6
            net,rate,dd=report['net'],report['usdt_per_hour'],report['max_dd_pct']
        else:
            net=rate=dd=None
        result.append([modes[i],utc(start),utc(latest),len(seq),net,rate,dd,round(1.e4*sum(chosen.values()),4),sum(abs(v) for v in opening.values()),sum(t['fee'] for t in s["trades"]),sum(x['funding'] for x in s["positions"].values()),len(s['trades']),json.dumps(opening)])
    fields=["仓位处理","开始 UTC","结束 UTC（不含）","自然小时","累计净收益 USDT","每小时净收益 USDT","最大回撤 %","开仓目标净敞口 USDT","开仓目标总金额 USDT","手续费","资金费","成交笔数","开仓目标明细"]
    write_csv(folder/"capacity.csv",fields,result)
    write_csv(outdir/"capacity.csv",fields,result)
    print("capacity", len(seq),[(r[0],r[7],None if not r[3] else round(r[5],4)) for r in result],flush=True)

