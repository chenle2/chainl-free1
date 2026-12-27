from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

from rolling import DIRECTION, MASKS, ROOT, name
from sim.adaptive import normalized
from sim.basket import utc
from sim.net_rate import factors, weights
from sim.neutral_share import configure
from sim.rate_audit import write_csv
from sim.validate_accounts import execution, load_models

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"carry-share"))
from study import E, NAMES, OUT, PathResult, STD, STRESS, timeline  # noqa: E402


FAMILIES = (*NAMES,"ridge-short")
SLICES = {"design":("2024-01-01","2026-01-01"),"audit":("2026-01-01","2026-12-25"),
          "full":("2024-01-01","2026-12-25")}
PARAMS=dict(hours=168,clip=.2,cost_bps=20.0,sensitivity=.02,spacing=6)
HEAD=["模型","时段","仓位上限","启动小时或情景","因素组合","完整小时数","每小时净收益 USDT","最大回撤 %",
      "最佳日按零计每小时收益","最佳三日按零计每小时收益","换仓额 USDT","成交成本 USDT","资金费 USDT",
      "平均名义仓位 USDT","成交笔数","净值耗尽时刻","信号调整次数","比较次数","不同仓位次数","平均绝对换仓差"]
EXPLORATION=(0,1,2,3,4,5,27,51,74,99,121,143)


def load_scores(mo):
    p=mo.view.panel
    begin=mo.initial-3
    with np.load(DIRECTION/(utc(mo.start)[:7]+".npz"),allow_pickle=False) as file:
        if file["prior"]>p.time[begin] or not np.array_equal(p.time[begin:],file["time"]):
            raise ValueError("预测时点与行情不符")
        if list(p.symbols)!=list(file["symbols"]) or tuple(file["masks"])!=MASKS:
            raise ValueError("合约顺序或交易因素集合不一致")
        values=file["scores"]
    scores={}
    for mask,result in zip(MASKS,values):
        mat=np.zeros_like(p.close)
        mat[begin:]=result
        scores[mask]=mat
    np.testing.assert_array_equal(weights(scores[0],1,"short",4),mo.inputs.baskets["ridge"])
    return scores


def variants(mo, scores, mode, masks):
    p=mo.view.panel
    weekly=factors(p)
    levels=normalized(weekly["skew",672])
    bear={NAMES[0]:levels+.5*normalized(weekly["momentum_carry",336]),
          NAMES[1]:levels+.5*normalized(weekly["risk",336])}
    for family in NAMES:
        np.testing.assert_array_equal(weights(bear[family],1,"short",4),mo.alternative[family])
    modified=[]
    for mask in masks:
        ridge=weights(scores[mask],1,"short",4)
        new_inputs=replace(mo.inputs,baskets={**mo.inputs.baskets,"ridge":ridge})
        new_hedge=dict(mo.alternative)
        if mode in ("both","cycle"):
            for family in NAMES:
                score=bear[family]+.5*(scores[mask]-scores[0])
                new_hedge[family]=weights(score,1,"short",4)
        signal=mo.inputs if mode=="cycle" else new_inputs
        modified.append((mask,signal,new_hedge))
    return modified


def configure_all(mo, families, ridge):
    opt={n:configure(m,PARAMS)for n,m in mo.models.items()if n in families}
    if "ridge-short" in families:
        opt["ridge-short"]=ridge
    cap={name:dict(m,reinvest=False) for name,m in opt.items()}
    return replace(mo,models=opt),replace(mo,models=cap)


def tasks(anchors, number):
    for phase in anchors:
        yield str(phase),phase,1,STD
    if number == 0:
        yield "stress",0,1,STRESS
        yield "later",0,2,STD


def compute(spec):
    index,batches,group,mode,window,labels,families,output,dates,keep=spec
    profiles=tuple(tasks(group,index))
    results=defaultdict(PathResult)
    _,ridge=load_models(E/"live/aligned/evidence/d26-03",["ridge-short"])
    for mo in timeline(*SLICES[window]):
        current=utc(mo.start)[:7]
        year=current[:4]
        bands=[year]
        if current>="2026-10":
            bands.append("latest")
        if dates:
            bands.append("continuous")
        compound,limited=configure_all(mo,families,ridge["ridge-short"])
        choices=variants(mo,load_scores(mo),mode,labels)
        for family in families:
            m=compound.models[family]
            for tag,phase,lag,fee in profiles:
                base=None
                for mask,pred,hedge in choices:
                    w,cadence=execution(mo.view,mo.initial,phase,lag,m,None,pred,mo.previous.get(family),
                                        hedge.get(family),mo.neutral.get(family))
                    assert cadence==6 and np.max(abs(w).sum(axis=1))<=1.000001
                    if mask==0:
                        expected=compound.plan(family,phase,lag)
                        np.testing.assert_array_equal(w,expected[0])
                        base=w
                    t=slice(mo.initial+phase-1-lag,len(w)-1-lag,6)
                    delta=abs(w[t]-base[t]).sum(axis=1)
                    changed=abs(pred.baskets["ridge"][t]-mo.inputs.baskets["ridge"][t]).sum(axis=1)
                    counts=np.array([np.count_nonzero(changed>1.e-8),len(delta),np.count_nonzero(delta>1.e-8),delta.sum()])
                    caps=(("固定",limited),("复投",compound)) if m.get("reinvest") else (("固定",limited),)
                    for cap,plan in caps:
                        for band in bands:
                            key=(family,band,cap,tag,name(mask))
                            results[key].step(plan,family,phase,lag,fee,w,counts)
        if index==0:
            print(current,len(choices),len(results),flush=True)
    rows=[]
    daily={}
    for key,state in results.items():
        values=state.metrics()
        values[-1]=state.calls[3]/max(1,state.calls[1])
        rows.append([*key,*values])
        if keep and key[3].isdigit() and key[1] not in ("latest","continuous"):
            daily["|".join(key)]=np.concatenate(state.pnl).reshape(-1,24).sum(1)
    if daily:
        np.savez_compressed(output/f"daily-{index}.npz",**daily)
    return rows


def audit(rows):
    known={}
    with (OUT/"phase-shares-detail.csv").open(encoding="utf-8-sig") as file:
        for row in list(csv.reader(file))[1:]:
            if row[5]=="6-动态-历史":
                known[row[0],row[1],row[4]]=row
    checks=0
    for record in rows:
        family,window,cap,tag,alpha=record[:5]
        if cap!="复投" or alpha!="core" or window=="continuous":
            continue
        ref=known.get((family,window,tag))
        if ref is None:continue
        np.testing.assert_allclose(record[5:15],np.array(ref[6:16],dtype=float),rtol=1.e-8,atol=1.e-6)
        checks+=1
    if not checks:
        raise ValueError("没有找到原组合的历史对照")
    print("reference",checks,flush=True)


def main(args):
    labels=tuple(args.masks) if args.masks else MASKS
    if labels[0]!=0 or len(set(labels))!=len(labels):raise ValueError("基准缺失或重复")
    families=FAMILIES if args.mode=="ridge" else NAMES
    times=EXPLORATION if args.explore else tuple(range(144))
    workers=min(args.workers,len(times))
    output=ROOT/args.save
    output.mkdir(parents=True,exist_ok=True)
    inputs=[(k,workers,times[k::workers],args.mode,args.window,labels,families,output,args.continuous,args.daily)for k in range(workers)]
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn"))as pool:
        rows=sum(pool.map(compute,inputs),[])
    audit(rows)
    write_csv(output/"accounts.csv",HEAD,rows)
    print("paths",len(rows),"invalid",sum(1 for v in rows if v[15]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--save",required=True)
    parser.add_argument("--mode",choices=("ridge","cycle","both"),required=True)
    parser.add_argument("--window",choices=tuple(SLICES),required=True)
    parser.add_argument("--workers",type=int,default=16)
    parser.add_argument("--explore",action="store_true")
    parser.add_argument("--daily",action="store_true")
    parser.add_argument("--continuous",action="store_true")
    parser.add_argument("--masks",type=int,nargs="+")
    main(parser.parse_args())
