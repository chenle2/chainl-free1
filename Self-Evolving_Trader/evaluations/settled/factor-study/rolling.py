from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from multiprocessing import get_context

import numpy as np

from assemble import ROOT, CACHE
from participants import GROUPS
from sim.adaptive import normalized
from sim.basket import timestamp, utc
from sim.rate_fit import month_edges
from sim.rate_learning import TrainingBlock, fit_ridge


BASE = ROOT.parents[1] / "rate-ml"
DIRECTION = ROOT / "scores"
FLAGS = ("F", "I", "B", "A")
MASKS = tuple(range(1<<len(GROUPS))) + (-1,)


def name(mask):
    if mask < 0:
        return "remove_flow"
    return "".join(flag for k,flag in enumerate(FLAGS) if mask & 2**k) or "core"


def selection(keys, groups, mask):
    if mask < 0:
        return (groups=="core") & np.asarray([not str(term).startswith("order_flow_") for term in keys])
    include = ["core"] + [group for i,group in enumerate(GROUPS) if mask & 2**i]
    return np.isin(groups, include)


def fit_month(spec):
    period, previous = spec
    with np.load(CACHE/(period+".npz"), allow_pickle=False) as src:
        x = src["scoring"]
        times = src["stamps"]
        groups = src["groups"]
        columns = src["labels"]
        symbols = src["symbols"]
        first = int(src["first"])
    if len(previous)!=12 or len(columns)!=117 or (groups=="core").sum()!=81:
        raise ValueError("月份或特征数量异常")
    blocks=[]
    for m in previous:
        with np.load(CACHE/(m+".npz"), allow_pickle=False) as train:
            if not np.array_equal(columns, train["labels"]) or not np.array_equal(groups,train["groups"]):
                raise ValueError("输入特征时序发生变化")
            if train["until"]>timestamp(period+"-01"):
                raise ValueError("预测月份混入历史数据")
            blocks.append(TrainingBlock(int(train["end"]), train["x"], train["y"]))
    last=max(b.end for b in blocks)
    if last>times[0]-21*3600:
        raise ValueError("最新训练样本距离预测时间过近")
    expected = BASE / f"{period}-48.npz"
    with np.load(expected,allow_pickle=False) as saved:
        if not np.array_equal(saved["time"][first-3:],times) or not np.array_equal(saved["symbols"],symbols):
            raise ValueError("原模型与交易因素样本的时点或币种不匹配")
        if last!=saved["prior"] or not np.array_equal(saved["terms"],columns[:81]):
            raise ValueError("原模型训练窗口或特征有变化")
        original=saved["risk_ridge"][first-3:]
    values = []
    details = []
    weights = []
    for mask in MASKS:
        use=selection(columns,groups,mask)
        subset=[TrainingBlock(b.end,np.ascontiguousarray(b.x[:,use]),b.y)for b in blocks]
        center,scale,model,fit,_=fit_ridge(subset,int(times[0]),.15)
        prediction=np.clip((x[:,:,use]-center)/scale,-6,6)@model.coef_[0]+model.intercept_[0]
        if mask==0:
            np.testing.assert_allclose(prediction,original,atol=1.e-9,rtol=1.e-8)
        pred=normalized(prediction)
        if not np.isfinite(pred).all():raise ValueError("预测输出无效")
        values.append(pred)
        coef=np.zeros((3,len(use)))
        coef[0,use]=center
        coef[1,use]=scale
        coef[2,use]=model.coef_[0]
        differences=np.sum(np.argsort(pred,axis=1)[:,:4] != np.argsort(original,axis=1)[:,:4])
        weights.append(coef)
        details.append([period,name(mask),utc(last),utc(times[0]),len(fit),int(use.sum()),float(model.intercept_[0]),
                        float(np.max(np.abs(prediction-original))),int(differences)])
    file=DIRECTION/(period+".npz")
    with file.with_suffix(".tmp").open("wb") as out:
        np.savez_compressed(out,time=times,symbols=symbols,scores=values,params=weights,
                            intercept=[v[6] for v in details],terms=columns,prior=last,masks=MASKS)
    file.with_suffix(".tmp").replace(file)
    print(period,len(details),details[0][7],flush=True)
    return details


def main(workers,end):
    DIRECTION.mkdir(exist_ok=True)
    periods=[utc(start)[:7] for start,_ in month_edges(timestamp("2023-01-01"),end)]
    jobs=[(p,periods[i-12:i])for i,p in enumerate(periods) if i>=12]
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        rows=sum(pool.map(fit_month,jobs),[])
    with (ROOT/"training.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["月份","因子","最后训练时刻","首次评分时刻","训练观测数","特征数","截距","较原模型最大评分差","前四名次变化数"])
        writer.writerows(rows)
    print("fits",len(rows),"reference_error",max(r[7]for r in rows if r[1]=="core"))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--end",type=timestamp,default="2026-12-25")
    cli.add_argument("--workers",type=int,default=10)
    args=cli.parse_args()
    main(args.workers,args.end)
