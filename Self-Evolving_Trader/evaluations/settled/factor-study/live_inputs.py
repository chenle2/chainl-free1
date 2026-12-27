from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import time

import httpx
import numpy as np

from microstructure.position_rest import align, COLUMNS
from sim.basket import utc
from sim.group_ledger import read, frozen
from sim.live_table import write


STUDY=Path("evaluations/settled/factor-study")
HOME=STUDY/"observations"
KEYS=["主动买卖量差占比","持仓量变动","合约溢价","大户持仓比相对全体账户比"]
COLS=["生效 UTC","行情截止 UTC（不含）","合约","合约收盘价","指数收盘价","六小时主动买卖量差占比 %","24 小时持仓量变动 %",
      "合约溢价 基点","大户持仓比相对全体账户比 %","一小时大户持仓多空比","一小时全体账户多空比","近六小时涨跌幅 %"]


def factors(close,quantity,buy,index,observations):
    total=quantity.sum(axis=0)
    flow=100*(2*buy.sum(axis=0)-total)/np.where(total>0,total,np.nan)
    interest=100*np.expm1(observations[-1,:,0]-observations[0,:,0])
    premium=10000*(close/index-1)
    relative=100*np.expm1(observations[-1,:,3]-observations[-1,:,4])
    return np.stack([flow,interest,premium,relative],axis=1)


def request(client,url,params):
    for retry in range(3):
        try:
            response=client.get("https://fapi.binance.com"+url,params=params)
            response.raise_for_status()
            values=response.json()
            if not isinstance(values,list) or not values:
                raise ValueError("公开行情缺少有效的记录")
            return values
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code<500 or retry==2:raise
        except httpx.RequestError:
            if retry==2:raise
        time.sleep(1+retry)
    raise RuntimeError("行情不可用")


def observe(client,destination,stamp,name):
    path=destination/(name+".json")
    if path.exists():
        return read(path)
    end=stamp-3600
    start=end-25*3600
    spec=dict(startTime=start*1000,endTime=end*1000-1,limit=28,interval="1h")
    k=request(client,"/fapi/v1/klines",dict(spec,symbol=name))
    time.sleep(.3)
    index=request(client,"/fapi/v1/indexPriceKlines",dict(spec,pair=name))
    pd={}
    for column in COLUMNS:
        time.sleep(.3)
        query=dict(symbol=name,period="5m",startTime=(start-300)*1000,endTime=end*1000-1,limit=500)
        pd[column]=request(client,"/futures/data/"+column,query)
    item=dict(symbol=name,time=stamp,first=start,until=end,
              asof_ms=time.time_ns()//1000000,klines=k,index=index,position=pd)
    if item["asof_ms"]>=1000*stamp:raise ValueError("截止时间后不再记录新观测")
    frozen(path,item)
    return item


def extract(one):
    start=one["first"]
    end=one["until"]
    assert end==one["time"]-3600 and end*1000<one["asof_ms"]<one["time"]*1000
    times=np.arange(start,end,3600)*1000
    for field in ("klines","index"):
        rows=one[field]
        if (not np.array_equal(times,[r[0]for r in rows]) or
            not np.array_equal(times+3599999,[r[6]for r in rows])):
            raise ValueError("小时开收盘时间不一致")
    raw=align(one["position"],start,end)
    readings=raw.reshape(25,12,-1)
    valid=np.isfinite(readings)&(readings>0)
    counts=valid.sum(axis=1)
    entries=np.log(np.where(valid,readings,1.)).sum(axis=1)/np.maximum(counts,1)
    if (counts[:,[0,3,4]]<8).any():
        raise ValueError(f'{one["symbol"]} 持仓观测不足')
    close=np.array([float(r[4])for r in one["klines"]])
    volume=np.array([float(r[5])for r in one["klines"]])
    buy=np.array([float(r[9])for r in one["klines"]])
    index=float(one["index"][-1][4])
    if index<=0 or close.min()<=0 or (buy<0).any() or (buy>volume).any():
        raise ValueError("价格或成交量异常")
    f=factors(close[-1:],volume[-6:,None],buy[-6:,None],np.array([index]),entries[:,None,:])[0]
    return [utc(one["time"]),utc(end),one["symbol"],close[-1],index,*f,*np.exp(entries[-1,3:5]),(close[-1]/close[-7]-1)*100]


def capture(state,stamp):
    assert stamp%3600==0 and stamp-3600<time.time()<stamp
    names=read(state/"synchronized"/"trial.json")["symbols"]
    assert len(set(names))==20 and all(s.isalnum()for s in names)
    directory=HOME/str(stamp)
    directory.mkdir(parents=True,exist_ok=True)
    with httpx.Client(proxy=os.environ.get("CHAINL_MARKET_PROXY"),timeout=12.,trust_env=False)as client:
        with ThreadPoolExecutor(2)as workers:
            all_data=list(workers.map(lambda name:observe(client,directory,stamp,name),names))
    outputs=[extract(data) for data in all_data]
    assert np.isfinite(np.asarray([r[3:]for r in outputs])).all()
    file=directory/"factors.csv"
    write(file,COLS,outputs)
    identity={item.name:hashlib.sha256(item.read_bytes()).hexdigest()for item in sorted(directory.glob("*USDT.json"))}
    identity[file.name]=hashlib.sha256(file.read_bytes()).hexdigest()
    if (directory/"issued.json").exists():
        receipt=read(directory/"issued.json")
        assert receipt["sha256"]==identity
    else:
        receipt=dict(time=stamp,issued_ms=time.time_ns()//1000000,sha256=identity)
        assert receipt["issued_ms"]<1000*stamp
        frozen(directory/"issued.json",receipt)
    print("snapshot",utc(stamp),len(outputs),stamp-receipt["issued_ms"]/1000,identity[file.name],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("hour",type=int)
    args=parser.parse_args()
    capture(args.root,args.hour)
