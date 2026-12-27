from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import time
import resource
import os
import sys
from pathlib import Path
from collections import defaultdict
import csv
import subprocess
import hashlib

def time_one(label):
    start=time.monotonic()
    cpu=time.process_time()
    from study import NAMES,STD,DOC,timeline
    import numpy as np
    first=f"2026-{label:02d}-01"
    stop=f"2026-{label+1:02d}-01" if label<12 else "2026-12-25"
    mo=next(timeline(first,stop))
    obs=[]
    for name in NAMES:
        for phase in range(0,144,3):
            path,perf,adverse,failed=mo.settle(name,phase,1,STD,10000.,mo.plan(name,phase,1))
            obs.append((path.sum(),float(perf[2]),perf[4],float(perf[6]),float(perf[7]),failed))
    code=hashlib.sha256(np.asarray(obs,dtype="<f8").tobytes()).hexdigest()
    return label,os.getpid(),time.monotonic()-start,time.process_time()-cpu,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,code

def active_swap():
    text=subprocess.run(["vm_stat"],capture_output=True,text=True).stdout
    d={r.split(":")[0].lower():int(r.split(":")[1].strip(" .")) for r in text.splitlines() if r.startswith(("Swapins:","Swapouts:"))}
    return d

def bench(count):
    before=active_swap()
    t0=time.monotonic()
    with ProcessPoolExecutor(max_workers=count,mp_context=get_context("spawn")) as pool:
        boot=list(pool.map(time_one,range(1,count+1)))
        assert len({s[1] for s in boot})==count
        t1=time.monotonic()
        rows=list(pool.map(time_one,range(1,13)))
        t2=time.monotonic()
    after=active_swap()
    pids=set(v[1]for v in rows)
    memory=sum(max(s[4] for s in rows if s[1]==pid) for pid in pids)
    fingerprint=hashlib.sha256("".join(s[5]for s in rows).encode('ascii')).hexdigest()
    return [count,len(rows)*2*48,t1-t0,t2-t1,sum(s[3]for s in rows),memory,max(r[4]for r in rows),after['swapins']-before['swapins'],after['swapouts']-before['swapouts'],fingerprint]

if __name__=='__main__':
    out=Path("evaluations/settled/carry-share")
    results=[]
    for count in (1,2,4,4,2,1):
        row=bench(count)
        if results:assert row[-1]==results[0][-1]
        print("pass",count,"init",round(row[2],2),"real",round(row[3],2),"cpu",round(row[4],2),"peakSum",round(row[5],1),"pages",row[7:9],row[-1][:8],flush=True)
        results.append(row)
        with (out/"cpu.csv").open("w",encoding="utf-8-sig",newline="")as h:
            output=csv.writer(h)
            output.writerow(["进程","策略月次数","初始化耗时（秒）","回放墙钟耗时（秒）","累计 CPU 秒","各进程峰值常驻内存合计 MiB","单进程峰值 MiB","全机换入页数","全机换出页数","结果摘要"])
            output.writerows(results)
        if row[8]>12000:break

