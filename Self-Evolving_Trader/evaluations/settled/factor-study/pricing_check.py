from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json
from collections import defaultdict
import numpy as np

from compare_models import NAMES, OUT, PARAMS, STD, execution, configure
from execution import load_books,compare_cost
from rolling import ROOT
from sim.basket import timestamp
from sim.rate_audit import write_csv
from switching import baseline,liquidity,retention


OPTIONS=("core","confirm")


class Reselection:
    def __init__(self):
        self.last=None

    def __call__(self,mo,name,phase,lag,funding,rules,verify):
        if self.last!=mo.start:
            self.levels=baseline(mo.view.panel)
            self.costs=liquidity(mo.view,STD)
            self.last=mo.start
        config=configure(mo.models[name],PARAMS)
        for option in rules:
            hedge=retention(self.levels[NAMES.index(name)],self.costs,mo.initial+phase,lag,option)
            weights,stride=execution(mo.view,mo.initial,phase,lag,config,None,mo.inputs,mo.previous[name],hedge,mo.neutral[name])
            assert stride==6
            yield option,weights,np.zeros(4)


def price(job):
    name,period,sec,tag=job
    begin="2026-10-01"if period!="year"else"2026-01-01"
    cutoff=[timestamp("2026-12-04")] if period=="idle" else []
    stats=compare_cost(load_books(sec),begin,"2026-12-25",OPTIONS,Reselection(),[name],tag,cutoff)
    return tag,len(stats)


def main(args):
    cases=[(NAMES[0],w,args.limit,f"{args.save}-{w}") for w in ("year","quarter","idle")]
    with ProcessPoolExecutor(max_workers=3,mp_context=get_context("spawn"))as pool:
        results=list(pool.map(price,cases))
    output=[]
    gaps=defaultdict(dict)
    base=OUT/"execution"
    for label,n in results:
        rows=list(csv.reader((base/(label+".csv")).open(encoding="utf-8-sig")))
        assert len(rows)==n+1
        output.extend([[label]+row for row in rows[1:]])
        for k,v in json.loads((base/(label+".json")).read_text()).items():
            for r in v:
                key=(r[1],r[3]>0)
                if key not in gaps[k]or abs(gaps[k][key][3])<abs(r[3]):
                    gaps[k][key]=r
    write_csv(ROOT/(args.save+".csv"),["时段",*rows[0]],output)
    table={k:list(v.values())for k,v in gaps.items()}
    (ROOT/(args.save+".json")).write_text(json.dumps(table))
    (base/(args.save+".json")).write_text(json.dumps(table))
    print(len(output),sum(int(r[13])for r in output),sum(int(r[14])for r in output),len(gaps))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--save",required=True)
    cli.add_argument("--limit",type=int,default=300)
    main(cli.parse_args())
