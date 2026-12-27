from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
import sys
import csv
from execution import *
from timing import graded,CONTROL
from study import DOC

@lru_cache(maxsize=1)
def books(horizon):
    return load_books(horizon)

def project(task):
    subset,name,stage,horizon,intervention,save=task
    selected=(CONTROL,"7日线性","7日强弱") if not intervention else (CONTROL,"7日线性")
    first="2026-01-01" if stage=="year" else "2026-10-01"
    sample=books(horizon)
    prices=compare_cost(sample,first,"2026-12-25",selected,graded,[name],save,intervention)
    return save,len(prices)

def parallel(run_id,limit):
    plan=[]
    for i,n in enumerate(NAMES):
        for stage in ['year','quarter','idle']:
            pause=[timestamp('2026-12-04')] if stage=="idle" else []
            plan.append((i,n,stage,limit,pause,f"{run_id}-{i}-{stage}"))
    folder=OUT/"execution"
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context("spawn")) as executor:
        reports=list(executor.map(project,plan))
    kept=defaultdict(dict)
    rows=[]
    for file,count in reports:
        source=list(csv.reader((folder/(file+'.csv')).open(encoding="utf-8-sig")))
        assert len(source)==count+1
        rows.extend([[file]+r for r in source[1:]])
        gaps=json.loads((folder/(file+".json")).read_text())
        for key,events in gaps.items():
            for event in events:
                kind=(event[1],event[3]>0)
                if kind not in kept[key] or abs(kept[key][kind][3])<abs(event[3]):
                    kept[key][kind]=event
    write_csv(folder/(run_id+".csv"),["子样本"]+source[0],rows)
    (folder/(run_id+".json")).write_text(json.dumps({k:list(d.values())for k,d in kept.items()}))
    print("all",len(rows),sum(int(r[13])for r in rows),sum(int(r[14])for r in rows),len(kept),sum(map(len,kept.values())))
if __name__=="__main__":
    parallel(sys.argv[1],int(sys.argv[2]))

