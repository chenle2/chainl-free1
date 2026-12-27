from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import csv
import sys
from execution import *
from vintages import research,CONTROL
from study import NAMES

EXPERIMENT=(CONTROL,"7日线性","24-动态-历史","6-动态-空仓","6-固定-空仓","12-动态-历史","6-动态-历史")
def task(spec):
    i,stage,limit,key=spec
    begin="2026-01-01" if stage=="year" else "2026-10-01"
    missing=[timestamp("2026-12-04")] if stage=="idle" else []
    prices=load_books(limit)
    report=compare_cost(prices,begin,"2026-12-25",EXPERIMENT,research,[NAMES[i]],key,missing)
    return key,len(report)
def main(label,sec):
    jobs=[(i,window,sec,f"{label}-{i}-{window}")for i in range(2)for window in ("year","quarter","idle")]
    with ProcessPoolExecutor(max_workers=6,mp_context=get_context('spawn'))as pool:
        done=list(pool.map(task,jobs))
    rows=[]
    folder=OUT/"execution"
    gaps=defaultdict(dict)
    for key,n in done:
        contents=list(csv.reader((folder/(key+".csv")).open(encoding="utf-8-sig")))
        assert len(contents)==n+1
        rows.extend([[key]+r for r in contents[1:]])
        for sample,items in json.loads((folder/(key+".json")).read_text()).items():
            for row in items:
                k=(row[1],row[3]>0)
                if k not in gaps[sample] or abs(gaps[sample][k][3])<abs(row[3]):
                    gaps[sample][k]=row
    assert len(rows)==84
    write_csv(folder/(label+".csv"),["子样本",*contents[0]],rows)
    (folder/(label+".json")).write_text(json.dumps({key:list(v.values())for key,v in gaps.items()}))
    print("finish",len(rows),sum(int(v[13])for v in rows),sum(int(v[14])for v in rows),len(gaps),sum(map(len,gaps.values())))
if __name__=="__main__":
    main(sys.argv[1],int(sys.argv[2]))
