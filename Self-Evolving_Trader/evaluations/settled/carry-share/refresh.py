from timing import *
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from stability import test as verify_response
from bootstrap import intervals
from restarts import rolling
from selection import ranked
from vintages import OPTIONS, BANDS, research

def job(task):
    if task=="restarts":
        rolling()
        intervals()
    elif task=="response":
        verify_response()
    elif task=="design":
        write('design',collect("2022-01-01","2025-01-01",DESIGN,EXPLORE,RULES,NAMES,True,score))
    elif task=="momentum":
        write('momentum-design',collect("2022-01-01","2025-01-01",DESIGN,EXPLORE,ROLL,NAMES,True,graded))
        options=ranked()
        print('updated rank',options,flush=True)
        write('next',collect("2025-01-01","2026-12-25",COMPARE,EXPLORE,options,NAMES,True,graded))
    return task
def phase_subset(cfg):
    stage,index,total=cfg
    entry,labels,producer=(EXPLORE,OPTIONS,research) if stage=='layers' else (tuple(range(144)),(CONTROL,"7日线性","7日强弱"),graded)
    return stage,collect("2022-01-01","2026-12-25",BANDS,entry[index::total],labels,NAMES,index==0,producer)
if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=14,mp_context=get_context("spawn"))as pool:
        ops=[pool.submit(job,name)for name in ("response","design","momentum","restarts")]
        subs=[pool.submit(phase_subset,(tag,i,n))for tag,n in (("layers",4),("periodic",6))for i in range(n)]
        results={"periodic":[],"layers":[]}
        for sub in subs:
            stage,rows=sub.result()
            results[stage].extend(rows)
        for tag,rows in results.items():
            write(tag,rows)
        for op in ops:print("finish",op.result(),flush=True)

