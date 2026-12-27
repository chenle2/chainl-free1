from vintages import *
import sys

WIDE=["固定25%","7日线性","24-动态-历史","6-动态-空仓","6-动态-历史","6-固定-空仓","6-固定-历史","12-动态-历史"]
def validate(chunks):
    phases=tuple(range(144))
    jobs=[(phases[i::chunks],WIDE,i==0)for i in range(chunks)]
    with ProcessPoolExecutor(max_workers=chunks,mp_context=get_context("spawn")) as pool:
        rows=sum(pool.map(worker,jobs),[])
    assert len(rows)==len(BANDS)*len(NAMES)*len(WIDE)*(len(phases)+2)
    for name in NAMES:
        for period,_,_ in BANDS:
            for rule in WIDE:
                assert len({r[4] for r in rows if (r[0],r[1],r[5])==(name,period,rule)})==146
    write("phase-shares",rows)
if __name__=="__main__":
    validate(int(sys.argv[1]))

