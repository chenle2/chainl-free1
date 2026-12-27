from pathlib import Path
import numpy as np
from sim.basket import timestamp,utc
from microstructure.watch import atomic_json
import csv,sys,json
from minute_data import ROOT
def repairs(year,differences,daily,aggregated,trades):
    def table(name):
        if name=='none':return []
        return list(csv.reader((ROOT/(name+".csv")).open(encoding='utf-8-sig')))[1:]
    need={(row[1],row[2][:10],int(row[2][11:13]))for row in table(differences)}
    src={}
    for mode,key in (("slices",daily),("independent",aggregated),("raw",trades)):
        for r in table(key):
            s,date=r[:2]
            if mode=="slices":
                slots=[h for sym,t,h in need if s==sym and t==date and str(h)not in r[5].split(',')]
            else:
                slots=list(map(int,r[8].split(',')))if r[8]else []
            for h in slots:src[s,date,h]=mode+"/"+s+"-"+date+".npz"
    assert all(date.startswith(year)for s,date,h in need)
    groups={}
    for row in table(differences):
        key=row[1],row[2][:10],int(row[2][11:13])
        groups.setdefault(key,[]).append(row)
    for (s,date,hour),evidence in groups.items():
        if (s,date,hour)in src or {r[3]for r in evidence}!={"open"}:continue
        path="raw/"+s+"-"+date+".npz"
        if not (ROOT/path).is_file():continue
        with np.load(ROOT/path,allow_pickle=False)as raw:
            prices=raw['values'][hour*60:hour*60+60]
            occupied=np.flatnonzero(prices[:,4]>0)
            assert len(occupied) and occupied[0]>0 and abs(float(evidence[0][5])-prices[occupied[0],0])<1.e-8
            src[s,date,hour]=path
    unresolved=need-set(src)
    print("audit",len(need),len(src),len(unresolved),sorted(unresolved)[:7],flush=True)
    assert need==set(src)
    items=[dict(symbol=s,date=d,hour=h,path=f)for (s,d,h),f in sorted(src.items())]
    for f in set(src.values()):
        with np.load(ROOT/f,allow_pickle=False)as data:
            assert data["values"].shape==(1440,7)
    atomic_json(ROOT/("repairs-"+year+".json"),items)
    print('finish',year,len(items))
if __name__=='__main__':repairs(*sys.argv[1:])
