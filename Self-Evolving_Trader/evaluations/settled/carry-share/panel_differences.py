from minute_data import *
import csv
def table(label):return list(csv.reader((ROOT/(label+".csv")).open(encoding='utf-8-sig')))[1:]
def classify(year):
    tag=year[-2:]
    groups={(r[0],r[1]):r[-1].split(',') for r in table("daily-delta-"+tag)}
    tick={(r[0],r[1]):r[-2].split(',') for r in table('raw-'+tag)}
    block={(r[1],r[2][:10],r[2][11:13])for r in table('delta-'+tag)}
    entries=[]
    for sym,date,h in sorted(block):
        slot=str(int(h))
        if slot not in groups[sym,date]:
            sub='slices'
            verified=True
        else:
            sub='raw'
            verified=slot in tick[sym,date]
        path=f"{sub}/{sym}-{date}.npz"
        assert (ROOT/path).is_file()
        record=dict(symbol=sym,date=date,hour=int(h),path=path,matched=verified)
        entries.append(record)
    atomic_json(ROOT/("repairs-"+year+".json"),entries)
    print("classified",year,len(entries),sum(x['matched']for x in entries),len(set((x['date'],x['hour'])for x in entries if not x['matched'])))
if __name__=='__main__':
    for y in ('2023','2024'):classify(y)
