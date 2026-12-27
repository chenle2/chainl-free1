from pathlib import Path
from math import fsum, isclose
from collections import defaultdict
import csv, json, re, sys
from sim.group_ledger import read
from sim.reconcile import recompute
from sim.live_table import aggregate,write
from sim.attribution import compare
from sim.basket import timestamp,utc

root=Path("evaluations/live")
def labels():
    import web
    body=(Path(web.__file__).parent/"static/monitor.html").read_text()
    lookup=json.loads(re.search(r'const accountNames=(\{.+\});',body)[1])
    for group,noun in (("momentum","动量"),("volatility","波动率")):
        for kind,title in (("selloff-","普跌减仓"),("direction-blend-","方向切换"),("direction-selloff-","减仓优先"),("direction-first-selloff-","方向优先")):
            lookup[kind+group]=noun+" · "+title
    return lookup

def describe(key,family,lookup):
    if family=="relative":
        noun="动量" if key.endswith("momentum") else "波动率"
        variant="多空与空头择优" if key.startswith("choice-") else "向多空组合调整" if key.startswith("relative-") else "原分批组合"
        return noun+" · "+variant
    if family not in ("adaptive","staggered"):
        return lookup[key]
    noun="动量" if key.endswith("momentum") else "波动率"
    action=next((label for prefix,label in (("adaptive-6h-","6 小时分批"),("adaptive-12h-","12 小时分批"),("adaptive-","48 小时更新")) if key.startswith(prefix)),"固定 25%")
    return noun+" · "+action

def calculate(tag,source):
    named=labels()
    collections=(
        ("legacy","原账户",24,root/"evidence"/tag if source is None else source),
        ("aligned","同步模拟",29,root/"aligned/evidence"/tag if source is None else source/"synchronized"),
        ("adaptive","占比对照",4,root/"adaptive"),
        ("staggered","分批对照",8,root/"staggered")
    )
    if (root/"relative/status.json").exists():
        collections=collections+(("relative","相对收益对照",6,root/"relative"),)
    batches=[]
    markets={}
    stops=set()
    for key,tagname,count,folder in collections:
        group=sorted(p.parent.name for p in folder.glob("*/paper.json"))
        assert len(group)==count
        allruns={}
        endings=set()
        for name in group:
            d=recompute(folder,name)
            if d["valid"]!=d["completed"]:
                assert key=="legacy" and tag=="d26-12" and d["completed"]==d["valid"]+1 and d["hourly_net"][-1] is None
                assert timestamp(d["first"])+d["completed"]*3600==1798286400 and not d["invalid"]
                continue
            assert not d['invalid'] and d['valid']==d['completed'] and d['capital']==10000.
            since=timestamp(d['first'])
            stop=since+3600*d['valid']
            stops.add(stop)
            endings.add(stop)
            allruns[name]=d
        assert len(endings)==1 and len(allruns)==(16 if key=="legacy" else count)
        begin=max(timestamp(z['first'])for z in allruns.values())
        records=[]
        for name,d in allruns.items():
            state=read(folder/name/"paper.json")
            offset=(begin-state["first"])//3600
            pnl=d["hourly_net"][offset:]
            assert len(pnl)==(stop-begin)//3600
            bills=defaultdict(float)
            funding=defaultdict(float)
            count_trades=defaultdict(int)
            for fill in state["trades"]:
                t=fill["ts"]//3600000*3600
                bills[t]+=fill["fee"]
                count_trades[t]+=1
            for f in state["charges"]:
                funding[f["time"]]+=fsum(f["amounts"].values())
            records.append(dict(group=key,name=name,label=describe(name,key,named),pnl=pnl,
                    fee=[bills[t]for t in range(begin,stop,3600)],funding=[funding[t]for t in range(begin,stop,3600)],
                    n=[count_trades[t]for t in range(begin,stop,3600)]))
        markets[key]=folder
        batches.append(dict(batch=key,label=tagname,start=begin,rows=records))
    original=[b for b in batches if b['batch']!='relative']
    common=max(t['start']for t in original)
    finish=min(stops)
    assert len(stops)==1 or (max(stops)-finish==3600 and max(stops)==timestamp("2026-12-27T02:00:00Z"))
    for row in batches:
        for item in row["rows"]:
            for k in ("pnl","fee","funding","n"):
                item[k]=item[k][:(finish-row["start"])//3600]
    groups_to_check=[("by-start",None,original),("same-clock",common,original)]
    if len(batches)>len(original):
        groups_to_check.extend([("all-by-start",None,batches),("all-clock",max(t["start"]for t in batches),batches)])
    for variant,origin,selection in groups_to_check:
        summary=[]
        for item in selection:
            begin=item['start'] if origin is None else origin
            if begin>=finish:continue
            offset=(begin-item["start"])//3600
            rates,detail=compare(markets[item['batch']],[v["name"]for v in item["rows"]],begin,finish)
            raw={row[0]:row for row in rates}
            for row in item["rows"]:
                pnl=row["pnl"][offset:]
                expense=raw[row["name"]]
                total,rate,dd=aggregate(10000.,pnl)
                assert isclose(expense[-1],rate,abs_tol=1e-6)
                assert isclose(expense[9],fsum(row['fee'][offset:]),abs_tol=1e-6)
                assert isclose(expense[10],fsum(row['funding'][offset:]),abs_tol=1e-6)
                assert expense[4]==sum(row["n"][offset:])
                summary.append([item["label"],row['label'],row["name"],utc(begin),utc(finish),len(pnl),rate,total,dd,
                        expense[4],expense[9],expense[10],expense[11],expense[5],expense[7]])
        if not summary:continue
        keyfunc=(lambda r:-r[6])if origin else (lambda r:(r[3],-r[6]))
        ordered=sorted(summary,key=keyfunc)
        ordered=[[round(x,8) if isinstance(x,float) else x for x in r] for r in ordered]
        write(root/(variant+".csv"),["批次","策略","模型标识","起始 UTC","截止 UTC（不含）","共同小时数","每小时净收益 USDT","累计净收益 USDT","以一万本金计算最大回撤 %","已结算区间成交数","手续费 USDT","资金费净支出 USDT","预计退出成本变化 USDT","未留存盘口成交数","可核实的价差和滑点 USDT"],ordered)
        print(variant,len(ordered),len(pnl),[(r[0],r[1],round(r[6],4))for r in ordered[:3]])
    output=dict(batches=batches,stop=finish,unavailable=8,missing_boundary=1798286400,skipped=["ridge-mix","ridge-short"])
    (root/"intervals.json").write_text(json.dumps(output,separators=(",",":"),ensure_ascii=False,allow_nan=False))
    return output
if __name__=='__main__':calculate(sys.argv[1],Path(sys.argv[2]) if len(sys.argv)>2 else None)

