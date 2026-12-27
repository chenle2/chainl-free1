from pathlib import Path
from hashlib import sha256
import csv,sys,json,zipfile
from tempfile import TemporaryDirectory
from sim.group_ledger import verify,read
from sim.reconcile import recompute
from sim.valuation_intervals import totals
from sim.basket import utc,timestamp

e=Path("evaluations")
reports=e/"settled"
root=e/"live"
def assemble(legacy,tag):
    sources={"original":root/"evidence"/legacy,"aligned":root/"aligned/evidence"/tag,"adaptive":root/"adaptive","staggered":root/"staggered"}
    include_relative=(root/"relative/status.json").exists()
    if include_relative:sources["relative"]=root/"relative"
    include_entry=(root/"confirmation/status.json").exists()
    if include_entry:sources["confirmation"]=root/"confirmation"
    include_gap=(root/"disparity/status.json").exists()
    if include_gap:sources["disparity"]=root/"disparity"
    include_part=(root/"participation/status.json").exists()
    if include_part:sources["participation"]=root/"participation"
    paths={}
    def add(filename,key):
        if filename.is_symlink()or not filename.is_file() or any(c.startswith('.') for c in filename.parts):
            raise ValueError(filename)
        if filename.suffix not in (".csv",".json",".patch",".py",".jsonl") and key!="code/AGENTS.md":raise ValueError(filename)
        if key in paths:raise ValueError(key)
        paths[key]=filename
    def include(folder,prefix,suffix):
        for path in folder.rglob("*"):
            if path.is_file() and path.suffix in suffix and not path.name.startswith('.'):
                add(path,prefix+"/"+str(path.relative_to(folder)))
    for role,folder in sources.items():
        include(folder,'ledgers/'+role,(".json",".csv"))
    for name in ("by-start","same-clock","hourly","summary","combined-hours"):
        add(root/(name+".csv"),name+".csv")
    if include_relative:
        add(root/"all-by-start.csv","all-by-start.csv")
        if (root/"all-clock.csv").is_file():add(root/"all-clock.csv","all-clock.csv")
    if (root/"studies.json").exists():add(root/"studies.json","studies.json")
    add(root/"intervals.json","intervals.json")
    issue=root/"closing-1798286400"
    for file in ("shared.json","receipts.json","verified.json","review.csv","digests.json","applied.json","rebalance-comparison.csv","rebalance-alternative.csv"):
        if (issue/file).is_file():add(issue/file,"valuation/"+file)
    include(issue/"original","valuation/original",(".json",))
    assert all(sha256((issue/k).read_bytes()).hexdigest()==v for k,v in read(issue/"digests.json").items())
    for trial in (root/"clock-audits",root/"daily-audits"):
        if trial.exists():include(trial,"valuation/"+trial.name,(".csv",".json"))
    if (root/"all-75.csv").is_file():add(root/"all-75.csv","all-75.csv")
    if (root/"all-78.csv").is_file():add(root/"all-78.csv","all-78.csv")
    if (root/"all-82.csv").is_file():add(root/"all-82.csv","all-82.csv")
    for name in ("compute.csv","comparison.json","migration/acceptance.json","migration/feeds-joined.json"):
        add(root/"handoff"/name,'migration/'+Path(name).name)
    add(Path.cwd().parent/"AGENTS.md","code/AGENTS.md")
    for trial in ("proposals","experience","iterations","regimes","post-depth","diagnosis","case-audits","lag","conditional","marginal","revisions","retention","studies-next"):
        include(root/trial,"research/"+trial,(".csv",".json"))
    lessons=Path("knowledge/cards/market_reviews")
    include(lessons,"knowledge/cards/market_reviews",(".jsonl",".json",".csv"))
    record=read(lessons/"index.json")
    with (lessons/"cases.csv").open(encoding="utf-8-sig") as reader:
        articles=list(csv.reader(reader))[1:]
    actual=[json.loads(line) for path in lessons.glob("*.jsonl") for line in path.read_text().splitlines() if line]
    keys={(r[0],r[1],int(r[-1]))for r in articles}
    assert record["case_count"]==len(articles)==len(keys)==len(actual)
    assert keys=={(a["card_id"],a["cycle"],a["meta"]["version"])for a in actual}
    assert all(a["meta"]["live_eligible"] is False and a["meta"]["end_time"]*1000<=a["meta"]["available_ms"]<=record["available_ms"] for a in actual)
    for hold in (lessons/"history").iterdir():
        assert sha256((hold/"cases.csv").read_bytes()).hexdigest()==hold.name
    for name,signature in record["activity"].items():
        path=(reports/"factor-study/iteration/activity"/name).resolve()
        assert path.is_relative_to((reports/"factor-study").resolve()) and sha256(path.read_bytes()).hexdigest()==signature
    cards=Path("knowledge/cards/portfolio")
    index=read(cards/"index.json")
    assert index["through"]==read(root/"diagnosis/index.json")["through"]==read(root/"experience/index.json")["through"]
    assert index["count"]==read(root/"diagnosis/index.json")["segments"]
    add(cards/"index.json","knowledge/cards/portfolio/index.json")
    for key,digest in index["files"].items():
        f=cards/index["collection"]/key
        assert sha256(f.read_bytes()).hexdigest()==digest
        add(f,"knowledge/cards/portfolio/"+index["collection"]+"/"+key)
    for record in sorted((cards/"history").glob("*.json")):
        assert sha256(record.read_bytes()).hexdigest()==record.stem
        meta=read(record)
        add(record,"knowledge/cards/portfolio/history/"+record.name)
        for name,digest in meta["files"].items():
            source=cards/meta["collection"]/name
            assert sha256(source.read_bytes()).hexdigest()==digest
            inner="knowledge/cards/portfolio/"+meta["collection"]+"/"+name
            if inner not in paths:add(source,inner)
    include(root/"turnover","turnover",(".csv",))
    include(root/"indicative","intrahour",(".json",".csv"))
    include(root/"handoff/research/evaluations/live/funding-proof","funding",(".csv",".json"))
    for mode,path in (("code",reports),("code/initial",reports/"carry-share/pre-threshold"),("code/phased",reports/"carry-share/before-relative"),("code/relative",reports/"carry-share/before-confirmation"),("code/confirmation",reports/"carry-share/before-entry-report"),("code/entry-report",reports/"carry-share/before-position-report"),("code/position-report",reports/"carry-share/before-depth-worker"),("code/depth-worker",reports/"carry-share/before-interval-report"),("code/interval-report",reports/"carry-share/before-offset-execution"),("code/offset",reports/"carry-share/before-all-batches"),("code/price-report",reports/"carry-share/before-participation"),("code/participation",reports/"carry-share/before-crowd-report"),("code/cohort-report",reports/"carry-share/before-client-recovery"),("code/quote-recovery",reports/"carry-share/before-iteration"),("code/iteration",reports/"carry-share/before-pending-allocation"),("code/pending",reports/"carry-share/before-latency-compare"),("code/latency",reports/"carry-share/before-conditional-pilot"),("code/pilot",reports/"carry-share/before-legacy-capital"),("code/conditional",reports/"carry-share/before-advice-review"),("code/review",reports/"carry-share/before-isolated-actions"),("code/retention",reports/"carry-share/before-contract-evidence"),("code/contract-evidence",reports/"carry-share/before-annual-dashboard"),("code/annual",reports/"carry-share/before-partial-volume"),("code/partial-volume",reports/"carry-share/before-lab-sensitivity"),("code/lab-test",reports/"carry-share/before-minute-replay"),("code/minute-replay",reports/"carry-share/before-depth-integrity"),("code/integrity",reports/"carry-share/before-partial-match"),("code/partial-match",reports/"carry-share/before-individual"),("code/individual",reports/"carry-share/before-scheduled-exit"),("code/scheduled-exit",reports/"carry-share/before-comparable-replay"),("code/comparable-replay",reports/"carry-share/before-csv-replay"),("code/direct-export",reports/"carry-share/before-early-replay"),("code/early-replay",reports/"carry-share/before-forward")):
        for fname in ("chainl-paper-ac627d6.patch","source.sha256.json"):add(path/fname,mode+"/"+fname)
        assert sha256((path/'chainl-paper-ac627d6.patch').read_bytes()).hexdigest()==read(path/"source.sha256.json")["sha256"]
    for path in (reports/"complete").glob("*.csv"): add(path,"performance/"+path.name)
    for name in ("models","matched-pricing","phase-shares","layer-stress","layer-start-summary","execution-delay","consensus","conflict","entry-split","funding-restarts","rebound-positions","paying-positions","minute-verify","extreme-verify","may-crash","whole-all-pairs","long-trail-pairs","gated-exits","taker-prior","taker-2025","taker-overall","taker-recent","taker-quarter","taker-validation","relative-comparison","relative-starts","relative-sensitivity","allocation","recomputed-price"):
        path=reports/"carry-share"/(name+".csv")
        if path.is_file():add(path,'research/'+path.name)
    for name in ("minute-events/checkpoints.csv","minute-events/influential-days.csv","minute-events/trade-impact.csv","minute-events/possible/trades.csv","fresh-staggered/summary.csv","fresh-adaptive/summary.csv","fresh-aligned/summary.csv","execution/joint-timing.csv","relative-reused18/summary.csv","relative-reused18/starts.csv"):
        add(reports/"carry-share"/name,"research/"+name)
    for name in ("five-year-check.csv","repairs-2025.json","repairs-2022.json","repairs-2023.json","repairs-2024.json"):
        add(root/"handoff/research/evaluations/settled/minute-paths"/name,"quality/"+name)
    for path in (reports/"carry-share").glob("*.py"):
        add(path,"research/programs/"+path.name)
    include(reports/"factor-study","research/transactions",(".csv",".json",".py"))
    with (root/'same-clock.csv').open(encoding="utf-8-sig")as f:
        rows=list(csv.reader(f))[1:]
    missing=read(root/"intervals.json")["unavailable"]
    assert missing==(8 if legacy=="d26-12" else 0)
    assert len(rows)==65-missing and len({tuple(r[3:6])for r in rows})==1
    active=rows
    if include_relative and (root/"all-clock.csv").is_file():
        with (root/"all-clock.csv").open(encoding="utf-8-sig")as f:active=list(csv.reader(f))[1:]
        assert len(active)==71-missing and len({tuple(r[3:6])for r in active})==1
    roles={"相对收益对照":"relative","原账户":"original","同步模拟":"aligned","占比对照":"adaptive","分批对照":"staggered"}
    last=[]
    if include_entry:
        roles["入选复核"]="confirmation"
        if (root/"all-75.csv").is_file():
            with (root/"all-75.csv").open(encoding="utf-8-sig")as f:last=list(csv.reader(f))[1:]
            assert len(last)==75 and len({tuple(r[3:6])for r in last})==1
            assert last[0][4]==active[0][4]
    extra=[]
    if include_gap:
        roles["持仓差异"]="disparity"
        if (root/"all-78.csv").is_file():
            with (root/"all-78.csv").open(encoding="utf-8-sig")as f:extra=list(csv.reader(f))[1:]
            assert len(extra)==78 and len({tuple(r[3:6])for r in extra})==1
            assert [r for r in extra if r[0]!="持仓差异"]==last
    all_accounts=[]
    if include_part:
        roles["账户比例对照"]="participation"
        if (root/"all-82.csv").is_file():
            with (root/"all-82.csv").open(encoding="utf-8-sig")as file:all_accounts=list(csv.reader(file))[1:]
            assert len(all_accounts)==82 and len({tuple(r[3:6])for r in all_accounts})==1 and all_accounts[0][4]==active[0][4]
    stop=timestamp(rows[0][4])
    start=timestamp(rows[0][3])
    meta=dict(common_from=utc(start),common_to=utc(stop),hours=(stop-start)//3600,group_count=len(rows),pending_depth=missing,compared_including_relative=len(active),all_from=active[0][3],all_until=active[0][4],base_commit=read(reports/"source.sha256.json")["base"],paper=True,sha256={})
    if include_entry:
        status=read(root/"confirmation/status.json")
        meta["confirmation"]=dict(first=utc(status["first"]),through=utc(status["through"]),hours=status["hours"],finished=status["finished"],common_count=len(last))
    if include_gap:
        status=read(root/"disparity/status.json")
        meta["positions"]=dict(first=utc(status["first"]),through=utc(status["through"]),hours=status["hours"],finished=status["finished"],common_count=len(extra))
    if include_part:
        status=read(root/"participation/status.json")
        meta["component_test"]=dict(first=utc(status["first"]),through=utc(status["through"]),hours=status["hours"],finished=status["finished"],common_count=len(all_accounts))
    output=e/"chainl-observation.zip"
    part=output.with_suffix('.part')
    with zipfile.ZipFile(part,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=4)as z:
        for key,src in sorted(paths.items()):
            raw=src.read_bytes()
            meta["sha256"][key]=sha256(raw).hexdigest()
            z.writestr(key,raw)
        z.writestr("manifest.json",json.dumps(meta,indent=2,ensure_ascii=False))
    with TemporaryDirectory()as temp,zipfile.ZipFile(part)as z:
        assert z.testzip()is None
        assert len(z.namelist())==len(paths)+1
        for k,d in meta['sha256'].items():
            assert sha256(z.read(k)).hexdigest()==d
            if k.startswith('ledgers/'):z.extract(k,temp)
        f=Path(temp)/"ledgers"
        for name,size in [("aligned",29),("adaptive",4),("staggered",8)]+([("relative",6)] if include_relative else [])+([("confirmation",4)] if include_entry else [])+([("disparity",3)] if include_gap else [])+([("participation",4)] if include_part else []):
            state=verify(f/name)
            assert len(state['rows'])==size and state['through']>=stop
            if name in ("confirmation","disparity","participation"):
                proof=read(f/name/"trial.json")
                script="participant" if name=="participation" else name
                assert proof["script"]==meta["sha256"]["research/transactions/live_"+script+".py"]
                for t in range(proof["start"],min(state["through"]+1,proof["end"]),3600):
                    a=f/name/"events"/str(t)/"decision.json"
                    stamp=read(f/name/"locks"/(str(t)+".json"))
                    assert stamp["decision"]==sha256(a.read_bytes()).hexdigest()
                    assert read(a)["issued_ms"]<=stamp["snapshot_ms"]<1000*t
                    if name in ("disparity","participation"):
                        for selected in read(a)["targets"].values():
                            records="participant-inputs" if name=="participation" else "observations"
                            prefix="research/transactions/"+records+"/"+str(selected["observed"])+"/"
                            receipt=json.loads(z.read(prefix+"receipt.json"))
                            issued=json.loads(z.read(prefix+"issued.json"))
                            assert selected["source"]==receipt["sha256"]==meta["sha256"][prefix+"issued.json"]
                            assert receipt["received"]<selected["observed"]*1000
                            for file,sha in issued["sha256"].items():
                                assert sha==meta["sha256"][prefix+file]
        for row in rows+(active if active is not rows else [])+(extra or last)+all_accounts:
            start=timestamp(row[3])
            count=int(row[5])
            ledger=recompute(f/roles[row[0]],row[2])
            assert not ledger["invalid"] and ledger["valid"]+2*len(ledger["combined"])==ledger["completed"]
            i=(start-timestamp(ledger["first"]))//3600
            assert i>=0
            pnl=ledger["hourly_net"][i:i+count]
            total,rate,dd=totals(ledger["hourly_net"],ledger["combined"],i,count,ledger["capital"])
            assert len(pnl)==count and abs(float(row[7])-total)<1e-6 and abs(float(row[6])-rate)<1e-6
            assert abs(float(row[8])-dd)<.00011
    part.replace(output)
    print("verified",len(paths),meta["hours"],len(active),output.stat().st_size,sha256(output.read_bytes()).hexdigest())
if __name__=="__main__":assemble(sys.argv[1],sys.argv[2])
