(() => {
  "use strict";
  const date = t => time(t + 8 * 3600).slice(5, 16);
  const day = t => time(t + 8 * 3600).slice(0, 10);
  const number = (n,p=3) => n == null ? "—" : value(Math.abs(n)<.5*10**-p?0:n,p);
  const pct = (n,p=1) => n == null ? "—" : number(n*100,p)+"%";
  const display = (name, pairs) => {
    el(name).replaceChildren();
    for (const [caption, term] of pairs) {
      const span=document.createElement("span"), v=document.createElement("strong");
      v.textContent=term;
      span.append(caption+" ",v);
      el(name).append(span);
    }
  };
  let data, selected, rowsByKey, issuing=0, reading=false;
  const url = name=>"/api/research/"+encodeURIComponent(name)+"?identity="+data.identity;
  const fill = (name,options,wanted) => {
    const box=el(name);
    box.replaceChildren(...options.map(([key,label])=>new Option(label,key)));
    if(options.some(([v])=>v===wanted))box.value=wanted;
  };
  const clear = name=>{el(name).replaceChildren();return el(name);};
  const addStatus = text=>{el("reviewWarning").textContent=text;};
  function jump(){
    if(!data)return;
    const id=location.hash.slice(1);
    if(!["losses","regimes","decisions"].includes(id))return;
    el(id).open=true;
    el(id).scrollIntoView({block:"start"});
  }
  function downloads(){
    const files={"losses.csv":"亏损区间","intervals.csv":"全部区间","contracts.csv":"逐合约损益",
      "regime-outcomes.csv":"方向核对","paired.csv":"策略迭代对照","decisions.csv":"经验卡","edits.csv":"经验修订",
      "arrival.csv":"成交时点","time-shifts.csv":"延迟对照","marginal.csv":"减仓边际成交价"};
    const area=clear("lossFiles");
    for(const [file,label]of Object.entries(files)){
      const a=document.createElement("a");
      a.href=url(file);
      a.download=file;
      a.textContent=label+" CSV";
      area.append(a);
    }
    el("gradeExport").href=url("scores.csv");
    el("effectFiles").href=url("attribution.csv");
    el("effectCoins").href=url("contract-diff.csv");
    el("adviceExport").href=url("prospective.csv");
    el("pilotExport").href=url("hourly.csv");
    el("versionExport").href=url("legacy-method.csv");
    el("carryExport").href=url("results.csv");
    el("periodExport").href=url("periods.csv");
    el("changeExport").href=url("changes.csv");
  }
  function evaluation(){
    const trial=data.conditional,group=data.advice,scope=el("adviceScope").value;
    const region=clear("adviceRows"),start=group.history.at(-1);
    el("adviceStatus").textContent=group.hours+" 个时点 · "+group.samples+" 份计划 · "+group.changed+" 次调整建议";
    const banner=scope==="first"?group.changed_initial:scope==="extended"?group.changed_full:group.changed_restored;
    el("splitOutcomes").textContent=banner.split?"其中 "+banner.split+" 个判断可以拆分。相对原策略，先暂缓调仓平均贡献 "+
        number(banner.pause,4)+" USDT/小时，在此基础上继续减仓贡献 "+number(banner.cut,4)+
        " USDT/小时。总增量与额外减仓的影响方向相反的有 "+banner.conflicts+" 个。":"等待同一时段内有可比持仓和盘口的样本。";
    display("adviceHeadline",[["调整建议可核对",banner.samples+" / "+group.changed],
        ["平均增量",banner.samples?number(banner.average,4)+" USDT/小时":"等待结果"],
        ["整点前留存至",start?date(start.start)+" 北京时间":"—"]]);
    for(const obs of group.history.slice().reverse()){
      const r=region.insertRow(),result=obs[scope];
      const names=Object.keys(obs.targets).map(x=>x.replace(/USDT$/,"")).join("、");
      for(const item of [date(obs.start),obs.applications,obs.changed,result.samples,names||"—"])addCell(r,item);
      for(const amount of [result.base,result.rate,result.average,result.pause,result.cut])addNumber(r,amount??null);
      addCell(r,result.split?result.conflicts+" / "+result.split:"—");
      addCell(r,result.samples?[result.up,result.flat,result.down].join(" / "):"等待核对");
      addCell(r,obs.references);
    }
    display("pairedTitle",[["hour-v7 对照",date(trial.start)+" 至 "+date(trial.stop)],
      ["临时交易触发时段",trial.triggers.length],["仅主策略相对原版",number(trial.edge)+" USDT"]]);
    const body=clear("pairedPolicies");
    for(const arm of trial.arms){
      const r=body.insertRow();
      addCell(r,arm.label);addCell(r,trial.hours);addNumber(r,arm.net);addNumber(r,arm.rate);
      addCell(r,arm.orders);addCell(r,number(arm.fee));
    }
    const state=trial.complete?"已结算":"正在观察";
    el("pairedContext").textContent=state+"。两组使用相同初始持仓、资金费和成交盘口。"+
      (trial.triggers.length?"只改变剧烈波动时的临时交易规则。":"尚未触发临时交易，两组沿用相同动作。");
    const hold=data.retention;
    display("carryHeading",[["跨小时连续减仓",date(hold.start)+" 至 "+date(hold.finish)],
      ["可核对账户",hold.eligible+" / "+hold.plans],["每小时平均差额",hold.advantage==null?"等待结果":number(hold.advantage,4)+" USDT"]]);
    const ledger=clear("carryResults");
    for(const result of hold.results){
      const item=rowsByKey.get(result.uid),row=ledger.insertRow();
      addCell(row,item.cohort+" · "+item.label);
      addCell(row,result.hours);
      for(const x of [result.control,result.alternate,result.edge])addNumber(row,result.hours?x:null);
      for(const x of [result.completed,result.stable,result.limited,result.status])addCell(row,x);
    }
  }
  function experience(stamp){
    const card=selected.cards.find(v=>v.meta.decision_time===stamp);
    const target=clear("cardText"),actions=clear("traderActions");
    if(!card)return;
    const meta=card.meta,decision=card.decision,cf=card.counterfactual;
    display("traderHeading",[["经验卡",meta.source],["情景",card.category],["首选",decision.action],
      ["版本",meta.version],["已参考",decision.references.length+" 个案例"]]);
    function note(title,content){
      if(!content)return;
      const p=document.createElement("p"),titleText=document.createElement("strong"),body=document.createElement("span");
      titleText.textContent=title;body.textContent=content;
      p.append(titleText,body);target.append(p);
    }
    note("决策依据",card.reason);
    note("反向风险",card.objection);
    note("复核条件",card.invalidate);
    note("经验影响",decision.revision);
    note("后续结果",card.after);
    const depth=selected.liquidity[card.card_id];
    if(depth){
      for(const leg of depth.coins){
        note(leg.name.replace(/USDT$/,"")+" 减仓","减少 "+number(leg.reduction,5)+" 枚，期末最优价可承接 "+
          number(leg.capacity,5)+" 枚。提前平仓有效价 "+number(leg.earlier,8)+"，期末对应数量的边际有效价 "+
          number(leg.later,8)+"。相对持有至期末，净贡献 "+number(leg.increment,4)+" USDT。");
      }
      note("分项核对","暂缓原调仓 "+number(depth.keep,4)+"，减仓执行时点 "+number(depth.timing,4)+
        "，价差、滑点及费用 "+number(depth.execution,4)+" USDT。");
    }
    note("当前判断",card.status+"。"+card.lesson);
    if(card.versions.length>1)note("修订记录",card.versions.map(x=>date(x.at/1000)+" "+x.reason+"（"+x.status+"）").join(" → "));
    const code=decision.challenger;
    const list=Object.keys(cf.options);
    if(!list.includes(code))list.push(code);
    for (const key of list){
      const row=actions.insertRow(),initial=cf.options[key],long=cf.six_hours?.[key],after=cf.return_after_one[key];
      addCell(row,data.experience.actions[key]+(key===code?" · 检验":""));
      for(const n of [initial?.net,initial?.delta,long?.net,after?.net,after?.delta])addNumber(row,n??null);
      addCell(row,number(after?.restored?.fees));
      addCell(row,number(after?.drawdown));
    }
    const first=meta.issued_ms?date(meta.issued_ms/1000)+" 已记录判断。":"历史重演按当时信息重建判断。";
    el("traderPolicy").textContent=first+"首段取实际结算区间。持续调整按固定数量持有，恢复实验在一小时后依据可用资金、成交量和盘口重新下单，后续沿用原规则。恢复净收益和最大回撤额均按六小时的整点估值计算。缺少足够行情或未到期的结果显示为 —。";
  }
  function periods(){
    if(!selected)return;
    const record=selected.account;
    const contract=record.summary;
    const at=Number(el("lossPeriod").value);
    const detail=record.rows.find(r=>r.start===at);
    clear("partHead");clear("partBody");clear("lossExplanation");clear("diagnosticTiming");
    display("lossHeadline",[["已结算",contract.hours+" 小时"],["亏损区间",contract.losses+" / "+contract.intervals],
      ["累计",number(contract.net)+" USDT"],["每小时",number(contract.rate)],["成本改变盈亏符号",contract.cost_flips+" 次"]]);
    if(!detail){el("lossExplanation").textContent="等待首个完整结算区间。";return;}
    const header=el("partHead").insertRow(),row=el("partBody").insertRow();
    function column(label,n){
      const head=document.createElement("th");
      head.textContent=label;header.append(head);
      addNumber(row,n);
    }
    column("区间净收益", detail.net);
    for(const [k,label] of Object.entries(data.terms)){
      if(detail.parts[k]!=null)column(label,detail.parts[k]);
    }
    const explanation=[detail.evidence,detail.scene,detail.action];
    if(detail.worst)explanation.push("损失最大的合约 "+detail.worst+" "+number(detail.worst_net)+" USDT");
    if(detail.hold_net!=null&&detail.trades>0)explanation.push("维持期初持仓 "+number(detail.hold_net)+" USDT，实际调仓相对增量 "+number(detail.rebalance_edge)+" USDT");
    if(detail.direction_grade)explanation.push("方向核对 "+detail.direction_grade);
    if(detail.revision>1){
      const log=selected.changes.find(x=>x.start===at);
      if(log)explanation.push("历史判断 "+log.events.map(e=>date(e.through)+" "+e.evidence).join(" → "));
    }
    el("lossExplanation").textContent=explanation.join("。")+"。";
    const moments=["模拟成交 "+detail.trades+" 笔","调仓决策时点 "+date(detail.signal_at),"输入截止 "+date(detail.cutoff),
      "预设等待 "+detail.configured_delay+" 秒"];
    if(detail.fill_offset!=null)moments.push("超出预设等待的最长时间 "+number(detail.fill_offset)+" 秒");
    if(detail.book_age!=null)moments.push("最长盘口年龄 "+number(detail.book_age)+" 秒");
    if(detail.unmatched)moments.push("缺少独立回执 "+detail.unmatched+" 笔");
    el("diagnosticTiming").textContent=moments.join(" · ")+"。等待之外的时间包含程序处理和行情传输。";
    const delay=selected.lag.find(v=>v.start===at);
    const stats=data.timing;
    const evaluation=clear("executionLag");
    evaluation.hidden=!delay.trades;
    if(delay.trades){
      display("executionLag",[["四档可比",delay.matched+" / "+delay.trades+" 笔"]]);
      if(delay.matched){
        for(const [time,amount] of Object.entries(delay.estimated))metric("executionLag",time+" 秒",amount);
      }
    }
    const delaySummary="全部账户共 "+stats.trades+" 笔主动成交，额外时间中位数 "+number(stats.delay[0])+" 秒。";
    el("quoteSupport").textContent=!delay.trades?"本区间没有主动成交。"+delaySummary:
      "各档表示固定数量下，相对实际成交的收益差额。取预设时点后 "+stats.window+" 秒内首次收到的报价，要求行情时间已达该时点、盘口年龄不超过 "+stats.age+" 秒且一档数量足够。仅统计四档均可比的成交。"+delaySummary;
    experience(at);
  }
  function assumptions(){
    if(!selected)return;
    const body=clear("assumptionRows");
    const rule=el("assumption").value;
    const history=selected.research.history.filter(v=>!rule||v.rule===rule).reverse();
    for(const item of history){
      const tr=body.insertRow();
      for(const v of [day(item.at),day(item.through),item.intervention,item.status,item.active])addCell(tr,v);
      for(const n of [item.delta,item.cost,item.later])addNumber(tr,n);
    }
    el("revisionCount").textContent=history.length+" 条记录，包含初始判断";
  }
  function chronology(){
    const revised=selected?.research.correction;
    el("rollingPortfolio").hidden=!revised;
    if(!revised)return;
    const box=clear("continuousRows");
    display("priorAdjustments",[["每月重置时的原记录",number(revised.initial,4)],
      ["修正同方向调仓",number(revised.execution,4)],
      [revised.fits?"月初用历史重训":"固定趋势规则",number(revised.retrained,4)]]);
    const operating=el("continuedCosts").value;
    for(const op of revised[el("continuousBasis").value].filter(r=>r.test===operating)){
      const r=box.insertRow();
      addCell(r,op.version);addCell(r,number(op.opening,2));addNumber(r,op.net);addNumber(r,op.difference);
      addCell(r,number(op.drawdown,2)+"%");addCell(r,op.version==="对照"?"—":op.improved+" / 8");
      addNumber(r,op.saved);
      addCell(r,op.failed?op.failed.slice(0,16).replace("T"," ")+" UTC":"—");
    }
  }
  function iteration(){
    const body=clear("versionRows"),s=selected.research.summary;
    const n=s.comparisons[0];
    display("updateSummary",[["滚动验证",day(s.first)+" 至 "+day(s.end)+" 之前"],["月度窗口",n.months],
      ["判断修订",s.revisions+" 次"],["支持与反对发生转换",s.reversals+" 次"]]);
    for(const q of s.comparisons){
      const tr=body.insertRow();
      addCell(tr,q.name);
      for(const v of [q.base,q.result,q.increment])addNumber(tr,v);
      addCell(tr,"["+number(q.lower)+", "+number(q.upper)+"]");
      addNumber(tr,q.stress);addNumber(tr,q.later);
      addCell(tr,q.win_months+" / "+q.months);
      addCell(tr,pct(q.base_mdd)+" → "+pct(q.mdd));
      addCell(tr,q.qualified?"待并行模拟":"保留原版");
    }
    const last=s.comparisons.at(-1);
    let note="按市场和持仓特征调整后，原亏损时段贡献 "+number(last.loss_reduction)+"，原盈利时段贡献 "+number(-last.forgone)+"，其余时段贡献 "+number(last.idle_contribution)+" USDT/小时。";
    if(!last.qualified)note+="未通过项包括"+last.failed.join("、")+"。";
    note+="每月独立以 10,000 USDT 启动，训练截止至少早 24 小时。区间按相邻两月为一组进行配对重抽样。";
    if(rowsByKey.get(s.uid).group==="price")note+="币价组的合约名单事先固定，表中按月重置，连续持仓结果另列。";
    el("updateNotes").textContent=note;
    chronology();
    fill("assumption",[["","全部改动"],...Object.entries(data.actions).filter(([k])=>k!=="original")],el("assumption").value);
    assumptions();
  }
  async function inspect(){
    const uid=el("lossAccount").value;
    if(!uid||!data)return;
    const request=++issuing;
    const old=selected?.account.summary.key===uid?el("lossPeriod").value:null;
    selected=null;
    el("lossDetail").hidden=true;
    clear("lossPeriod");
    el("lossHeadline").textContent="正在读取结算记录";
    try{
      const response=await fetch(url(uid+".json"),{cache:"no-store"});
      if(!response.ok)throw new Error();
      const next=await response.json();
      if(request!==issuing)return;
      if(next.account.through!==data.through||next.account.summary.key!==uid)throw new Error();
      selected=next;
      const list=next.account.rows.slice().reverse();
      const defaultRow=list.find(v=>v.net<-1e-9)||list[0];
      fill("lossPeriod",list.map(v=>[String(v.start),date(v.start)+" – "+date(v.end)+"  ·  "+number(v.net,2)]),
           old||String(defaultRow?.start));
      periods();iteration();
      el("lossDetail").hidden=false;
      addStatus(Date.now()-data.through*1000>4800000?"本页显示上次完成复核的记录。":"");
    }catch{
      if(request!==issuing)return;
      el("lossHeadline").textContent="当前记录不可用";
      addStatus("读取未完成，稍后重新载入。");
    }
  }
  function cohort(wanted){
    const chosen=el("lossCohort").value;
    const group=data.accounts.filter(v=>v.cohort===chosen);
    fill("lossAccount",group.map(v=>[v.key,v.label]),wanted||group[0]?.key);
    return inspect();
  }
  function openItem(item){
    el("lossCohort").value=item.cohort;
    cohort(item.key);
    if(location.hash==="#losses")jump();else location.hash="losses";
  }
  function selectionEffect(){
    const pool=el("marketPool").value;
    const period=el("effectDate").value;
    const phase=data.market.observations.find(r=>r.group===pool&&String(r.boundary)+"/"+r.horizon===period);
    const cluster=phase?.[el("effectSize").value+"_driver"];
    const area=clear("effectSummary");
    clear("assetTerms");
    if(!cluster){area.textContent="等待完整区间结算。";return;}
    display("effectSummary",[["未成交账户",cluster.unchanged+" / "+cluster.size]]);
    metric("effectSummary","相对全组",cluster.delta);
    for(const key of ["direction","selection","size"])metric("effectSummary",data.terms[key],cluster.parts[key]);
    const base=cluster.parts.direction+cluster.parts.selection+cluster.parts.size;
    metric("effectSummary","执行与费用",cluster.delta-base);
    const desc=Object.entries(cluster.assets).sort((a,b)=>a[1]-b[1]);
    const impact=rows=>rows.map(([symbol,x])=>symbol+" "+(x>0?"+":"")+number(x)).join("，")||"无";
    el("assetTerms").textContent="各合约相对全组的每小时净贡献，负贡献较大的有 "+impact(desc.filter(v=>v[1]<-1e-8).slice(0,3))+"。正贡献较大的有 "+impact(desc.filter(v=>v[1]>1e-8).reverse().slice(0,3))+"。合约差额和上方分项分别解释同一笔差额。";
  }
  function renderRanks(){
    const pool=el("marketPool").value;
    const scores=data.market;
    const view=scores.latest.notice.universes[pool];
    const rows=scores.latest.ticket.ranking[pool].map(uid=>rowsByKey.get(uid));
    el("marketAsOf").textContent="行情截止 "+date(view.asof)+" · 北京时间";
    display("marketStats",[["市场状态",view.regime],["24 小时上涨",Math.round(view.breadth*20)+" / 20"],
      ["趋势强度",number(view.trend,2)],["波动率比值",number(view.volatility_ratio,2)],
      ["6 小时主动买卖量差",pct(view.flow)],["外部指标覆盖",view.external+" / 4"]]);
    const leaders=clear("marketLeaders");
    for(const r of rows){
      const tr=leaders.insertRow(),button=document.createElement("button");
      button.type="button";button.textContent=r.label;button.onclick=()=>openItem(r);
      tr.insertCell().append(button);
      addCell(tr,r.cohort);addCell(tr,r.rank);addCell(tr,r.fit.hours);
      for(const v of [r.fit.raw,r.fit.stress,r.fit.later,r.fit.score])addNumber(tr,v);
    }
    const content="按过去 24 小时相对趋势、上涨比例和近 12 小时相对一周的波动率划分六种状态。相似时段来自 "+day(scores.first)+" 至 "+day(scores.end)+" 之前。评分将相似状态下的每小时净收益向总体均值收缩，考虑成本、信号延迟及按周估计的误差。点击策略名称查看复盘。";
    el("marketTerms").textContent=content+(pool==="price"?"币价组固定合约池，历史结果用于研究。":"");
    const body=clear("rankEvidence");
    for(const o of scores.observations.filter(v=>v.group===pool).reverse()){
      const row=body.insertRow(),first=rowsByKey.get(o.first);
      for(const text of [date(o.boundary),o.horizon+" 小时",first.cohort+" · "+first.label,o.market,o.actual?.label||"—"])addCell(row,text);
      for(const n of [o.top,o.five,o.mean,o.five_minus_group])addNumber(row,n??null);
      addCell(row,o.status);
    }
    const complete=scores.observations.filter(r=>r.group===pool&&r.five_driver).reverse();
    const choices=complete.map(r=>[String(r.boundary)+"/"+r.horizon,date(r.boundary)+" · "+r.horizon+" 小时"]);
    fill("effectDate",choices,el("effectDate").value);
    el("effectDate").disabled=el("effectSize").disabled=!choices.length;
    selectionEffect();
  }
  async function refresh(){
    if(reading)return;
    reading=true;
    try{
      const response=await fetch("/api/research",{cache:"no-store"});
      if(response.status===204)return;
      if(!response.ok)throw new Error();
      const next=await response.json();
      if(next.identity===data?.identity){
        if(!selected)await inspect();
        return;
      }
      const first=!data;
      data=next;
      rowsByKey=new Map(data.accounts.map(v=>[v.key,v]));
      el("losses").hidden=el("regimes").hidden=el("decisions").hidden=false;
      el("lossStatus").textContent=data.accounts.length+" 个账户 · "+data.losses+" 个亏损区间 · 截至 "+date(data.through);
      el("regimeStatus").textContent=date(data.market.latest.ticket.boundary)+" 生效 · 北京时间";
      const names=[...new Set(data.accounts.map(v=>v.cohort))];
      fill("lossCohort",names.map(t=>[t,t]),el("lossCohort").value||"同步模拟");
      downloads();renderRanks();evaluation();
      await cohort(el("lossAccount").value||"aligned.ridge-short");
      if(first)jump();
    }catch{
      addStatus("研究记录更新失败，保留上次完成复核的结果。");
    }finally{reading=false;}
  }
  window.addEventListener("hashchange",jump);
  el("lossCohort").onchange=()=>cohort(null);
  el("lossAccount").onchange=inspect;
  el("lossPeriod").onchange=periods;
  el("assumption").onchange=assumptions;
  el("marketPool").onchange=renderRanks;
  el("effectDate").onchange=el("effectSize").onchange=selectionEffect;
  el("adviceScope").onchange=evaluation;
  el("continuousBasis").onchange=el("continuedCosts").onchange=chronology;
  refresh();
  setInterval(refresh,60000);
})();
