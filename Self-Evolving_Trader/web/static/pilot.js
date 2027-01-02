(() => {
  "use strict";
  const el=id=>document.getElementById(id);
  const put=(id,txt)=>{el(id).textContent=txt;};
  const show=(id,enabled)=>{el(id).hidden=!enabled;};
  const num=(n,d=2)=>Number(n).toLocaleString("zh-CN",{minimumFractionDigits:d,maximumFractionDigits:d});
  const gain=(n,d=4)=>(n>1e-9?"+":"")+num(Math.abs(n)<1e-9?0:n,d);
  const percent=n=>num(n)+"%";
  const px=n=>Number(n).toLocaleString("zh-CN",{maximumFractionDigits:10,useGrouping:false});
  const tone=n=>n>1e-9?"positive":n< -1e-9?"negative":"";
  const clock=t=>new Date((t+28800)*1000).toISOString().replace("T"," ").slice(0,19);
  const side=q=>Number(q)>0?"多头":"空头";
  const query=new URLSearchParams(location.search);
  const reviewViews=["feedback","target","entries","depth","capital","catalog"];
  const startTab=reviewViews.includes(query.get("section"))?query.get("section"):"feedback";
  let view=query.get("review")==="1"?startTab:"now",state=null,sequence=0,orders=[],fetched=0;
  const inReview=()=>reviewViews.includes(view);
  function make(parent,tag,text,cls){
    const item=document.createElement(tag);
    if(text!==undefined)item.textContent=text;
    if(cls)item.className=cls;
    parent.appendChild(item);
    return item;
  }
  function choice(id,rows,preferred){
    const box=el(id);
    const current=box.value;
    box.replaceChildren(...rows.map(([v,label])=>new Option(label,v)));
    box.value=rows.some(([v])=>String(v)===current)?current:String(preferred);
  }
  function fact(key,value,detail,cls){
    const box=make(el("figures"),"div");
    make(box,"span",key,"note");make(box,"strong",value,cls);make(box,"small",detail);
  }
  function table(id,header,rows){
    const root=el(id),top=root.tHead,body=root.tBodies[0];
    top.replaceChildren();body.replaceChildren();
    const tr=make(top,"tr");
    for(const h of header)make(tr,"th",h).scope="col";
    for(const rec of rows){
      const line=make(body,"tr");
      if(rec.selected)line.className="selected";
      for(const v of rec.values){
        if(Array.isArray(v))make(line,"td",v[0],tone(v[1]));
        else make(line,"td",v);
      }
    }
    if(!rows.length)make(make(body,"tr"),"td","暂无记录","empty").colSpan=header.length;
  }
  function heading(title,caption,subheading,extra){
    el("second").querySelectorAll("[data-case-detail]").forEach(e=>e.remove());
    put("name",title);put("subtitle",caption);put("subheading",subheading);put("extra",extra);
    el("figures").replaceChildren();el("orders").replaceChildren();
    show("controls",view==="sizes");show("manual",view==="ticket"&&orders.length>0);
  }
  function balances(){
    const book=state.profiles[0];
    const actual=state.live;
    const gainNow=actual&&actual.usable?actual.nav-80:null;
    heading("模拟账户 · 1 倍逐仓","起始资金 80 USDT","按时间核对成交","金额已扣除模拟手续费。退出费用按当前可见报价另计。");
    fact("账本可平仓净值",num(book.nav,4),clock(state.through).slice(5)+" 北京时间");
    fact("累计净收益",gain(book.net),"含退出准备 "+num(book.reserve,4),tone(book.net));
    fact("当前一档报价估算",gainNow==null?"暂不可估":gain(gainNow),
      gainNow==null?"存档、报价过期或数量不足":"含费用，独立于整点账本",gainNow==null?"":tone(gainNow));
    const note=book.issues.length?"存在未完成估值，暂停新增仓位。":book.frozen?"已触发当日暂停。":"仅为公开盘口模拟，实际交易须在交易端核对。";
    put("notice",note+" 本轮从 "+clock(state.start).slice(5,16)+" 到 "+clock(state.end).slice(5,16)+"。");
    table("primary",["合约","方向","持仓数量","模拟均价","当前买一 / 卖一","止损触发价","名义金额","未扣费浮动"],
      book.positions.map(p=>{
        const q=actual?.items.find(v=>v.name===p.name);
        const pnl=q?p.qty*(q.mark-p.entry):null;
        return {values:[p.name,side(p.qty),px(Math.abs(p.qty)),px(p.entry),q?px(q.bid)+" / "+px(q.ask):"—",px(p.stop),num(Math.abs(p.qty*p.entry),4),q?[gain(pnl),pnl]:"—"]};
      }));
    put("mainFoot","开仓名义金额按成交价计算。已实现毛收益 "+gain(book.realized)+"，手续费 "+num(book.commission,4)+"，资金费影响 "+gain(book.funding)+" USDT。");
    table("more",["时间","合约","操作","方向","数量","均价","手续费","已实现毛收益"],
      book.orders.slice().reverse().map(r=>({values:[clock(r.at).slice(5),r.symbol,r.action,r.qty>0?"买入":"卖出",px(Math.abs(r.qty)),px(r.price),num(r.fee,5),[gain(r.realized),r.realized]]})));
  }
  function afterTime(){
    if(!state||view!=="ticket")return;
    const at=state.plans.at(-1).at;
    const now=state.asof+Math.max(0,Date.now()-fetched);
    const elapsed=now/1000-at;
    let status=elapsed>60?"这次入场时点已过，不追单。":"这是已记录的模拟意向，成交前核对实时行情。";
    if(state.through>=state.end)status="本轮核验已结束。以下为历史模拟意向。";
    put("notice",status+" 任何未核对回执的订单都先查单，暂停重复提交。");
  }

  function ticket(){
    const latest=state.plans.at(-1);
    const records=latest.orders;
    heading("执行条件与委托意向","决策使用的行情截至 "+clock(latest.until).slice(5,16),"跳过的合约","最低下单额与数量步长按该时点公开交易规则核对。");
    const gross=records.reduce((v,r)=>v+Number(r.notional),0);
    const risk=records.reduce((v,r)=>v+Number(r.loss_at_stop),0);
    fact("意向总额",num(gross,4),"上限 12 USDT · 每笔不超过 6");
    fact("按保护价估算损失",num(risk,4),"含估计手续费，跳空可能增加损失");
    fact("日内停机触发","0.80 USDT","按北京时间自然日核对");
    afterTime();
    for(const r of records){
      const area=make(el("orders"),"section");
      make(area,"h3",r.symbol+" · "+side(r.side));
      const dl=make(area,"dl");
      for(const [label,value]of [
        ["订单方向",r.side>0?"限价买入 · IOC":"限价卖出 · IOC"],["数量",px(r.qty)],["委托限价",px(r.limit)],
        ["已结束分钟收盘价",px(r.reference)],["模拟成交价",px(r.entry)],["模拟保护触发价",px(r.stop)],["价格步长 / 数量步长",px(r.tick)+" / "+px(r.step)],["名义金额",num(r.notional,5)+" USDT"]]){
        make(dl,"dt",label);make(dl,"dd",value);
      }
    }
    table("primary",["模拟时刻","可用意向","方向及数量","事前确认提前量"],state.plans.slice().reverse().map(r=>({values:[clock(r.at).slice(5),r.orders.length,r.orders.map(v=>v.symbol+" "+(v.side>0?"买":"卖")+px(v.qty)).join(" · ")||"保持现金",num(r.at-r.received/1000,1)+" 秒"]})));
    put("mainFoot","每期先核对原有持仓。与上次同向的意向用于维持原仓，禁止重复加仓。实际数量和触发价须按交易所成交回报复核。");
    table("more",["合约","未通过的条件"],latest.excluded.map(r=>({values:r})));
    if(orders.length)choice("contract",orders.map(r=>[r.symbol,r.symbol+" · "+side(r.side)]),orders[0].symbol);
  }

  function historical(){
    const h=state.history,yr=h.years.filter(o=>o.year>2022);
    const cash=yr.reduce((n,row)=>n+row.gain,0);
    const primary=h.sizes.find(row=>row.leverage===1&&row.size===1);
    heading("四年历史回放","2023 年 1 月至 2026 年 12 月 24 日","每月净收益","2026 年 12 月只统计至 24 日。单位 USDT。");
    fact("四年净收益",gain(cash,2),"以 80 USDT 开始，固定目标金额",tone(cash));
    fact("每小时净收益",gain(cash/34896,6),"包括空仓与等待的 34,896 小时");
    fact("最大回撤",percent(primary.draw),"分钟标记价格 · "+yr.reduce((v,q)=>v+q.missing,0)+" 个缺价分钟");
    put("notice","反复选参会高估历史表现。多个方案共同校正后，这个版本的收益下限仍包含亏损。2022 年为单独的压力测试。");
    table("primary",["年份","期初","期末","净收益","开仓数","手续费","资金费影响","缺价分钟"],
      h.years.map(y=>({values:[String(y.year)+(y.year===2022?" 压力":""),num(y.start),num(y.end),[gain(y.gain),y.gain],num(y.trades,0),num(y.fee,3),[gain(y.carry),y.carry],y.missing]})));
    put("mainFoot","最近的不同长度历史复算（起点相同） · "+h.recent.map(r=>r.hours+" 小时 "+gain(r.net)+" USDT，开仓 "+r.entered+" 次").join(" · "));
    table("more",["年度",...Array.from({length:12},(_,i)=>String(i+1)+" 月")],yr.map(y=>({values:[String(y.year),...h.months.filter(v=>v.year===y.year).sort((a,b)=>a.month-b.month).map(m=>[gain(m.net,2),m.net])]})));
  }
  function leverage(){
    const a=state.history.sizes;
    const size=+el("size").value,margin=+el("margin").value;
    const chosen=a.find(q=>q.size===size&&q.leverage===margin);
    heading("名义仓位与逐仓保证金","这是压力回放，不修改账户","同一数量目标下调整保证金","资金占用按标记名义金额除以所选倍数估算。真实强平线需按账户保证金、分档和标记价格核实。");
    fact("名义开仓上限",num(chosen.nominal)+" USDT","相对基础版 "+size+" 倍");
    fact("四年净收益",chosen.buffer<=.05?"触发压力线":gain(chosen.net,2),chosen.buffer<=.05?"不采用后续收益":"每小时 "+gain(chosen.rate,6),chosen.buffer<=.05?"negative":tone(chosen.net));
    fact("最大回撤",percent(chosen.draw),"最高持仓市值 "+num(chosen.maxExposure));
    put("notice","维持保证金与费用缓冲合计按 5% 假设。所选条件中有 "+chosen.unsafe+" / "+chosen.tests+" 个压力版本触及风险线。日内 0.80 USDT 为触发值，该档历史最大日损为 "+num(chosen.maxLoss)+" USDT。");
    const fields=["名义倍数","开仓上限","四年净额","每小时","最大回撤","最大日损","压力命中","最差版本净额"];
    const bySize=a.filter(r=>r.leverage===margin);
    table("primary",fields,bySize.map(r=>({selected:r.size===size,values:[r.size+" ×",num(r.nominal),r.buffer<=.05?"不采用":[gain(r.net,2),r.net],r.buffer<=.05?"—":gain(r.rate,6),percent(r.draw),num(r.maxLoss),r.unsafe+" / "+r.tests,r.unsafe?"含触发案例":[gain(r.minNet,2),r.minNet]]})));
    put("mainFoot","上表的逐仓倍数为 "+margin+" 倍。其余参数相同、保证金足够时，单独提高逐仓倍数不会改变相同头寸的盈亏。");
    table("more",["逐仓倍数","最高占用","最高持仓市值","最低剩余比例","压力命中","最大回撤"],a.filter(r=>r.size===size).map(r=>({selected:r.leverage===margin,values:[r.leverage+" ×",num(r.maxExposure/r.leverage),num(r.maxExposure,2),percent(100*r.buffer),r.unsafe+" / "+r.tests,percent(r.maxDraw)]})));
  }

  function quickStatus(){
    if(!state||view!=="quick")return;
    const feed=state.prompt;
    const page=feed?.current;
    if(!page){
      put("notice",feed?.error||(feed?"等待下一次现场核验。完整模拟账本按原时间记录。":"历史账本仅展示当期已归档的模拟记录。"));
      return;
    }
    const now=state.asof+Math.max(0,Date.now()-fetched);
    const issues=page.result.current.blocked;
    if(issues.length){put("notice","暂停新增。"+issues.join(" · "));return;}
    if(page.unavailable.length){put("notice","盘口不完整，暂停新增。缺少 "+page.unavailable.join("、"));return;}
    if(now>=feed.validUntil){
      put("notice","本次报价已失效。以下为历史模拟意向，禁止按过期报价追单。");return;
    }
    put("notice","本次模拟核验仍在报价有效期内，剩余 "+num((feed.validUntil-now)/1000,1)+" 秒。实盘交易关闭。");
  }
  function quick(){
    const feed=state.prompt;
    const page=feed?.current;
    heading("执行时点核验","北京时间 · 整点后 15 分钟","各次核验耗时","报价时效为 2.5 秒，意向窗口为 60 秒。仅对下一次可能调仓的合约重新核对盘口。");
    quickStatus();
    const records=feed?.records||[];
    table("more",["时间","生成耗时","缺失盘口","风险状态"],records.slice().reverse().map(r=>({values:[clock(r.at),num(r.lag/1000,3)+" 秒",r.missing,r.blocked||r.missing?"暂停新增":"已核验"]})));
    const columns=["账户条件","数量上限","合约","操作","数量","限价","保护触发价","预计损失"];
    if(!page){
      table("primary",columns,[]);
      put("mainFoot","下次现场核验将单独记录分钟收盘、价格接收和意向生成时间。");
      return;
    }
    const data=page.result;
    const current=data.current;
    fact("模拟时点",clock(page.action).slice(11,19),"按事先记录的策略计算");
    fact("生成耗时",num((page.created-page.action*1000)/1000,3)+" 秒","其中收齐分钟数据 "+num((page.minutes-page.action*1000)/1000,3)+" 秒");
    fact("生成时最旧报价",page.oldest+" 毫秒","已核对 "+Object.keys(page.events).length+" 个盘口");
    fact("已有持仓预计损失",num(current.loss,4),"剩余开仓风险额度 "+num(current.budget,4)+" USDT");
    const rows=current.held.map(p=>({values:["现有仓位","—",p.name,p.status,side(p.qty)+" "+px(Math.abs(Number(p.qty))),"—",px(p.stop),num(p.risk,4)]}));
    for(const [name,profiles] of [["延续模拟账本",data.profiles],["80 USDT 空仓起步",data.fresh]]){
      for(const group of profiles){
        const note=group.scale===1?"原量":"最多 2 倍";
        if(!group.orders.length)rows.push({values:[name,note,"—",group.blocked.length?"暂停新增":"不新增","—","—","—","—"]});
        for(const o of group.orders){
          rows.push({values:[name,note,o.symbol,side(o.side),px(o.qty),px(o.limit),px(o.stop),num(o.loss_at_stop,4)]});
        }
      }
    }
    table("primary",columns,rows);
    const skips=data.fresh[1].skipped.map(([s,v])=>s+" "+v);
    put("mainFoot","每行按对应条件独立核算，已有仓位不叠加。按剩余保护额度向下取整，交易所逐仓倍数仍为 1 倍。空仓起步仅测算一次，未记入模拟账本。"+(skips.length?" 扩大数量时跳过 "+skips.join("、"):""));
  }

  let follow=null,reviewEpoch=0;
  let iterationView="returns";
  let iterationPolicy="monthly";
  function comparisonTable(area,id,headingText){
    const box=make(area,"div",undefined,"table");
    const report=make(box,"table");
    report.id=id;
    report.setAttribute("aria-label",headingText);
    report.createTHead();
    report.createTBody();
  }
  function showHoldingPaths(area,diagnostics){
    if(!diagnostics?.length)return;
    make(area,"h3","原版持仓路径 · 事后估算");
    comparisonTable(area,"holdingPaths","各时点按原保护规则估算的账户净损益");
    const starts=[...new Set(diagnostics.map(row=>row.start))];
    const levels=[15,60,180,360];
    const rows=starts.map(start=>{
      const samples=diagnostics.filter(row=>row.start===start);
      const first=samples.flatMap(row=>row.stops).sort((a,b)=>a.at-b.at)[0];
      const values=levels.map(minutes=>{
        const v=samples.find(s=>s.minutes===minutes);
        return v?[gain(v.net,5),v.net]:"—";
      });
      const event=first?first.symbol+" "+clock(Math.floor(first.at/1000)).slice(11,16):"—";
      return {values:[clock(start).slice(5,16),...values,event]};
    });
    table("holdingPaths",["入场","15 分钟","1 小时","3 小时","6 小时","首次保护退出"],rows);
    make(area,"p","沿用原版模拟入场，按历史最优买卖价和相同止损复算。各列是不同退出时点的估值，不相加，不计入正式结算。");
    for(const item of diagnostics.filter(r=>r.minutes===60&&r.range)){
      const band=item.range.map(v=>gain(v,5)).join(" 至 ");
      make(area,"p",clock(item.start).slice(5,16)+" 入场，满一小时后的 90 秒内有 "+item.samples+" 个可用报价，估值范围 "+band+" USDT。");
    }
  }
  function iteration(area,study){
    if(!study)return;
    if(study.forward.length){
      make(area,"h3","本地定时模拟 · 80 USDT");
      comparisonTable(area,"paperPairs","同一盘口的模拟对照");
      const rows=study.forward.flatMap(s=>s.accounts.map(a=>({
        selected:a.name==="反向与交集",
        values:[clock(s.start).slice(5,16),s.minutes+" 分钟",s.source||"深度盘口",a.name,a.trades,
          a.changed?"有变化":"相同",a.valid?[gain(a.net,5),a.net]:a.issue||"待复核",
          a.increment==null?"—":[gain(a.increment,5),a.increment]]
      })));
      table("paperPairs",["开始时间","时长","行情","规则","开仓数","成交对比","净收益","相对原版"],rows);
      make(area,"p","60 分钟为主要评价时点。报价迟到时保留可核对的净收益，原版缺价时暂不计算增量。相同成交只计一次，15 分钟的估值用于观察。");
      make(area,"p","反向筛选按近六个月的模型结果暂停部分新仓。交集指两处现货市场成交记录均不足。相对偏离比较个币和市场的涨跌，盘初反转还要求前 12 分钟的方向与偏离相反。");
    }
    showHoldingPaths(area,study.diagnostics);
    const top=make(area,"div",undefined,"row");
    make(top,"h3","四年配对回放 · 80 USDT");
    const policy=make(top,"select");
    policy.setAttribute("aria-label","选择研究策略");
    if(study.monthly)policy.append(new Option("按月选择 · 回看 90 天","monthly"));
    policy.append(new Option("固定筛选","fixed"));
    policy.value=study.monthly?iterationPolicy:"fixed";
    policy.hidden=!study.monthly;
    const control=make(top,"select");
    control.setAttribute("aria-label","选择回放指标");
    control.append(new Option("每小时收益","returns"),new Option("风险与稳定性","risk"));
    control.value=iterationView;
    comparisonTable(area,"iterationPairs","同规模原版与候选版对比");
    const detail=make(area,"p");
    const evaluation=make(area,"p");
    function draw(){
      const risk=iterationView==="risk";
      const dynamic=policy.value==="monthly";
      const source=dynamic?study.monthly:study;
      const fields=risk?["数量","原版回撤","候选回撤","日内最大亏损","压力改善","起点改善","最差起点增量"]:
        ["数量","原版每小时","候选每小时","候选累计","累计增量","最差压力增量"];
      const rows=source.portfolio.map(r=>({
        selected:r.size===1,
        values:risk?[r.size+" 倍",percent(r.beforeDraw),percent(r.draw),num(r.day,3),
          r.stressWins+" / 16",r.startWins+" / 36",[gain(r.worstStart,2),r.worstStart]]:
          [r.size+" 倍",gain(r.beforeRate,6),gain(r.rate,6),gain(r.net,2),
           [gain(r.increment,2),r.increment],[gain(r.minimum,2),r.minimum]]
      }));
      table("iterationPairs",fields,rows);
      detail.textContent=risk?
        "按 4 个入场分钟、2 组成本和 2 份名单对比。36 个起点分别重放 12 个月，时间有重叠。日内亏损 0.80 USDT 触发退出，跳价时可能超出。":
        "每组回放 34,896 小时，含空仓等待、手续费、滑点及资金费。增量按相同数量上限配对，最差值取 16 组压力条件。";
      evaluation.textContent=dynamic?
        "每月用此前已结束的 90 天比较四项规则，选用最差执行条件下增量最高的一项。原量常规组有 "+source.portfolio[0].profitable+" 个起点盈利。联合复核 "+num(source.tests,0)+" 组历史对照，"+source.passed+" 组通过多重检验。":
        "固定方案在原版上增加反向筛选和跨市场时段限制。";
    }
    policy.addEventListener("change",()=>{iterationPolicy=policy.value;draw();});
    control.addEventListener("change",()=>{iterationView=control.value;draw();});
    draw();
  }
  const selectedTarget={env:0,mode:3,margin:.05,stop:.06};
  function holdingChoice(area,key,title,options){
    const label=make(area,"label",title);
    const select=make(label,"select");
    select.id="target-"+key;
    options.forEach(([n,value])=>select.append(new Option(value,n)));
    select.value=String(selectedTarget[key]);
    select.addEventListener("change",()=>{
      selectedTarget[key]=Number(select.value);
      target();
      el(select.id).focus({preventScroll:true});
    });
  }
  function blankReport(){
    table("primary",["记录","金额"],[]);
    table("more",["日期","结果"],[]);
    put("mainFoot","");
    put("notice",follow?"本批复盘暂无此项记录。":"正在核对研究数据…");
  }
  const signed=(n,d=2)=>n===null?"—":[gain(n,d),n];
  function target(){
    heading("每日已结算净收益","初始 80 USDT · 每天至少 10 USDT · 连续 30 天 · 无强平","按日查看结算","");
    const data=follow?.iteration?.target;
    if(!data){blankReport();return;}
    const profile=data.profiles.find(p=>Object.entries(selectedTarget).every(([k,v])=>p[k]===v));
    const focus=data.examples.find(e=>e.env===selectedTarget.env);
    fact("达标的 30 天窗口",num(data.passed,0)+" / "+num(data.windows,0),"固定 10.10 退出触发额 · 窗口重叠");
    fact("最长连续达标",data.longest+" 天","10.10 触发额 · 已结清的窗口");
    fact("模拟强平",num(data.liquidations,0)+" 个窗口","10.10 触发额 · 同一行情可能重复",data.liquidations?"negative":"");
    fact("比较起点",num(data.starts,0)+" 个","原始信号 · 主名单 · 逐日启动");
    put("notice","每个起点从 80 USDT 空仓重启。按北京时间结算，含空仓、手续费、资金费和滑点。维持保证金率采用压力假设。");
    const panel=make(el("orders"),"div");
    const choices=make(panel,"div",undefined,"choices");
    holdingChoice(choices,"env","执行条件",[[0,"常规"],[1,"较高成本与延迟"]]);
    holdingChoice(choices,"mode","资金使用",data.rules.map((label,i)=>[i,label]));
    holdingChoice(choices,"margin","维持保证金率",[[.05,"5%"],[.1,"10%"]]);
    holdingChoice(choices,"stop","价格止损",[[.03,"3%"],[.06,"6%"]]);
    make(panel,"p",selectedTarget.mode===0?"名义敞口上限为可用本金的 50%，比较相同仓位下的保证金变化。":"按可用本金的 60% 分配逐仓保证金。杠杆越高，名义敞口上限越高。");
    table("primary",["逐仓","共同起点净额中位数","最多达标","最长连续","最差日","最大回撤","强平","缺价","未平仓","有成交且结清"],profile.rows.map(r=>({
      values:[r.leverage+" 倍",signed(r.median),r.days+" 天",r.longest+" 天",signed(r.worst),r.draw===null?"—":percent(r.draw),r.liquidations,r.missing,r.open,r.active]
    })));
    put("mainFoot","净额中位数对比各倍数都结清的 "+num(profile.rows[0].common,0)+" 个起点，包含零成交。其余收益与回撤统计采用各自结清的窗口。金额单位为 USDT。");
    const start=clock(focus.start).slice(0,10);
    const end=clock(focus.days.at(-1).start).slice(0,10);
    drawCashOut(panel);
    const fixed=make(panel,"details");
    make(fixed,"summary","查看执行假设");
    make(fixed,"p","常规按每小时第 15 分钟入场，单侧手续费 5 个基点，保护延迟 1 分钟。压力情形改为第 18 分钟入场，手续费 7.5 个基点，增加 8 个基点滑点，保护延迟 3 分钟。达到当日退出条件后，按后续可成交价格和数量核算到账金额。");
    put("subheading","历史样例 · "+start+" 至 "+end+" · "+(focus.env?"较高成本与延迟":"常规执行"));
    const second=el("second");
    const desc=make(second,"p","此例固定为 3 倍逐仓、利润一半复投、5% 维持保证金率、6% 价格止损。30 天净收益 "+gain(focus.net,2)+" USDT，达标 "+focus.achieved+" 天，最长连续 "+focus.longest+" 天，最大回撤 "+percent(focus.draw)+"。","notice");
    desc.dataset.caseDetail="1";
    second.querySelector(".table").before(desc);
    const deletion=make(second,"p","剔除 "+focus.excluded+" 后从 80 USDT 重新回放，净收益 "+gain(focus.remaining,2)+" USDT，达标 "+focus.otherDays+" 天，最长连续 "+focus.otherStreak+" 天。","note");
    deletion.dataset.caseDetail="1";
    desc.after(deletion);
    table("more",["日期","到账净额","期末余额","成交毛收益","手续费","资金费用","开仓次数","最大敞口","日内结果"],focus.days.map(d=>({
      selected:d.reached,values:[clock(d.start).slice(5,10),signed(d.net),num(d.balance),gain(d.gross,2),num(d.fee,3),num(d.funding,3),d.entries,num(d.exposure),d.scene]
    })));
    put("extra","标记行达到当日目标。资金费用为负表示收到资金费。样例取自历史筛选，剔除结果仅用于分析来源。");
  }
  function drawCashOut(panel){
    const data=follow.iteration.cashExit?.profiles.find(v=>v.env===selectedTarget.env);
    if(!data)return;
    const summary=make(panel,"details");
    const best=Math.max(...data.rows.map(r=>r.example.streak));
    make(summary,"summary","退出条件和复投对照 · 另一组历史样例最长连续达标 "+best+" 天");
    make(summary,"p","固定 3 倍逐仓、60% 保证金预算、一半利润复投、5% 维持保证金率及 6% 止损。按同一执行环境比较 "+data.days+" 个自然日，每月从 80 USDT 开始。");
    comparisonTable(summary,"cashOutTest","不同退出阈值下的实际到账表现");
    table("cashOutTest",["触发净额","完整月份","净额合计","达标日","触发后不足","最差日","每小时"],data.rows.map(r=>({
      values:[num(r.trigger),r.months,signed(r.net),r.reached,r.missed,signed(r.worst),signed(r.net/(24*data.days),6)]
    })));
    make(summary,"p","触发额由 10.10 调至 10.50 后，当日退出变化贡献 "+gain(data.direct,2)+" USDT，前期结算影响后续仓位贡献 "+gain(data.carried,2)+" USDT。");
    make(summary,"h3","2026 年 3 月 16 日起的 30 天 · 重新分配本金");
    comparisonTable(summary,"cashExclusion","剔除 PIPPIN 的对照结果");
    table("cashExclusion",["触发净额","净收益","达标天数","最长连续","剔除后净额","剔除后达标","剔除后最长"],data.rows.map(r=>({
      values:[num(r.trigger),signed(r.example.net),r.example.count,r.example.streak,signed(r.excluded.net),r.excluded.count,r.excluded.streak]
    })));
    make(summary,"p","剔除 PIPPIN 后从同样的 80 USDT 重新模拟。以上样例比下方逐日账本早一天启动。");
  }
  const depthNames={0:"小额原版",1:"固定目标",2:"深度 25% 分位",3:"深度中位数",6:"单笔上限 12",7:"单笔上限 24"};
  let depthShare=1;
  let depthSample=null;
  function showObservation(panel,item){
    if(!item)return;
    make(panel,"h3","36-52 与 56-52 的事前信号");
    comparisonTable(panel,"family-forecast","同一小时、同一盘口与相同仓位上限");
    const effect=row=>row.changed===null?"—":row.changed?"有变化":"相同";
    table("family-forecast",["入场时间","状态","整点前登记","权重差异 / 小时","本次目标","成交","56-52 净额","36-52 净额","净增量"],item.events.map(r=>({
      selected:r.state==="已登记"||r.state==="观察中",values:[clock(r.start).slice(5,16),r.state,r.known===null?"—":clock(Math.floor(r.known/1000)).slice(11),r.hours===null?"—":r.different+" / "+r.hours,r.shares===null?"—":r.shares?"有变化":"相同",effect(r),signed(r.before,5),signed(r.after,5),signed(r.increment,5)]
    })));
    make(panel,"p","36-52 根据大户方向持续分歧调整目标，56-52 同时考虑增仓。两组按 2 倍逐仓、1.2 倍名义额度和 5% 维持保证金率模拟。相同成交的净增量为零。未登记或缺少报价的时点保留空值。","note");
    const held=item.duration;
    if(!held)return;
    make(panel,"h3",clock(held.start).slice(5,16)+" · 同一笔开仓的不同退出时间");
    comparisonTable(panel,"holding-outcomes","不追加仓位，按同一六小时区间比较");
    table("holding-outcomes",["规则","成交重合","1 小时净额","3 小时净额","6 小时净额","6 小时相对 1 小时","每小时净增量"],held.rows.map(r=>({
      selected:r.name==="原版",values:[r.name,r.repeat?"同"+r.repeat:"独立组合",signed(r.net[0],5),signed(r.net[1],5),signed(r.net[2],5),signed(r.change[2],5),signed(r.complete?r.change[2]/held.hours:null,5)]
    })));
    make(panel,"p","以 1 小时为原定退出时点。延长持仓期间不新增订单，提前退出后剩余时间按空仓计算。各列共用入场，三段收益不相加。","note");
  }
  function depth(){
    heading("公开盘口模拟","独立观察 · 初始 80 USDT · 主评价时点为一小时","历史盘口回放 · 相同起点比较","");
    const data=follow?.iteration?.depth;
    if(!data){blankReport();return;}
    const settled=data.forecast.filter(r=>r.rows.length);
    const history=data.history.find(v=>v.share===depthShare);
    const base=history.rows.find(r=>r.mode===0);
    const test=history.rows.find(r=>r.mode===data.main);
    const available=settled.find(r=>r.start===depthSample)||settled.at(-1);
    fact("已复核观察",settled.length+" / "+data.forecast.length,"分开重启 · 北京时间");
    fact("名义仓位上限","144 USDT","2 倍逐仓 · 最多使用 72 USDT 保证金");
    fact("历史完整时点",history.complete+" / "+history.total,"共用相同的入场及到期报价");
    fact("历史小额净额",gain(base.net,4),"首档参与率 "+num(history.share*100,0)+"% · USDT",tone(base.net));
    put("notice","每个时点先记录计划，再核对首个同步报价。下表显示固定目标量账户的一小时首档结算。深度不足时保留缺口，分批退出另行核算。");
    const panel=make(el("orders"),"div");
    const choices=make(panel,"div",undefined,"choices");
    const share=make(make(choices,"label","分批平仓 · 每次最多使用的首档数量"),"select");
    share.id="depth-share";
    share.append(new Option("100%","1"),new Option("20%","0.2"));
    share.value=String(depthShare);
    share.addEventListener("change",()=>{depthShare=Number(share.value);depth();el("depth-share").focus({preventScroll:true});});
    if(available){
      const sample=make(make(choices,"label","查看已复核时点"),"select");
      sample.id="depth-sample";
      for(const record of settled)sample.append(new Option(clock(record.start).slice(5,16),record.start));
      sample.value=String(available.start);
      sample.addEventListener("change",()=>{depthSample=Number(sample.value);depth();el("depth-sample").focus({preventScroll:true});});
      make(panel,"h3",clock(available.start).slice(5,16)+" · 分批退出");
      comparisonTable(panel,"actualDepth","同一时点不同入场数量的分批退出结果");
      const sampleRows=available.rows.filter(r=>r.share===depthShare).sort((a,b)=>a.mode-b.mode);
      table("actualDepth",["数量方案","成交","名义金额","占用保证金","追加等待（秒）","净收益","状态"],sampleRows.map(r=>({
        selected:r.mode===data.main,values:[depthNames[r.mode],r.trades,num(r.nominal),num(r.margin),r.delay===null?"—":num(r.delay),signed(r.net,5),r.issue||"已结清"]
      })));
    }
    showObservation(panel,follow.iteration.observation);
    make(panel,"h3","固定目标量 · 预先登记时间");
    table("primary",["开始","状态","事前定价","入场标的","成交笔数","成交金额","首档净额"],data.forecast.map(r=>({
      selected:r.start===available?.start,values:[clock(r.start).slice(5,16),r.status,r.ordersAt?clock(Math.floor(r.ordersAt/1000)).slice(11):"—",
      r.selected===null?"—":r.selected.join(" / ")||"空仓",r.filled??"—",r.notional===undefined?"—":num(r.notional),signed(r.net,5)]
    })));
    put("mainFoot","逐仓维持保证金率按 5% 模拟。时间间隔中的收益不做估算，缺失时点显示为横线。");
    table("more",["入场数量","成交笔数","成交名义金额","手续费","净收益","最差单次","需追加等待"],history.rows.map(r=>({
      selected:r.mode===data.main,values:[depthNames[r.mode],r.trades,num(r.nominal),num(r.fee,4),signed(r.net,5),signed(r.worst,5),r.delayed+" 次"]
    })));
    put("extra","在 "+history.complete+" 个可核验时点中，按事前深度中位数确定数量较小额原版的累计净额变化为 "+gain(test.net-base.net,5)+" USDT。合约和行情重复出现，各时点分别从 80 USDT 开始，金额合计仅用于研究。");
  }
  let capitalEnv=1,capitalMode=null,capitalDay=null,capitalFamily=null;
  function figurePart(parent,name,fields,text){
    const item=document.createElementNS("http://www.w3.org/2000/svg",name);
    for(const [key,value] of Object.entries(fields))item.setAttribute(key,String(value));
    if(text!==undefined)item.textContent=text;
    parent.append(item);
    return item;
  }
  function showCurve(root,series,selected,baseline){
    const carry=series.study===221;
    const compared=carry?"当日平仓":"不暂停";
    const dayCount=selected.days;
    const primary=[series.initial,...selected.balance.map(v=>v/series.scale)];
    const control=[series.initial,...baseline.balance.map(v=>v/series.scale)];
    const size=20*Math.ceil(Math.max(...primary,...control)/20);
    const canvas=figurePart(root,"svg",{viewBox:"0 0 880 256",width:"100%",role:"img","aria-label":"所选账户与"+compared+"账户的每日已结算余额，初始 80 USDT"});
    const x=i=>54+806*i/dayCount;
    const y=n=>220-196*n/size;
    for(let k=0;k<=4;k++){
      const value=size*k/4;
      figurePart(canvas,"line",{x1:54,x2:860,y1:y(value),y2:y(value),stroke:"var(--line)"});
      figurePart(canvas,"text",{x:46,y:y(value)+4,"text-anchor":"end",fill:"var(--muted)","font-size":13},num(value,0));
    }
    for(const row of selected.years){
      const yearStart=Math.max(0,Math.round((Date.UTC(row.year,0,1)/1000-28800-selected.start)/86400));
      figurePart(canvas,"text",{x:x(yearStart),y:242,fill:"var(--muted)","font-size":14},row.year+" 年");
    }
    figurePart(canvas,"line",{x1:54,x2:860,y1:y(series.initial),y2:y(series.initial),stroke:"var(--muted)","stroke-dasharray":"3 5"});
    for(const [line,color,width] of [[control,"#c48232",1.8],[primary,"var(--bar)",2.4]]){
      const d=line.map((v,i)=>(i===0?"M":"L")+x(i).toFixed(2)+" "+y(v).toFixed(2)).join("");
      figurePart(canvas,"path",{d,stroke:color,"stroke-width":width,fill:"none","stroke-linejoin":"round"});
    }
    const cursor=figurePart(canvas,"line",{y1:20,y2:221,stroke:"var(--ink)","stroke-width":1,"stroke-dasharray":"3 3"});
    const point=figurePart(canvas,"circle",{r:4.5,fill:"var(--bar)",stroke:"var(--paper)","stroke-width":1.5});
    const readout=make(root,"p",undefined,"notice");
    const controls=make(root,"div",undefined,"choices");
    const previous=make(controls,"button","前一天"),slider=make(controls,"input"),next=make(controls,"button","后一天");
    previous.type="button";next.type="button";
    slider.type="range";slider.min="1";slider.max=String(dayCount);slider.step="1";slider.style.flex="1 1 130px";
    slider.setAttribute("aria-label","查看资金曲线的结算日");
    const statuses={P:"按参考规则暂停",I:"空仓",G:"到账盈利未满 10 USDT",T:carry?"到账与净值均达标":"净额达标",L:"到账无正收益",C:"仅到账达标",E:"仅净值达标"};
    const move=position=>{
      capitalDay=Math.max(1,Math.min(dayCount,Math.round(position)));
      const i=capitalDay;
      previous.disabled=i===1;next.disabled=i===dayCount;
      slider.value=String(i);
      cursor.setAttribute("x1",x(i));cursor.setAttribute("x2",x(i));
      point.setAttribute("cx",x(i));point.setAttribute("cy",y(primary[i]));
      const date=clock(selected.start+(i-1)*86400).slice(0,10);
      const cash=primary[i]-primary[i-1];
      const floating=day=>(selected.floating?.[day]??0)/series.scale;
      const pnl=carry?" · 净值变化 "+gain(cash+floating(i)-floating(i-1),4)+(Object.hasOwn(selected.floating,i)?" · 留仓过夜":""):"";
      readout.textContent=date+" · "+statuses[selected.status[i-1]]+" · 当天到账 "+gain(cash,4)+pnl+" · 余额 "+num(primary[i],4)+" · "+compared+"余额 "+num(control[i],4)+" USDT";
      slider.setAttribute("aria-valuetext",readout.textContent);
    };
    previous.addEventListener("click",()=>move(capitalDay-1));
    next.addEventListener("click",()=>move(capitalDay+1));
    slider.addEventListener("input",()=>move(Number(slider.value)));
    canvas.addEventListener("pointerdown",event=>{
      const box=canvas.getBoundingClientRect();
      if(box.width>0)move(((event.clientX-box.left)*880/box.width-54)*dayCount/806);
    });
    const low=make(controls,"button","定位最低余额");
    low.type="button";
    low.addEventListener("click",()=>move(selected.balance.indexOf(Math.min(...selected.balance))+1));
    if(carry){
      const jump=make(controls,"button","定位最差净值日");
      jump.type="button";
      const delta=primary.slice(1).map((value,n)=>value-primary[n]+((selected.floating[n+1]??0)-(selected.floating[n]??0))/series.scale);
      jump.addEventListener("click",()=>move(delta.indexOf(Math.min(...delta))+1));
      const index=selected.status.indexOf("C");
      if(index>=0){
        const split=make(controls,"button","定位仅到账达标日");
        split.type="button";split.addEventListener("click",()=>move(index+1));
      }
    }
    move(capitalDay??dayCount);
  }
  function showLatestDays(panel,data,env){
    if(!data)return;
    const [base,changed]=data.profiles[env].accounts;
    const range=clock(data.from).slice(0,10)+" 至 "+clock(data.through-86400).slice(0,10);
    make(panel,"h3",range+" · 独立五日回放");
    make(panel,"p","固定 36-52 浮盈隔夜、复投 25% · "+(env?"高成本与延迟":"常规执行")+" · 从 80 USDT 重新开始。表中每日账目来自原版，最后一列比较限制止损后首次同向重开的方案。","note");
    comparisonTable(panel,"five-day-ledger","最近完整回放逐日到账及同方向重开对照");
    table("five-day-ledger",["日期","开仓","手续费","资金费","到账净额","净值变化","已结余额","当日风控","限制重开净额"],base.days.map((r,i)=>({
      selected:r.hit,values:[clock(r.start).slice(5,10),r.orders,num(r.fees,4),signed(r.funding,4),signed(r.cash,4),signed(r.equity,4),num(r.balance,4),r.trigger===0?"—":r.trigger>0?"止盈":"日损",signed(changed.days[i].cash,4)]
    })));
    make(panel,"p","原版 120 小时净收益 "+gain(base.net,4)+" USDT，每小时 "+gain(base.rate,6)+"，双达标 "+base.hits+" 天。限制重开后有 "+changed.cuts+" 次缩量，五日净收益 "+gain(changed.net,4)+" USDT。四年同口径净增量 "+gain(changed.longNet-base.longNet,4)+" USDT，保留原版。","notice");
  }
  function capital(){
    heading("连续账户余额","北京时间逐日结算 · 初始 80 USDT · 不注入新本金","按自然年核对资金","");
    const study=follow?.iteration;
    const carry=Boolean(study?.carry)&&(capitalFamily??1)===1;
    const series=carry?study?.carry:study?.capital;
    if(!series){blankReport();return;}
    if(capitalMode===null||capitalMode>=series.labels.length)capitalMode=carry?1:3;
    const paths=series.profiles[capitalEnv].accounts;
    const chosen=paths[capitalMode];
    const panel=make(el("orders"),"div");
    const choices=make(panel,"div",undefined,"choices");
    const menu=(key,label,list,value,change)=>{
      const pick=make(make(choices,"label",label),"select");
      pick.id="capital-"+key;
      list.forEach((name,i)=>pick.append(new Option(name,i)));
      pick.value=String(value);
      pick.addEventListener("change",()=>{change(Number(pick.value));capital();el(pick.id).focus({preventScroll:true});});
    };
    if(study.carry&&study.capital)menu("family","策略对照",["56-52 · 暂停规则","36-52 · 持仓与复投"],Number(carry),v=>{capitalFamily=v;capitalMode=null;});
    menu("env","执行条件",["常规","较高成本与延迟"],capitalEnv,v=>{capitalEnv=v;});
    menu("version","资金曲线",series.labels,capitalMode,v=>{capitalMode=v;});
    fact("期末余额",num(chosen.closing)+" USDT","初始 80 · 净收益 "+gain(chosen.net,2),tone(chosen.net));
    fact("每小时净收益",gain(chosen.perHour,6),num(chosen.days*24,0)+" 小时 · 包含空仓",tone(chosen.perHour));
    fact("最大回撤",percent(chosen.draw),"最低日终余额 "+num(chosen.bottom)+" USDT","negative");
    fact((carry?"双达标 ":"达标 ")+chosen.hits+" 天","最长 "+chosen.streak+" 天",carry?"完整自然月达标 "+chosen.passed+" / "+chosen.months:"已结清 "+num(chosen.days,0)+" 天 · 每天目标 10");
    put("notice",carry?"历史回放 · 逐仓 2 倍。当天已结净额和可平仓净值增量均达到 10 USDT 才计双达标。到账达标 "+chosen.cashHits+" 天，其中 "+(chosen.cashHits-chosen.hits)+" 天净值增量未达标。隔夜 "+chosen.overnights+" 天。":"每次只用已结算余额。逐仓 2 倍，最多用参与资金的 60% 作保证金，名义仓位上限为其 1.2 倍。利润一半可复投。所有结果来自历史回放。");
    const legend=make(panel,"div",undefined,"choices");
    const name=make(legend,"strong","━ "+series.labels[capitalMode]);name.style.color="var(--bar)";
    const contrast=make(legend,"strong","━ "+series.labels[0]);contrast.style.color="#b27426";
    make(legend,"span","┄ 初始本金 · 单位为 USDT","note");
    showCurve(panel,series,chosen,paths[0]);
    if(carry){
      const r=chosen.rolling;
      make(panel,"p",r?"每次重新从 80 USDT 开始 · "+r.windows+" 个重叠的 30 天窗口中，"+r.complete+" 个完整结清，"+r.passed+" 个每天达标。最长连续 "+r.streak+" 天，单个窗口最多 "+r.hits+" 天达标，30 天净额中位数 "+gain(r.medianNet,4)+" USDT。":"本方案展示连续账户及月初重启对照。独立 30 天窗口仅列出已完成同口径复核的方案。","notice");
    }
    const info=make(panel,"details");
    make(info,"summary","查看参考规则与风险口径");
    if(carry){
      make(info,"p","36-52 使用高成本参考账户过去 30 和 90 天的已到期结果。两段净额均非正时暂停。预留一天隔离期，先用起点前 120 天预热。参与资金为剩余本金加可复投的已结利润，新单名义额度上限为参与资金的 1.2 倍。转弱降仓只在 30 天非正、90 天盈利时改为 0.9 倍。");
      make(info,"p","浮盈隔夜在北京时间 23:49 检查可平仓净值是否高于已结余额，仍须满足保护、次日准入与月末清仓规则。账户曲线按已结余额绘制，最大回撤按分钟可平仓净值测算。复投仅使用已落地的利润。");
    }
    make(info,"p","参考账户每天单独用 80 USDT 观察原策略，损益不进入连续账户。保留完整一天的结果隔离期。双环境规则仅在过去 30 天和 90 天的累计净额在两种执行条件下都非正时暂停。压力参考只看较高成本与延迟的结果。");
    make(info,"p","预热使用起点前的历史数据。未预热时，资料不足的日期继续按原版执行。每日损失达到参与资金的 5% 时发出退出要求，带日损上限的方案还在此基础上取 4 USDT 的较小值。实际成交可能继续亏损。回撤按分钟估算的可平仓净值计算，曲线显示每日到账后的余额。");
    if(carry)showLatestDays(panel,study.recent,capitalEnv);
    make(panel,"h3","同一初始资金与风险设置的历史对照");
    table("primary",["方法","期末余额","每小时","最大回撤",carry?"最差净值日":"最差日","暂停日数",carry?"双达标天数":"达标天数","最长连续"],paths.map((r,i)=>({
      selected:i===capitalMode,values:[series.labels[i],num(r.closing),signed(r.perHour,6),percent(r.draw),signed(r.worst),r.paused,r.hits,r.streak]
    })));
    put("mainFoot",capitalMode===0?"不暂停账户沿用原始信号和统一保护规则。":"另从 "+chosen.attempts+" 个相同月初启动并追踪到共同终点，所选方案有 "+chosen.improved+" 个起点优于不暂停账户。各起点有重叠，时薪差中位数 "+(chosen.medianChange===null?"—":gain(chosen.medianChange,6))+" USDT。");
    if(carry)put("mainFoot","最差到账日 "+gain(chosen.worstCash,2)+" USDT，最差净值日 "+gain(chosen.worst,2)+" USDT。"+(capitalMode===0?"同日平仓、复投 25% 为本组对照。":"从 "+chosen.attempts+" 个相同月初重启至同一终点，"+chosen.improved+" 个起点的每小时净收益高于当日平仓、复投 25% 的对照。"));
    table("more",["年份","天数","期初","期末","到账净额","手续费","资金费用","开仓","暂停",carry?"双达标":"达标"],chosen.years.map(r=>({
      values:[r.year,r.days,num(r.opening),num(r.closing),signed(r.net),num(r.fees),num(r.funding),r.trades,r.paused,r.hits]
    })));
    put("extra",clock(chosen.start).slice(0,10)+" 至 "+clock(chosen.start+(chosen.days-1)*86400).slice(0,10)+"。资金费用为负表示收到资金费。点击曲线或拖动滑块可查看每日结果。");
  }
  function entries(){
    heading("入场经验复盘","六种选择 · 同一入场时点、市场与风险预算","事前记录与到期复核","");
    const item=follow?.iteration?.entries;
    if(!item){blankReport();return;}
    fact("入场意向",String(item.plans),"共 "+(6*item.plans)+" 条历史推演");
    fact("完整对照",String(item.complete),String(item.plans-item.complete)+" 次资料缺失，单列处理");
    fact("原价未成交",String(item.missed),"仅统计资料齐全的机会");
    fact("经验卡",String(item.cards),item.eligible+" 次形成可用建议");
    put("notice","下表只比较原价未成交的 "+item.missed+" 次机会。改价和等待共用相同行情，模拟差额分开核算，计入账户 "+num(item.credit,2)+" USDT。");
    table("primary",["入场动作","补成交","盈利","亏损","净额（USDT）"],item.alternatives.map(r=>({values:[r.action,r.filled,r.profitable,r.negative,signed(r.net,5)]})));
    put("mainFoot","两种改价均须比原价改善至少 0.5 倍单笔风险金额，且其他方案无明显反例，才建立候选经验。相同市场状态下用后续不重叠的机会核验。");
    const sample=item.forward;
    const title=["合约","事前判断","建议","改变决策","状态",...item.alternatives.map(v=>v.action)];
    const rows=sample?.rows.map(r=>({values:[r.symbol,r.reason,r.advice||"无",r.applied?"是":"否",r.result,...(r.values||Array(6).fill(null)).map(n=>signed(n,5))]}))||[];
    table("more",title,rows);
    put("extra",sample?"建议记录于北京时间 "+clock(Math.floor(sample.issued/1000))+"，一小时评价时点 "+clock(sample.due)+"。各路径为单笔模拟净额，策略账户按原始交易单独核算。":"暂无已登记的事前判断。");
  }
  function feedback(){
    heading("币安模拟盘 · 完整净收益","逐仓 1 倍 · 虚拟资金 80 USDT","亏损记录的处理","以独立账户时间段分类。跨策略同一行情有关联，缺失数据单列。");
    table("primary",["记录","金额"],[]);table("more",["证据","记录"],[]);
    put("mainFoot","");
    if(!follow){put("notice","正在核对模拟盘与训练记录…");return;}
    const v=follow.venue,c=follow.coverage;
    const fmt=ms=>clock(Math.floor(ms/1000)).slice(5);
    const balance=v.nav==null?"待核对":num(v.nav,6);
    fact("账户净值",balance,"含启动测试及信号交易");
    fact("每小时净收益",v.valid?gain(v.perHour,6):"待核对",num(v.hours,3)+" 小时 · 含等待",v.valid?tone(v.perHour):"");
    fact("启动测试净贡献",gain(v.contributions["流程"],6),"费用合计 "+num(v.fee,6),tone(v.contributions["流程"]));
    const active=v.contributions["信号"]+(v.unrealized||0);
    fact("信号净贡献",v.valid?gain(active,6):"待核对","未平仓 "+v.openCount+" 笔",v.valid?tone(active):"");
    const rejects=v.checks.filter(x=>x.kind==="信号拒绝"||x.kind==="放弃");
    const no=rejects.map(x=>fmt(x.time).slice(6)+" "+(x.name||"")+" "+(x.reason||x.kind));
    put("notice",fmt(v.start)+" 至 "+fmt(v.through)+" 北京时间。"+(no.length?"跳过 "+no.join("，")+"。":"")+"未成交机会不计入已实现收益。");
    const rows=v.orders.map(x=>({values:[fmt(x.first).slice(6),x.name,x.purpose==="流程"?"启动测试":"策略信号",px(x.quantity),px(x.entry),px(x.exit),num(x.cost,7),[gain(x.net,7),x.net],x.reason]}));
    table("primary",["时间","合约","归属","数量","均价","退出均价","手续费","净收益","退出原因"],rows);
    put("mainFoot","成交损益 "+gain(v.priceContribution,7)+"，资金费影响 "+gain(v.funding,7)+"，扣费后已实现 "+gain(v.settled,7)+" USDT。此账户与公开盘口模拟分别核算。");
    put("subheading",c.arms+" 个账户 · "+c.windows+" 个观察区间");
    table("more",["亏损记录","区间数","复核动作"],c.factors.map(r=>({values:[r.reason,r.cases,r.action]})));
    put("extra","盈利 "+c.gain+"，亏损 "+c.loss+"，持平 "+c.flat+"，资料缺失 "+c.missing+"。已归档至北京时间 "+clock(follow.through).slice(5)+"，不同资金规模的损益分开核对。");
    const area=make(el("orders"),"div");
    iteration(area,follow.iteration);
    make(area,"h3","四年成本回放 · 研究对照");
    const box=make(area,"div",undefined,"table");
    const t=make(box,"table");t.id="studyResults";t.createTHead();t.createTBody();
    const choices=follow.costed.map(r=>({values:[r.context?"按相对走势缩量":r.scale+" 倍数量",[gain(r.net,2),r.net],gain(r.rate,6),percent(r.draw),num(r.loss,3),[gain(r.worst,2),r.worst]]}));
    table("studyResults",["数量规则","累计净额","每小时","最大回撤","最大日损","压力最低净额"],choices);
    make(area,"p","80 USDT · 34,896 小时 · 每种规则 "+follow.costed[0].tests+" 组成本、名单及成交条件。按模拟盘两次往返校准成本，放大数量仅用于研究。");
    make(area,"h3","币安模拟盘已完成的交易");
  }
  let chosenId=Number(query.get("candidate"))||3006,filterMode="all";
  function catalog(){
    heading("研究候选留档","初始 80 USDT · 2 倍逐仓 · 已扣交易费、滑点、价差和资金费","保留原因与复验结果","");
    const source=follow?.iteration?.catalog;
    if(!source){blankReport();return;}
    const items=source.cases;
    fact("已筛选配置",num(source.pool,0),"前段通过 "+source.prior+" 项");
    fact("收益候选",String(source.count),"四组净收益均高于原版");
    fact("七项风险均未恶化",String(source.passed),"四组核心回放同时通过");
    fact("连续 30 天达标","0 项","已留档 · 仅供研究");
    put("notice","留档用于后续研究。收益、风险和连续盈利分开判断，所有候选均未启用实盘。");
    const root=make(el("orders"),"div");
    const choices=make(root,"div",undefined,"choices");
    const scope=make(make(choices,"label","筛选条件"),"select");
    scope.id="candidate-filter";
    for(const [value,label]of [["all","全部收益候选"],["risk","四组均增收且风险未恶化"],["open","重启时存在未结清"]])scope.append(new Option(label,value));
    scope.value=filterMode;
    const pool=items.filter(r=>filterMode==="all"||(filterMode==="risk"?r.risk===4:r.restarts[2]>0)).sort((a,b)=>b.risk-a.risk||b.results[1][0]-a.results[1][0]||a.id-b.id);
    if(!pool.length){filterMode="all";catalog();return;}
    const current=pool.find(r=>r.id===chosenId)??pool[0];
    chosenId=current.id;
    const pick=make(make(choices,"label","候选编号"),"select");
    pick.id="candidate-id";
    for(const r of pool)pick.append(new Option(String(r.id)+" · "+r.risk+"/4 组风险通过",String(r.id)));
    pick.value=String(chosenId);
    function change(select){
      catalog();
      const url=new URL(location.href);
      url.searchParams.set("candidate",String(chosenId));
      window.history.replaceState(null,"",url);
      el(select).focus({preventScroll:true});
    }
    scope.addEventListener("change",()=>{filterMode=scope.value;change("candidate-filter");});
    pick.addEventListener("change",()=>{chosenId=Number(pick.value);change("candidate-id");});
    const [family,reinvest,share,take,stop,loss]=current.setup;
    const [wins,n,failed,month,env,delta]=current.restarts;
    make(root,"h3",current.id+" 号 · 保留原因");
    make(root,"p",current.why);
    make(root,"p","36-52"+(family<0?" · 不补充":" · 暂停日采用第 "+family+" 组，额度 "+num(share*100,0)+"%")+" · 复投 "+num(100*reinvest,1)+"% · 止盈触发 "+num(take,1)+" USDT · 保护距离 "+num(stop*100,0)+"% · 日损触发 "+num(loss*100,0)+"%","note");
    make(root,"p","收益与七项风险同时通过 "+current.risk+"/4 组核心对照。替换名单与剔除高贡献币后合计通过 "+current.robust+"/16 组。月初重启有 "+wins+"/"+n+" 组增收，另有 "+failed+" 组未结清。","note");
    make(root,"p","最弱重启为 "+month+" 的"+(env?"高成本":"常规")+"条件，相对原版 "+gain(delta,3)+" USDT。"+current.next,"notice");
    const note=make(root,"details");
    make(note,"summary","风险指标与试验范围");
    make(note,"p","七项依次为最大回撤、最差净值日、最差 5% 日期平均收益、日损超额、日内最深浮亏、最低余额和最低逐仓余量。各项与相同起点的原版比较。");
    make(note,"p","四年覆盖 2023-01-02 至 2026-12-24，后段从 2026-01-01 重新启动。2026 年已用于筛选。月初重启是 35 个起点与两种成本，彼此有时间重叠。双达标要求当天已结净额和可平仓净值变化均达到 10 USDT。");
    table("primary",["历史对照","净收益","相对原版","每小时净额","最大回撤","最差净值日","最差 5% 均值","双达标天数","最长连续"],current.results.map((v,i)=>({
      selected:false,values:[["四年常规","四年高成本","后段常规","后段高成本"][i],signed(v[0],2),signed(v[1],2),signed(v[0]/(24*(i<2?1453:358)),6),percent(v[2]),signed(v[3],3),signed(v[4],3),v[5],v[6]]
    })));
    put("mainFoot","2026-12-30 至 2027-01-01 从 80 USDT 另行重启。常规 "+gain(current.fresh[0],4)+"，高成本 "+gain(current.fresh[1],4)+" USDT。"+(current.changed?"已改变模拟成交。":"成交与原版相同，增量为零。"));
    put("subheading","收益候选 · "+pool.length+" 项");
    table("more",["编号","四年常规净额","四年高成本净额","风险通过","扩展通过","重启增收","最长连续"],pool.map(r=>({
      selected:r.id===chosenId,values:[r.id,signed(r.results[0][0]),signed(r.results[1][0]),r.risk+" / 4",r.robust+" / 16",r.restarts[0]+" / "+r.restarts[1],r.longest+" 天"]
    })));
    const cells=el("more").tBodies[0].rows;
    pool.forEach((r,i)=>{
      const slot=cells[i].cells[0];slot.replaceChildren();
      const button=make(slot,"button",String(r.id));
      button.type="button";button.setAttribute("aria-label","查看候选 "+r.id);
      button.addEventListener("click",()=>{chosenId=r.id;change("candidate-id");el("candidate-id").scrollIntoView({block:"center"});});
    });
    const special=source.exception;
    const box=make(el("second"),"div");
    box.dataset.caseDetail="risk";
    make(box,"h3","专项留档 · 第 "+special.study+" 轮入场复核");
    make(box,"p",special.why+" "+clock(special.when).slice(0,16)+" 的 "+special.n+" 条路径涉及同一次行情。");
    make(box,"p",special.limit+" "+special.next,"note");
    put("extra","研究记录 249 · 不加入资金分配。请选择上方编号查看配置及未通过的条件。");
  }
  async function updateReview(){
    const id=++reviewEpoch;
    try{
      const res=await fetch("/api/pilot/feedback",{cache:"no-store"});
      const packet=await res.json();
      if(id!==reviewEpoch||!inReview())return;
      if(!res.ok||packet.paper!==true)throw Error("尚无通过核对的结果");
      if(follow?.asof===packet.asof&&follow?.verified===packet.verified)return;
      follow=packet;
      if(state)render();
    }catch(error){
      if(id!==reviewEpoch||!inReview())return;
      follow=null;
      if(state)render();
      put("notice","复盘数据暂不可用，请检查发布状态。");
    }
  }
  function render(){
    if(!state)return;
    document.querySelectorAll("[data-section]").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.section===view)));
    orders=state.plans.at(-1).orders;
    const history=state.history;
    choice("size",[...new Set(history.sizes.map(s=>s.size))].sort((a,b)=>a-b).map(n=>[n,n+" 倍"]),1);
    choice("margin",[...new Set(history.sizes.map(s=>s.leverage))].sort((a,b)=>a-b).map(n=>[n,n+" 倍"]),1);
    ({now:balances,ticket,quick,feedback,target,entries,depth,capital,catalog,history:historical,sizes:leverage})[view]();
    show("timeChoice",!inReview());
    show("export",!inReview()||!!follow);
    if(inReview()){
      put("last",follow?"复盘发布于 "+clock(Math.floor(follow.asof/1000))+" · 北京时间 · 研究与模拟":"等待复盘资料");
      el("export").href="/api/pilot/feedback?download=true";
      put("proof",follow?"复盘校验值 "+follow.verified:"");
      return;
    }
    el("export").href="/api/pilot?download=1&through="+state.through;
    put("last","最近核验 "+clock(state.through)+" · 北京时间 · "+(state.through===state.stamps.at(-1)?"最新账本":"归档账本"));
    put("proof","账本校验值 "+state.proof);
  }
  async function update(stamp,quiet){
    const epoch=++sequence;
    const requested=Date.now();
    try{
      const res=await fetch("/api/pilot"+(stamp?"?through="+stamp:""),{cache:"no-store"});
      const payload=await res.json();
      if(epoch!==sequence)return;
      if(!res.ok)throw new Error(payload.detail||"读取失败");
      if(!state||state.through!==payload.through){el("form").reset();put("result","");}
      state=payload;fetched=requested;
      choice("time",state.stamps.slice().reverse().map(t=>[t,clock(t).slice(0,16)]),state.through);
      el("time").value=String(state.through);
      el("export").href="/api/pilot?download=1&through="+state.through;
      show("failure",false);show("export",true);show("display",true);
      render();
    }catch(error){
      if(epoch!==sequence)return;
      state=null;
      put("failure","数据不可用，请暂停新增仓位。"+error.message);
      put("last",quiet?"行情更新失败":"尚无可用账本");
      show("failure",true);show("export",false);show("display",false);
    }
  }
  function recalculate(event){
    event.preventDefault();
    const order=orders.find(r=>r.symbol===el("contract").value);
    if(!order)return;
    const value=Number(el("price").value),qty=Number(el("qty").value);
    const step=Number(order.step),tick=Number(order.tick);
    if(!Number.isFinite(value)||!Number.isFinite(qty)||value<=0||qty<=0||Math.abs(qty/step-Math.round(qty/step))>1e-7){
      put("result","请核对成交均价、正数数量及数量步长 "+px(step)+"。");return;
    }
    const raw=value*(1-order.side*.06)/tick;
    const stop=(order.side>0?Math.ceil(raw-1e-10):Math.floor(raw+1e-10))*tick;
    if(!(stop>0&&Number.isFinite(stop))){put("result","成交价超出支持范围。");return;}
    const estimate=qty*(Math.abs(stop-value)+value*.00075+stop*.00095);
    const exceed=qty*value>6.0000001||qty>Number(order.qty)+1e-9;
    put("result",(exceed?"实际仓位超过本轮意向，请先核对超额敞口。":"")+order.symbol+" · "+side(order.side)+" · 保护触发价 "+px(stop)+" · 触发价附近估计损失 "+num(estimate,5)+" USDT。尚未提交保护单。");
  }
  const reviewButton=document.querySelector('[data-section="feedback"]');
  for(const [key,label] of [["depth","盘口模拟"],["entries","入场复盘"],["target","每日目标"],["catalog","候选策略"],["capital","连续资金"]]){
    const button=document.createElement("button");
    button.type="button";
    button.textContent=label;
    button.dataset.section=key;
    button.setAttribute("aria-pressed","false");
    reviewButton.after(button);
  }
  document.querySelectorAll("[data-section]").forEach(b=>b.addEventListener("click",()=>{
    view=b.dataset.section;
    const url=new URL(location.href);
    if(view!=="catalog")url.searchParams.delete("candidate");
    if(inReview()){
      url.searchParams.set("review","1");
      if(view==="feedback")url.searchParams.delete("section");
      else url.searchParams.set("section",view);
    }else{
      url.searchParams.delete("review");
      url.searchParams.delete("section");
    }
    window.history.replaceState(null,"",url);
    render();
    if(inReview())updateReview();
  }));
  el("time").addEventListener("change",e=>update(e.target.value,false));
  el("controls").addEventListener("change",render);
  el("refresh").addEventListener("click",()=>{update(null,false);if(inReview())updateReview();});
  el("form").addEventListener("submit",recalculate);
  el("form").addEventListener("input",()=>put("result",""));
  el("contract").addEventListener("change",()=>{el("price").value="";el("qty").value="";put("result","");});
  setInterval(()=>{
    if(document.visibilityState!=="visible")return;
    if(inReview())updateReview();
    else if(state&&state.through===state.stamps.at(-1)&&["now","quick"].includes(view))update(null,true);
    else afterTime();
  },15000);
  let quickFetch=0;
  setInterval(()=>{
    if(document.visibilityState!=="visible"||!state)return;
    quickStatus();
    if(view==="ticket")afterTime();
    if(!["quick","now"].includes(view)||state.through!==state.stamps.at(-1))return;
    const now=state.asof+Math.max(0,Date.now()-fetched);
    const second=(now/1000)%3600;
    if(now>state.end*1000||second<899||second>=960||Date.now()-quickFetch<1000)return;
    if(state.prompt?.current?.action>=Math.floor(now/3600000)*3600+900)return;
    quickFetch=Date.now();
    update(null,true);
  },250);
  update(null,false);
  if(inReview())updateReview();
})();
