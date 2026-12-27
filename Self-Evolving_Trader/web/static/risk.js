(() => {
  "use strict";
  const el=id=>document.getElementById(id);
  const num=(x,d=2)=>Number(x).toLocaleString("zh-CN",{minimumFractionDigits:d, maximumFractionDigits:d});
  const money=(x,d=2)=>(x>1e-8?"+":"")+num(Math.abs(x)<1e-8?0:x,d);
  const pct=x=>money(x)+"%";
  const date=t=>new Date((t+28800)*1000).toISOString().slice(0,16).replace("T"," ");
  const month=t=>date(t).slice(0,7);
  const tone=x=>x>1e-8?"positive":x< -1e-8?"negative":"";
  const put=(id,text)=>{el(id).textContent=text;};
  const cell=(box,name,text,cls)=>{
    const node=document.createElement(name);
    if(text!==undefined)node.textContent=text;
    if(cls)node.className=cls;
    box.appendChild(node);
    return node;
  };
  let data=null,sequence=0,view="budget",graph=null;
  function select(id,options,defaultValue){
    const field=el(id),initial=field.value;
    field.replaceChildren(...options.map(([v,s])=>new Option(s,v)));
    if(options.some(([v])=>String(v)===initial))field.value=initial;
    else field.value=String(defaultValue);
  }
  function fact(label,value,annotation,cls){
    const box=cell(el("facts"),"div");
    cell(box,"span",label,"note");
    cell(box,"strong",value,cls);
    cell(box,"small",annotation);
  }
  function row(items,extra=false,selected=false){
    const target=cell(el(extra?"items":"rows"),"tr");
    if(selected)target.classList.add("selected");
    for(const value of items){
      const c=cell(target,"td",Array.isArray(value)?value[0]:value);
      if(Array.isArray(value))c.className=tone(value[1]);
    }
  }
  function title(label,units,names,secondary){
    put("heading",label);put("unit",units);
    for(const [id,keys] of [["cols",names],["fields",secondary]]){
      const tr=cell(el(id),"tr");
      for(const name of keys)cell(tr,"th",name).scope="col";
    }
  }
  function active(ids){
    document.querySelectorAll("#filters select").forEach(s=>{s.closest("label").hidden=!ids.includes(s.id);});
  }
  function draw(){
    const box=el("plot");
    box.replaceChildren();
    if(!graph || !box.clientWidth)return;
    const [series,labels,formatX,formatY,alt]=graph;
    const key=cell(box,"div",undefined,"plotkey");
    for(const name of labels)cell(key,"span",name);
    const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
    svg.setAttribute("class","chart");
    svg.setAttribute("role","img");
    svg.setAttribute("aria-label",alt);
    box.appendChild(svg);
    const add=(tag,properties,value)=>{
      const item=document.createElementNS(svg.namespaceURI,tag);
      Object.entries(properties).forEach(([k,v])=>item.setAttribute(k,String(v)));
      if(value!==undefined)item.textContent=value;
      svg.appendChild(item);
      return item;
    };
    const w=box.clientWidth,h=238;
    const all=series.flat();
    const left=Math.min(...all.map(d=>d[0])),right=Math.max(...all.map(d=>d[0]));
    const low=Math.min(...all.map(d=>d[1])),high=Math.max(...all.map(d=>d[1]));
    const margin=60;
    const x=v=>margin+(w-72)*(v-left)/Math.max(.001,right-left);
    const y=v=>h-34-(h-54)*(v-low)/Math.max(.001,high-low);
    for(let j=0;j<=4;j++){
      const v=low+(high-low)*j/4,yy=y(v);
      add("line",{x1:margin,y1:yy,x2:w-12,y2:yy,stroke:"var(--line)"});
      add("text",{x:margin-7,y:yy+4,"text-anchor":"end"},formatY(v));
    }
    const ticks=w<380?2:w<540?3:5;
    for(let j=0;j<ticks;j++){
      const index=Math.round((series[0].length-1)*j/(ticks-1));
      const xx=series[0][index][0];
      add("text",{x:x(xx),y:h-9,"text-anchor":j===0?"start":j===ticks-1?"end":"middle"},formatX(xx));
    }
    series.forEach((path,i)=>{
      const line=path.map(([a,b])=>[x(a),y(b)].join(",")).join(" ");
      const color=i?"var(--link)":"var(--bar)";
      add("polyline",{points:line,stroke:color,"stroke-width":2.5,fill:"none","stroke-linejoin":"round","stroke-dasharray":i?"6 4":"none"});
      for(const [a,b] of path)add("circle",{cx:x(a),cy:y(b),r:2.6,fill:color});
    });
  }
  function budget(){
    active(["amount","lag","reference"]);
    const {daily,accounts}=data.history;
    const cap=+el("amount").value,delay=+el("lag").value,ref=el("reference").value;
    const records=accounts.filter(r=>r.delay===delay);
    const focus=records.find(r=>r.cap===cap);
    const parts=focus.rolling,chosen=focus[ref];
    const worst=Math.min(...parts.map(r=>r.hour)),peak=Math.max(...parts.map(r=>r.draw));
    const longest=parts.filter(r=>r.recover<0).length;
    const label=el("reference").selectedOptions[0].text;
    title("不同入场月份的回撤","每个起点均以 10,000 USDT 开始",["仓位上限","对照每小时净收益","对照最大回撤","新账户最大回撤","新账户最差 60 分钟","最差 24 小时"],["开始月份","每小时净收益","最大回撤","回撤低点","最差 60 分钟","最差时段起点","恢复天数","缺价分钟"]);
    fact("对照每小时净收益",money(chosen.rate,3),label+" · "+num(cap,0)+" 上限",tone(chosen.rate));
    fact("新账户最大回撤",num(peak)+"%","36 个起点，分别持有 12 个月");
    fact("新账户最差 60 分钟",pct(worst),"从 "+month(parts.find(r=>r.hour===worst).start)+" 开始的账户",tone(worst));
    put("context","横轴为开户月份，纵轴为该账户随后 12 个月的最大回撤。滚动区间相互重叠。切换对照仅改变历史对照列。");
    graph=[[parts.map(r=>[r.start,r.draw])],["最大回撤"],month,x=>num(x,1)+"%","不同开始月份的最大回撤率"];
    for(const r of records){
      const q=r.rolling;
      row([num(r.cap,0),[money(r[ref].rate,3),r[ref].rate],num(r[ref].draw)+"%",num(Math.max(...q.map(v=>v.draw)))+"%",
        pct(Math.min(...q.map(v=>v.hour))),pct(Math.min(...q.map(v=>v.day)))],false,r.cap===cap);
    }
    for(const r of parts)row([month(r.start),[money(r.rate,3),r.rate],num(r.draw)+"%",date(r.low),pct(r.hour),date(r.event),r.recover<0?"到期未恢复":num(r.recover/24,1),r.gap],true);
    put("foot","账户净值按可得的分钟标记价格扣除预计退出成本计算。所选上限有 "+longest+" 个起点未在到期前收复最大回撤。缺价时刻单列。");
    put("terms","固定 10,000 上限、四年原名单、两档延迟平均每小时 "+money(daily.rate,3)+"，扣除最盈利的 10 天后为 "+money(daily.withoutTop,3)+"。联合校正后相对空仓的单侧 95% 历史下限为 "+money(daily.bound,3)+"，共比较 "+num(daily.count,0)+" 条绝对收益序列。窗口使用北京时间，月初从 UTC 零点起算。");
  }
  function incident(){
    active(["amount","entry","lag"]);
    const q=data.incident.filter(r=>r.cap===+el("amount").value&&r.delay===+el("lag").value);
    const pick=q.find(v=>v.start===el("entry").value);
    title("急跌后的反弹","北京时间 "+date(pick.at)+" 至 "+date(pick.at+3600),["起始月份","窗口期初净值","窗口期末净值","净收益","60 分钟变动"],["合约","起初多空名义","标记价格涨跌","净收益"]);
    fact("60 分钟净收益",money(pick.net),"起始账户 "+pick.start,tone(pick.net));
    fact("相对窗口期初",pct(pick.pct),"窗口期初净值 "+num(pick.before),tone(pick.pct));
    const top=pick.legs[0];
    fact("最大亏损合约",top.name,money(top.gain)+" USDT",tone(top.gain));
    put("context","相同的仓位上限下，账户积累的盈亏会改变窗口期初净值，继而改变同额损失所占的比例。");
    for(const r of q)row([r.start,num(r.before),num(r.before+r.net),[money(r.net),r.net],pct(r.pct)],false,r===pick);
    put("foot","各行共用一次行情。分合约账本按所选开始月份展示。");
    put("terms","初始名义为正表示多头，为负表示空头。窗口内成交、持仓和预计退出成本均会改变分合约结果。");
    for(const t of pick.legs)row([t.name,money(t.position),pct(t.change),[money(t.gain),t.gain]],true);
  }
  const methodNames={0:"原策略",1:"冻结新增空头",2:"分批买回",7:"全部买回",10:"分散减仓"};
  function guard(){
    active(["amount","lag","method","wait"]);
    const action=+el("method").value,wait=+el("wait").value;
    const q=data.protection.filter(r=>r.cap===+el("amount").value&&r.delay===+el("lag").value&&(r.action===0||r.wait===wait));
    const selected=q.find(r=>r.action===action),base=q.find(r=>!r.action);
    const change=selected.rate-base.rate;
    const at=(r,k)=>r.path.find(p=>p[0]===k)[1];
    const kept=at(selected,60)-at(base,60);
    title("市场急跌时的空头处理","2025 年 7 月开始 · 2025 年 10 月 11 日反弹",["动作","四年每小时净收益","相对原版每小时","剔除急跌月的增量¹","四年最大回撤","2022 年净增量"],["北京时间","原策略净值","所选净值","净值差"]);
    fact("四年每小时增量",money(change,4),"原名单 · 固定上限",tone(change));
    fact("事件窗口末净值差",money(kept),"06:20 北京时间",tone(kept));
    fact("2022 年压力净增量",money(selected.early),"完整自然年",tone(selected.early));
    put("context","曲线取同一事件的账本，起点在 05:20 之前。表格另列完整历史的结果。");
    const from=1760131200;
    const crop=r=>r.path.filter(t=>t[0]<=60);
    graph=[[crop(selected),crop(base)],[methodNames[action],methodNames[0]],x=>date(from+60*x).slice(-5),x=>num(x,0),"事件前后按分钟标记的账户净值"];
    for(const r of q)row([methodNames[r.action],[money(r.rate,4),r.rate],[money(r.rate-base.rate,4),r.rate-base.rate],[money(r.other,4),r.other],num(r.draw)+"%",[money(r.early),r.early]],false,r===selected);
    put("foot","¹ 扣除 2025 年 10 月的当月增量，仍按完整 34,896 小时分摊。保护动作使用已结束的分钟行情，常规交易和减仓共用 1% 成交量上限。");
    put("terms","市场普跌时，分批方案在单个合约过去 15 或 60 分钟跌幅达到 25%、40%、55% 后，分别买回三分之一、三分之二和全部空头。分散方案按空头名义分配同额减仓意向，实际成交金额会随数量精度和可成交量变化。");
    for(const [minute,balance] of selected.path){
      const regular=at(base,minute);
      row([date(from+minute*60),num(regular),num(balance),[money(balance-regular),balance-regular]],true,minute===60);
    }
  }
  function prospect(){
    active(["lag","fund"]);
    const f=data.forward;
    const a=f.accounts.filter(r=>r.delay===+el("lag").value&&r.reinvest===+el("fund").value);
    title("六组前向模拟","北京时间 "+date(f.start)+" 至 "+date(data.through),["模型","净收益","每小时净收益","相对不调权","成交变化数","未完成数","总持仓"],["截止时间","净收益","相对不调权","行情","执行时点","价差与滑点","手续费","资金费","退出准备变动"]);
    put("context","初始资金 10,000 USDT，每小时启动一组。已结算 "+f.hours+" 小时，尚未启动的组保留现金。不同成交假设共用相同行情。");
    put("foot","盘口模拟取当时的可见挂单，以实际观察时点估价。分钟模拟使用同方向成交量的 1%，最长工作 15 分钟。");
    put("terms","逐小时拆分 52 号相对不调权的差异，金额计入预估退出费用。成交变化数按每个小时与对照成交量不同的合约数累计。");
    if(!f.hours){fact("首笔结果待结算","—",date(f.start+3600));return;}
    const s=a.find(r=>r.code===52);
    fact("52 号累计净收益",money(s.net),"已启动 "+f.hours+" 组",tone(s.net));
    fact("每小时净收益",money(s.rate,3),"含等待和空仓时间",tone(s.rate));
    fact("相对不调权",money(s.difference),"成交变化 "+s.changed+" 次",tone(s.difference));
    for(const r of a)row([r.code+" · "+r.label,[money(r.net),r.net],money(r.rate,3),[money(r.difference),r.difference],r.changed,r.missing,num(r.held)],false,r.code===52);
    for(const t of s.series)row([date(t.through),[money(t.net),t.net],[money(t.change),t.change],...["market","timing","impact","fees","funding","reserve"].map(k=>money(t[k],3))],true);
  }
  const renderers={budget,incident,guard,prospect};
  function render(){
    if(!data)return;
    document.querySelectorAll("[data-page]").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.page===view)));
    const caps={budget:[1000,2000,2500,3500,5000,7500,10000],incident:[1000,2500,5000,10000],guard:[2500,10000],prospect:[10000]};
    select("amount",caps[view].map(x=>[x,num(x,0)]),10000);
    const lag=[[180,"3 分钟"],[600,"10 分钟"]];
    if(view==="prospect")lag.unshift([0,"盘口"]);
    select("lag",lag,180);
    graph=null;
    for(const id of ["facts","cols","rows","fields","items","plot"])el(id).replaceChildren();
    el("filters").hidden=false;
    el("content").hidden=false;
    renderers[view]();
    draw();
    put("status","核验截至 "+date(data.through)+" 北京时间 · 历史研究与新行情分别统计");
  }
  async function reload(stamp){
    const id=++sequence;
    el("failure").hidden=true;
    el("export").hidden=true;
    el("content").hidden=true;
    el("filters").hidden=true;
    put("status","正在核对记录…");
    try{
      const response=await fetch("/api/risk"+(stamp?"?through="+stamp:""),{cache:"no-store"});
      const body=await response.json();
      if(id!==sequence)return;
      if(!response.ok)throw new Error(body.detail||"读取失败");
      data=body;
      select("date",body.times.slice().reverse().map(t=>[t,date(t)]),body.through);
      el("date").value=body.through;
      el("export").href="/api/risk?download=1&through="+body.through;
      el("export").hidden=false;
      render();
    }catch(e){
      if(id!==sequence)return;
      data=null;
      put("failure",e.message);
      put("status","当前记录不可用");
      el("failure").hidden=false;
      el("content").hidden=true;
    }
  }
  document.querySelectorAll("[data-page]").forEach(btn=>btn.addEventListener("click",()=>{
    view=btn.dataset.page;
    el("evidence").open=view==="incident"||view==="prospect";
    render();
  }));
  el("filters").addEventListener("change",render);
  el("date").addEventListener("change",e=>reload(e.target.value));
  el("reload").addEventListener("click",()=>reload(null));
  window.addEventListener("resize",draw);
  reload(null);
})();
