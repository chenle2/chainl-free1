"use strict";
(() => {
  const el = id => document.getElementById(id);
  const write = (id, value) => {el(id).textContent=value;};
  const number = (v, places=4) => Number(v).toLocaleString("zh-CN",{maximumFractionDigits:places});
  const money = v => number(v);
  const signed = v => (v>0?"+":"") + money(v);
  const percent = v => number(v,2)+"%";
  const tone = v => v>1e-8 ? "positive" : v< -1e-8 ? "negative" : "";
  const date = ts => new Date((ts+28800)*1000).toISOString().slice(0,16).replace("T"," ");
  const capital = () => Number(el("capital").value);
  const visible = (id,yes) => {el(id).hidden=!yes;};
  let data, sequence=0, view="past", chosen=null;
  const element=(p, tag, text, cls)=>{
    const node=document.createElement(tag);
    if (text!==undefined) node.textContent=text;
    if(cls) node.className=cls;
    p.appendChild(node);
    return node;
  };
  function options(id,items,fallback){
    const field=el(id);
    const original=field.value;
    field.replaceChildren(...items.map(([val,text])=>new Option(text,String(val))));
    const values=Array.from(field.options,o=>o.value);
    field.value=values.includes(original)?original:values.includes(String(fallback))?String(fallback):values[0];
  }
  function fact(label,value,info,cls){
    const row=element(el("facts"),"div");
    element(row,"span",label,"note");
    element(row,"strong",value,cls);
    if(info)element(row,"small",info);
  }
  function headers(fields){
    const h=element(el("head"),"tr");
    for(const name of fields)element(h,"th",name).scope="col";
  }
  function numeric(tr,x,format=money,paint=false){
    return element(tr,"td",format(x),paint?tone(x):"");
  }
  function bar(tr,v,max){
    const td=numeric(tr,v,money,true);
    td.classList.add("em");
    const track=element(td,"div",undefined,"track");
    const fill=element(track,"span");
    fill.style.width=100*Math.abs(v)/Math.max(1e-12,max)+"%";
    if(v<0)fill.style.background="var(--bad)";
  }
  function heading(title,status,units,message){
    write("title",title);write("status",status);write("units",units);write("notice",message);
    for(const id of ["facts","body","head","extra"])el(id).replaceChildren();
    visible("extra",false);
  }
  function choose(r,tr){
    chosen=r.code;
    for(const other of el("body").children){
      other.classList.toggle("selected",tr===other);
      other.querySelector("button").setAttribute("aria-pressed",String(tr===other));
    }
    const frame=el("extra");
    frame.replaceChildren();
    visible("extra",true);
    element(frame,"h3",r.label+" · "+r.paths.length+" 条配对路径");
    element(frame,"p",r.method);
    const table=element(element(frame,"div",undefined,"table"),"table");
    const h=element(element(table,"thead"),"tr");
    for(const name of ["起点偏移","延迟","每小时净收益","平均名义持仓","最大回撤","最差滚动一小时"])element(h,"th",name);
    const body=element(table,"tbody");
    for(const path of r.paths){
      const row=element(body,"tr");
      element(row,"td",path.phase+" 小时");
      element(row,"td",path.delay+" 秒");
      numeric(row,path.rate,money,true);
      numeric(row,path.exposure,v=>number(v,0));
      numeric(row,path.draw,percent);
      numeric(row,path.hour,percent,true);
    }
  }
  function past(){
    const period=el("period").value;
    const rows=data.histories.filter(x=>x.period===period&&x.wealth===capital()).sort((a,b)=>b.rate-a.rate);
    if(!rows.length)throw Error("这个时段没有匹配的账户");
    const first=rows[0];
    const smallest=rows.reduce((a,b)=>a.draw<=b.draw?a:b);
    const base=rows.find(x=>x.code===9);
    heading("历史净收益与极端损失",el("period").selectedOptions[0].textContent+" · 每条路径 "+number(first.hours,0)+" 小时","USDT / 小时","每组独立运行，净收益取各路径均值。选择策略可核对每个起点和成交延迟。");
    fact("每小时净收益最高",money(first.rate),first.label,tone(first.rate));
    fact("相对基础轮换",signed(first.rate-base.rate),"同一资金处理方式",tone(first.rate-base.rate));
    fact("最小的最大回撤",percent(smallest.draw),smallest.label);
    headers(["策略","每小时净收益","相对基础","分钟最大回撤","最差日","最差滚动一小时"]);
    let current;
    const maximum=Math.max(...rows.map(x=>Math.abs(x.rate)));
    for(const r of rows){
      const tr=element(el("body"),"tr");
      const select=element(element(tr,"td"),"button",r.label);
      select.type="button";
      select.addEventListener("click",()=>choose(r,tr));
      bar(tr,r.rate,maximum);
      numeric(tr,r.rate-base.rate,signed,true);
      numeric(tr,r.draw,percent);
      numeric(tr,r.day,percent,true);
      numeric(tr,r.worst,percent,true);
      if(r.code===(chosen??first.code)) current=[r,tr];
    }
    if(current) choose(...current);
  }
  function source(){
    const rows=data.ledger.filter(x=>x.wealth===capital()).sort((a,b)=>b.gap-a.gap);
    const name=k=>data.histories.find(z=>z.code===k).label;
    heading("当月交易与此前本金的贡献","四年连续资金 · 48 个月 · 与基础轮换比较","差额单位为 USDT / 小时","每个月都用两种方案各自的实际月初本金分别回放两套规则。在同额本金下比较交易规则，在同种规则下比较本金，分别取两次差额的平均值。月份改善按当月同额比较计算。");
    const best=rows[0];
    fact("总增量最高",signed(best.gap),name(best.code),tone(best.gap));
    fact("当月交易规则",signed(best.behavior),"相同本金下的差额",tone(best.behavior));
    fact("前期累计本金",signed(best.prior),"相同规则下的差额",tone(best.prior));
    headers(["策略","总增量","当月交易贡献","前期本金贡献","改善月份"]);
    for(const r of rows){
      const tr=element(el("body"),"tr");
      element(tr,"td",name(r.code));
      for(const v of [r.gap,r.behavior,r.prior])numeric(tr,v,signed,true);
      element(tr,"td",r.months+" / 48");
    }
  }
  function now(){
    const cohort=data.simulations.find(x=>x.id===el("test").value);
    const hours=(cohort.through-cohort.start)/3600;
    const span=date(cohort.start)+" 至 "+date(cohort.through)+" · 北京时间 · "+hours+" 小时";
    const delays=[...new Set(cohort.records.map(r=>r.delay))];
    options("delay",delays.map(x=>[x,x+" 秒"]),180);
    visible("delayControl",delays.length>1);
    const rows=cohort.records.filter(x=>x.wealth===capital()&&x.delay===Number(el("delay").value)).sort((a,b)=>b.rate-a.rate);
    const diff=cohort.id==="ratio-paper";
    const hint=diff?"增量相对同一方案不调权的账户计算。成交变化按实际成交量不同的合约次数统计。":"净额取同一组不同启动相位的平均值。相位尚未进入时，保留现金的结果计入平均。";
    heading(cohort.title+" · "+cohort.execution,span,delays.length===1?"成交延迟 "+delays[0]+" 秒 · USDT":"USDT",hint);
    if(!rows.length){
      write("notice","计划已登记，首个完整模拟小时截至北京时间 "+date(cohort.start+3600)+"。");
      return;
    }
    const top=rows[0];
    fact("组内最高净收益",signed(top.net),top.name,tone(top.net));
    fact("对应每小时净收益",signed(top.rate),top.phases+" 个启动相位",tone(top.rate));
    fact("观察进度",hours+" / "+(cohort.finish-cohort.start)/3600+" 小时",cohort.through===cohort.finish?"已到期":"计入已结束的完整小时");
    headers(["方案","每小时净收益","累计净收益",...(diff?["相对不调权"]:[]),"最低相位净额","最高相位净额",cohort.counter]);
    const maximum=Math.max(...rows.map(x=>Math.abs(x.rate)));
    for(const row of rows){
      const tr=element(el("body"),"tr");
      element(tr,"td",row.name);
      bar(tr,row.rate,maximum);
      numeric(tr,row.net,signed,true);
      if(diff)numeric(tr,row.difference,signed,true);
      numeric(tr,row.minimum,signed,true);
      numeric(tr,row.maximum,signed,true);
      numeric(tr,row.activity);
    }
  }
  function render(){
    if(!data)return;
    for(const button of document.querySelectorAll("[data-view]"))button.setAttribute("aria-pressed",String(button.dataset.view===view));
    visible("historyControl",view==="past");
    visible("testControl",view==="now");
    visible("delayControl",false);
    if(view==="now")now();
    else if(view==="source")source();
    else past();
    const c=data.checks;
    write("quality","历史多重检验覆盖 "+number(c.total,0)+" 条不同日收益差序列。分别按 7、28、90 日区块在同一年内重复抽样 "+number(c.draws,0)+" 次，三种联合校正下界都高于零的序列有 "+c.valid+" 条。历史结果用于候选筛选。");
  }
  async function reload(active){
    const id=++sequence;
    visible("failure",false);
    write("status","正在核对研究记录…");
    try{
      const url=new URL("/api/validation",location.origin);
      if(active)url.searchParams.set("through",active);
      const response=await fetch(url,{cache:"no-store"});
      const result=await response.json();
      if(id!==sequence)return;
      if(!response.ok)throw Error(result.detail||"读取失败");
      data=result;
      options("stamp",data.times.map(v=>[v,date(v)]),data.through);
      el("stamp").value=String(data.through);
      options("test",data.simulations.map(g=>[g.id,g.title]),data.simulations[0].id);
      el("export").href="/api/validation?through="+data.through+"&download=true";
      render();
      for(const node of ["content","controls","export"])visible(node,true);
    }catch(error){
      if(id!==sequence)return;
      write("failure",error.message);write("status","");
      visible("failure",true);
      for(const node of ["content","controls","export"])visible(node,false);
    }
  }
  el("stamp").addEventListener("change",()=>reload(el("stamp").value));
  el("reload").addEventListener("click",()=>reload(null));
  el("controls").addEventListener("change",()=>{chosen=null;render();});
  for(const button of document.querySelectorAll("[data-view]"))button.addEventListener("click",()=>{view=button.dataset.view;render();});
  reload(null);
})();
