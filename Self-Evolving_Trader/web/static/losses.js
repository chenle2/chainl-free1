"use strict";
(() => {
  const el = name => document.getElementById(name);
  const field = id => el(id).value;
  const clear = id => el(id).replaceChildren();
  function add(parent, tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    parent.appendChild(node);
    return node;
  }
  const signed = v => v > 0 ? "positive" : v < 0 ? "negative" : "";
  const numeric = (v, digits) => v == null ? "—" : (Math.abs(v) < 0.5 * Math.pow(10,-digits) ? 0 : Number(v)).toLocaleString("zh-CN", {maximumFractionDigits: digits});
  const cash = v => numeric(v, 4);
  const pct = v => v == null ? "—" : numeric(v * 100, 3) + "%";
  const stamp = value => new Date(value * 1000).toISOString().slice(0,16).replace("T", " ");
  const compact = value => stamp(value).slice(5);
  const text = (id, v) => { el(id).textContent = v; };
  const display = (id, v) => {
    text(id, cash(v));
    el(id).className = signed(v);
  };
  const direction = x => x === 1 ? "多头" : "空头";
  const types = ["部分减仓","平仓","换向","期末平仓"];
  const metrics = ["六小时涨跌","一日涨跌","七日涨跌","三日小时波动","一日未平仓量变化","大户持仓多空比","大户账户多空比","全体账户多空比","合约主动量差","现货主动量差","永续相对指数价差","溢价指数","过去一日资金费率","现货三日成交额相对周均","BTC 一日涨跌","合约上涨占比"];
  const limit = 25;
  let catalog, ledger, offset = 0, selected, version = 0;
  function choices(id, entries, fallback) {
    const previous = field(id);
    const nodes = entries.map(([val, caption]) => new Option(caption, String(val)));
    el(id).replaceChildren(...nodes);
    const values = nodes.map(node => node.value);
    el(id).value = values.includes(previous) ? previous : values.includes(String(fallback)) ? String(fallback) : values[0];
  }
  function match() {
    const group = field("cohort");
    const versions = Object.entries(catalog.versions).filter(([value]) => value.startsWith(group + "/"));
    const holding = group === "5" || group === "6";
    choices("strategy", versions, holding ? group + "/4" : group === "1" ? "1/2" : group + "/41");
    const classic = group === "1" || group === "2";
    text("accountScope", (group === "4" || group === "6" ? "跨年连续净值 · 每年沿用上年期末资金" : "每年年初重置资金") +
      (classic ? " · 每分钟同方向成交量上限 5%" : " · 每分钟同方向成交量上限 1% · 按近 168 小时可成交量安排退出"));
    let available = catalog.runs.filter(r => r[1] === field("strategy"));
    const dimensions = [
      ["year", r => String(r[2]) + (r[3] ? " · 递补" : ""), "2026", v => v],
      ["growth", r => r[6], 0, v => v ? "复投" : "固定上限"],
      ["phase", r => r[4], 0, v => v + " 小时"],
      ["lag", r => r[5], 180, v => v + " 秒"]
    ];
    for (const [id, get, initial, title] of dimensions) {
      const options = Array.from(new Set(available.map(get))).sort((a, b) => typeof a === "number" ? a - b : a.localeCompare(b));
      choices(id, options.map(value => [value, title(value)]), initial);
      available = available.filter(x => String(get(x)) === field(id));
    }
    if (available.length !== 1) throw Error("筛选后的账本数量异常");
    return available[0][0];
  }
  function detail(r, row) {
    if (selected) selected.removeAttribute("aria-selected");
    selected = row;
    selected.setAttribute("aria-selected", "true");
    text("selected", r.asset + " · " + direction(r.side));
    display("profit", r.net);
    text("stamp", stamp(r.opened) + " 至 " + stamp(r.closed) + " UTC");
    text("headline", r.cause >= 0 ? "最大亏损分项 · " + catalog.parts[r.cause] : types[r.kind]);
    clear("metadata");
    const facts = [
      ["平均入场参考价", numeric(r.entry,10)],
      ["退出参考价", numeric(r.exit,10)],
      [types[r.kind] + "数量", numeric(r.quantity,9)],
      ["价格损益", cash(r.gross)],
      ["整点最高浮盈率", pct(r.favourable)],
      ["整点最大浮亏率", pct(r.adverse)]
    ];
    for (const [name, value] of facts) {
      const block = add(el("metadata"), "div");
      add(block, "small", name);
      add(block, "span", value);
    }
    clear("chart");
    const maximum = Math.max(...r.effect.map(Math.abs), 1e-12);
    r.effect.forEach((value,i) => {
      const group = add(el("chart"), "div", undefined, "bar");
      add(group, "span", catalog.parts[i]);
      const track = add(group, "div", undefined, "track");
      const fill = add(track, "span", "", value >= 0 ? "gain" : "loss");
      fill.style.width = (50 * Math.abs(value) / maximum) + "%";
      add(group, "strong", cash(value), signed(value));
    });
    text("deadline", "指标截止 " + stamp(r.opened - 3600) + (r.opened === r.updated ? " UTC · 期间未加仓" : " 和 " + stamp(r.updated - 3600) + " UTC"));
    clear("state");
    metrics.forEach((label,i) => {
      const tr = add(el("state"), "tr");
      add(tr, "td", label);
      for (const source of [r.state, r.latest]) {
        const v = source[i];
        add(tr, "td", [5,6,7,13].includes(i) ? numeric(v,4) : pct(v));
      }
    });
  }
  function showDecision(event) {
    const main = event.history.find(row => row.horizon === "方向结束");
    text("eventFacts", event.asset + " " + direction(event.side) + " · 持仓方向分数 " + numeric(event.score,3) +
      " · 一日未平仓量变化 " + pct(event.growth) + " · 触发前持仓差额 " + cash(event.before) +
      " · 触发后持仓差额 " + cash(event.after) + " USDT");
    const order = ["1小时","3小时","6小时","12小时","24小时","方向结束","退出再调仓"];
    clear("eventRows");
    for (const row of [...event.history].sort((a,b) => order.indexOf(a.horizon) - order.indexOf(b.horizon))) {
      const tr = add(el("eventRows"),"tr",undefined,row===main ? "summary" : "");
      const suffix = ["方向结束","退出再调仓"].includes(row.horizon) ? " · " + row.hours + " 小时" : "";
      add(tr,"td",row.horizon + suffix);
      for (const v of [row.keep,row.reduce,row.control,row.delta,row.equal]) add(tr,"td",cash(v),signed(v));
      add(tr,"td",cash(row.exposure));
    }
    text("eventTerms","截至原方向结束，定向退出相对持有的净收益变化为 " + cash(main.delta) +
      " USDT，其中行情 " + cash(main.price) + "，执行 " + cash(main.execution) +
      "，资金费 " + cash(main.funding) + "，预计平仓成本变化 " + cash(main.reserve) + "。");
  }
  function comparison(data) {
    el("decisionStudy").hidden = !data.comparisons;
    if (!data.comparisons) return;
    const events = data.comparisons.filter(event =>
      (!field("symbol") || event.asset === field("symbol")) &&
      (!Number(field("side")) || event.side === Number(field("side"))) &&
      (!Number(field("month")) || new Date(event.time * 1000).getUTCMonth() + 1 === Number(field("month"))));
    const values = new Map(events.map(event => [event.time + "/" + event.asset, event]));
    text("eventScope","共 " + values.size + " 次信号，按信号月份、方向和合约筛选，包含盈利与亏损。");
    el("decisionBody").hidden = el("eventChoice").hidden = !values.size;
    if (!values.size) return;
    const entries = Array.from(values, ([key,event]) => [key,stamp(event.time)+" · "+event.asset+" · "+direction(event.side)]);
    choices("eventSelect", entries, entries[0][0]);
    const update = () => showDecision(values.get(field("eventSelect")));
    el("eventSelect").onchange = update;
    update();
  }
  function render(data) {
    el("stats").hidden = false;
    el("layout").hidden = false;
    el("detail").hidden = !data.records.length;
    el("export").hidden = !data.count;
    text("count", numeric(data.count,0) + " / " + numeric(data.total,0));
    display("gross",data.gross);
    display("net",data.net);
    text("flip",numeric(data.costFlips,0));
    choices("symbol", [["","全部"], ...data.symbols.map(v => [v,v])], "");
    comparison(data);
    text("range", data.count ? "第 " + (offset+1) + "–" + (offset+data.records.length) + " 条" : "");
    el("previous").disabled = offset === 0;
    el("next").disabled = offset + limit >= data.count;
    el("paging").hidden = !data.count;
    text("page", (offset/limit+1) + " / " + Math.ceil(data.count / limit));
    el("tablebox").scrollTop = 0;
    clear("rows");
    selected = null;
    data.records.forEach((r,i) => {
      const tr = add(el("rows"), "tr");
      const td = add(tr, "td");
      const button = add(td,"button",r.asset);
      button.setAttribute("aria-label",r.asset + " " + direction(r.side) + " " + stamp(r.closed));
      add(td,"span",direction(r.side) + " · " + types[r.kind]);
      add(tr,"td",compact(r.closed));
      add(tr,"td",cash(r.net),signed(r.net));
      add(tr,"td",r.cause >= 0 ? catalog.parts[r.cause] : "—");
      tr.addEventListener("click",() => {
        detail(r,tr);
        if (matchMedia("(max-width:1120px)").matches) el("detail").scrollIntoView({block:"start"});
      });
      if (i===0) detail(r,tr);
    });
    if(!data.records.length) add(add(el("rows"),"tr"),"td","没有符合条件的记录").colSpan=4;
    text("message", "金额单位为 USDT · 月份按退出时间筛选 · 减仓按每次实际成交数量计入");
  }
  async function json(url) {
    const response = await fetch(url, {cache:"no-store"});
    const payload = await response.json();
    if (!response.ok) throw Error(payload.detail || "账本不可用");
    return payload;
  }
  function problem(e) {
    el("message").className = "error";
    text("message", e.message);
    for (const item of ["stats","layout","export","decisionStudy"]) el(item).hidden = true;
  }
  async function change() {
    const id = ++version;
    try {
      const active = match();
      if (active !== ledger) {
        ledger = active;
        el("symbol").value = "";
      }
      el("message").className = "";
      text("message","正在核对成交和损益…");
      el("export").hidden = true;
      el("decisionStudy").hidden = true;
      const url = new URL("/api/losses/" + ledger,location.origin);
      for (const key of ["side","cause","symbol","month","outcome"]) url.searchParams.set(key,field(key));
      el("export").href = url.toString() + "&download=true";
      url.searchParams.set("limit",limit);
      url.searchParams.set("offset",offset);
      const data = await json(url);
      if (id===version) render(data);
    } catch (error) {
      if (id===version) problem(error);
    }
  }
  async function start() {
    catalog = await json("/api/losses");
    const labels = [["6","连续资金 · 持仓复查"],["5","按年重置 · 持仓复查"],["4","连续资金 · 流动性退出"],["3","按年重置 · 流动性退出"],["1","早期候选 · 按年重置"],["2","原始策略 · 按年重置"]];
    const available = labels.filter(([group]) => Object.keys(catalog.versions).some(name => name.startsWith(group + "/")));
    choices("cohort", available, "6");
    for (let i=1;i<=12;i++) el("month").add(new Option(i+" 月",i));
    catalog.parts.forEach((caption,i) => el("cause").add(new Option(caption,i)));
    el("filters").disabled = false;
    el("filters").addEventListener("change", () => {
      offset=0;
      el("cause").disabled = field("outcome")==="profits";
      if(el("cause").disabled) el("cause").value = "-1";
      change();
    });
    el("next").addEventListener("click", () => {offset+=limit;change()});
    el("previous").addEventListener("click", () => {offset=Math.max(0,offset-limit);change()});
    await change();
  }
  start().catch(problem);
})();
