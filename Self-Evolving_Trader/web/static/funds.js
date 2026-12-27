(() => {
  "use strict";
  const section = el("funds");
  const tier = el("fundsTier");
  const capital = el("fundsCapital");
  const local = date => time(date + 28800).slice(5, 16);
  const percent = number => number == null ? "—" : value(number, 2) + "%";
  const names = {"regime-half":"反弹时选币变化减半", "relative-ratio-buffer":"持仓差异优先保留原仓"};
  const parts = {fundsFull:"history",fundsEarly:"early",fundsLive:"simulation",fundsCoverage:"coverage"};
  let current = null;
  let waiting = false;
  let jumped = false;

  function openLinked() {
    if (location.hash !== "#funds" || !current || jumped) return;
    section.open = true;
    section.scrollIntoView({block:"start"});
    jumped = true;
  }

  function drawTable(id, records, cells) {
    const lines = document.createDocumentFragment();
    for (const row of records) {
      const tr = document.createElement("tr");
      tr.insertCell().textContent = names[row.id];
      tr.cells[0].className = "fundsName";
      for (const item of cells(row)) {
        const td = tr.insertCell();
        if (typeof item === "string") {
          td.textContent = item;
        } else if (item == null) {
          td.textContent = "—";
          td.className = "na";
        } else {
          td.textContent = (item > 0 ? "+" : "") + value(item);
          td.className = item < 0 ? "neg" : item > 0 ? "pos" : "na";
        }
      }
      lines.append(tr);
    }
    el(id).replaceChildren(lines);
  }

  function bySize(a,b) {
    return a.limit - b.limit || a.id.localeCompare(b.id);
  }

  function historical() {
    if (!current) return;
    const low = capital.value === "smaller";
    const pressure = tier.value === "pressure";
    const list = current.history.filter(r => r.tier === tier.value && r.initial === (low ? r.limit : current.initial));
    const fees = pressure ? "延迟 180 或 600 秒，手续费为常规的 1.5 倍，滑点参数为 2 倍" : "常规成本，延迟 0、60 或 180 秒";
    const sample = low ? "各档账户的本金等于本档上限" : "账户本金均为 10,000 USDT，未使用资金保留现金";
    el("fundsContext").textContent = sample + "。" + fees + "。每小时净收益取各路径平均值，风险指标逐列取最差值。小额受限比例按未达到最低数量或金额的目标笔数计算。";
    drawTable("fundsRows", list.sort(bySize), r => [
      value(r.initial,0),value(r.limit,0),r.rate,r.worst,percent(r.draw),r.day,r.month,value(r.below / 24,1),percent(r.blocked),r.early
    ]);
  }

  function display(data) {
    const clock = local(data.first) + " 至 " + local(data.through) + "，已结算 " + data.period + " 小时";
    el("fundsLead").textContent = "2 项策略 · 3 档模拟仓位 · " + clock;
    el("fundsPeriod").textContent = clock;
    el("fundsNotice").textContent = data.period ? "" : "已完成首笔模拟建仓。净收益、回撤与合计成本在首小时结算后显示。";
    for (const [id, name] of Object.entries(parts)) {
      el(id).href = "/api/funds/" + name + ".csv?through=" + data.through;
      el(id).hidden = false;
    }
    drawTable("fundsLiveRows",data.rows.slice().sort(bySize),r => [
      value(r.limit,0),value(r.gross,2),value(r.direction,2),r.net,r.rate,percent(r.draw),value(r.expenses),String(r.trades)
    ]);
    historical();
    section.hidden = false;
    openLinked();
  }

  async function refresh() {
    if (waiting) return;
    waiting = true;
    try {
      const response = await fetch("/api/funds",{cache:"no-store"});
      if (response.status === 204 && !current) return;
      if (response.status !== 200) throw Error();
      current = await response.json();
      display(current);
    } catch {
      el("fundsNotice").textContent = current ? "新数据暂未通过核对，当前数据截至 " + local(current.through) + "。" : "资金对照暂时无法读取。";
      for (const id of Object.keys(parts)) el(id).hidden = true;
      section.hidden = false;
    } finally {
      waiting = false;
    }
  }
  capital.addEventListener("change",historical);
  tier.addEventListener("change",historical);
  window.addEventListener("hashchange",()=>{jumped=false;openLinked();});
  refresh();
  setInterval(refresh,60000);
})();
