(() => {
  "use strict";
  const controls = ["Span", "Capital", "Phases", "Tier"].map(name => el("history" + name));
  const panel = el("history");
  let report = null;

  function link() {
    if (location.hash !== "#history" || panel.hidden) return;
    panel.open = true;
    panel.scrollIntoView({block: "start"});
  }

  function buildRow(row, actual) {
    const tr = document.createElement("tr");
    addCell(tr, row.name).className = "studyName";
    addNumber(tr, row.rate);
    addNumber(tr, row.official ? actual.get(row.id)?.rate ?? null : null);
    addCell(tr, row.invest ? "盈利复投" : "固定上限");
    addCell(tr, value(row.draw, 2) + "%");
    addCell(tr, value(row.tail, 2) + "%");
    addNumber(tr, row.day);
    addCell(tr, row.positive + " / " + row.count);
    addCell(tr, row.months);
    addNumber(tr, row.without_top);
    addNumber(tr, row.without_days);
    addCell(tr, value(row.exposure, 0));
    addCell(tr, value(row.cost, 3));
    addCell(tr, value(row.funding, 3));
    return tr;
  }

  function selected(rows, span, fixed, tier) {
    return rows.filter(row => {
      const window = row.scope ?? String(row.year) + (row.omit ? "-no-lab" : "");
      return window === span && row.tier === tier && (fixed ? !row.invest : row.official);
    }).sort((a, b) => b.rate - a.rate || a.id.localeCompare(b.id));
  }

  function display() {
    if (!report) return;
    const [span, capital, phases, tier] = controls.map(control => control.value);
    const fixed = capital === "fixed";
    const sample = report[phases];
    const annual = /^20/.test(span);
    const rows = selected(annual ? sample.years : sample.total, span, fixed, tier);
    if (rows.length !== (fixed ? 17 : 18)) throw new Error("策略数量不符");
    const active = forwardData && forwardData.trial === report.trial && forwardData.hours > 0;
    const actual = new Map(active ? forwardData.rows.map(r => [r.id, r]) : []);
    const contents = document.createDocumentFragment();
    for (const row of rows) contents.append(buildRow(row, actual));
    el("historyTable").replaceChildren(contents);
    el("historyTime").textContent = rows.length + " 种配置 · 每条路径 " + value(rows[0].hours, 0) + " 小时";
    const best = rows[0];
    const sign = best.rate > 0 ? "+" : "";
    el("historyContext").textContent = "历史每小时净收益最高为" + best.name + "，" + sign +
      value(best.rate, 3) + " USDT。平均最大回撤 " + value(best.draw, 2) + "%。";
    const cost = tier === "regular"
      ? "延迟为 0、60、180 秒。"
      : "延迟为 180、600 秒，手续费按 1.5 倍、滑点参数按 2 倍计算。";
    const periods = phases === "common"
      ? "所有配置按月初第 0 至第 5 小时分别启动。"
      : "按调仓间隔分别覆盖 6、12、24 或 48 个启动时点。";
    el("historyInfo").textContent = periods + cost +
      (fixed ? "固定本金上限时，两个岭回归空头合并为一行。" : "复投配置按可用净值调整仓位。");
    el("historyTerms").textContent = active
      ? "同起点模拟已结算 " + forwardData.hours + " 小时，截至北京时间 " +
        time(forwardData.through + 28800).slice(5, 16) + "。仅资金规则一致时展示对应模拟收益。"
      : "同起点模拟尚无可对照的完整小时。";
    for (const [id, table] of [["historyTotals", "total"], ["historyDetails", "years"]]) {
      const query = new URLSearchParams({phases, table, evidence: report.evidence});
      el(id).href = "/api/strategy-history.csv?" + query;
    }
  }

  function update() {
    try {
      display();
    } catch {
      el("historyContext").textContent = "历史对照未通过检查，请刷新页面。";
      el("historyTable").replaceChildren();
      el("historyTotals").removeAttribute("href");
      el("historyDetails").removeAttribute("href");
    }
  }

  async function openHistory() {
    try {
      const response = await fetch("/api/strategy-history", {cache: "no-store"});
      if (response.status === 204) return;
      if (!response.ok) throw new Error("历史对照请求失败");
      report = await response.json();
      display();
    } catch {
      el("historyContext").textContent = "暂时无法获取已核对的历史结果。";
    }
    panel.hidden = false;
    link();
  }

  controls.forEach(control => control.addEventListener("change", update));
  window.addEventListener("forward-updated", update);
  window.addEventListener("hashchange", link);
  openHistory();
})();
