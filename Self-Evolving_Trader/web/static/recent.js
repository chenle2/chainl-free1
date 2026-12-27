(() => {
  "use strict";
  const hours = el("recentHours");
  const order = el("recentOrder");
  const merge = el("recentJoin");
  const lead = el("recentLead");
  const summary = el("recentSummary");
  const notice = el("recentNotice");
  const table = el("recentRows");
  const download = el("recentExport");
  const local = tick => time(tick + 28800).slice(5, 16);
  const sign = number => (number > 0 ? "+" : "") + value(number);
  const label = group => Object.hasOwn(accountNames, group) ? accountNames[group] : group;
  let current = null;
  let generation = 0;

  function link() {
    if (location.hash !== "#recent") return;
    el("recent").open = true;
    el("recent").scrollIntoView({ block: "start" });
  }

  function append(tr, content) {
    const cell = document.createElement("td");
    cell.textContent = content;
    tr.append(cell);
    return cell;
  }

  function amount(tr, number, name) {
    const title = name ? name.replace(/USDT$/, "") + " " : "";
    const cell = append(tr, number == null ? "—" : title + sign(number));
    if (number) cell.className = number > 0 ? "pos" : "neg";
  }

  function account(cell, group) {
    const a = document.createElement("a");
    a.href = "?group=" + encodeURIComponent(group);
    a.textContent = label(group);
    if (a.textContent !== group) {
      const small = document.createElement("small");
      small.textContent = group;
      a.append(small);
    }
    cell.append(a);
  }

  function draw() {
    if (!current) return;
    const items = current.rows.filter(r => !merge.checked || r.group === r.same[0]);
    const key = order.value;
    items.sort((a, b) => {
      if (a[key] == null || b[key] == null) return Number(a[key] == null) - Number(b[key] == null);
      return key === "drawdown" ? a[key] - b[key] : b[key] - a[key];
    });
    const rows = document.createDocumentFragment();
    for (const r of items) {
      const tr = document.createElement("tr");
      const who = append(tr, "");
      for (const id of merge.checked ? r.same : [r.group]) account(who, id);
      amount(tr, r.rate);
      amount(tr, r.net);
      append(tr, value(r.drawdown, 2) + "%");
      amount(tr, r.last);
      append(tr, r.positions);
      append(tr, r.orders);
      append(tr, value(r.fees));
      append(tr, value(r.funding));
      amount(tr, r.leader ? r.positive : null, r.leader);
      amount(tr, r.laggard ? r.negative : null, r.laggard);
      append(tr, r.combined);
      append(tr, value(r.capital, 2));
      rows.append(tr);
    }
    table.replaceChildren(rows);
    table.closest("table").hidden = !items.length;
    table.closest(".wide").scrollTop = 0;
  }

  function show(data) {
    const top = data.rows[0];
    const prefix = data.hours + " 小时 · ";
    if (top) {
      const titles = top.same.map(label);
      const brief = titles[0] + (titles.length > 1 ? "等 " + titles.length + " 个账户" : "");
      lead.textContent = prefix + (top.rate <= 0 ? "无盈利账户 · " : "") + brief + " 每小时 " + sign(top.rate) + " USDT · 截至北京时间 " + local(data.through);
    } else {
      lead.textContent = prefix + "暂无覆盖完整时段的账户";
    }
    summary.textContent = "北京时间 " + local(data.first) + " 至 " + local(data.through) +
      "　·　纳入 " + data.rows.length + " / " + data.count + " 个账户　·　盈利 " + data.positive +
      " 个　·　合并后 " + data.unique + " 组";
    const hints = [];
    if (data.latest > data.through) hints.push("部分账户已更新至 " + local(data.latest) + "，当前排名使用所有已启动账户共同的截止时点。");
    const paired = data.rows.filter(r => r.combined).length;
    if (paired) hints.push(paired + " 个账户含相邻两小时的合计收益，缺少单小时估值时用“—”标示。");
    const gaps = new Map();
    for (const item of data.missing) {
      if (!gaps.has(item.reason)) gaps.set(item.reason, []);
      gaps.get(item.reason).push(item.group);
    }
    for (const [why, ids] of gaps) {
      hints.push(ids.length === data.count ? "所有账户均" + why + "，请缩短统计时段。" : ids.join("、") + " " + why + "，已排除。");
    }
    notice.textContent = hints.join(" ");
    download.href = "/api/recent.csv?hours=" + data.hours + "&revision=" + data.revision;
    download.hidden = false;
    draw();
  }

  function clear(message) {
    current = null;
    lead.textContent = message;
    summary.textContent = message;
    table.replaceChildren();
    table.closest("table").hidden = true;
    notice.textContent = "";
    download.hidden = true;
    download.removeAttribute("href");
  }

  async function refresh() {
    const request = ++generation;
    const selected = Number(hours.value);
    if (current && current.hours !== selected) clear("正在读取该时段的结算记录");
    try {
      const res = await fetch("/api/recent?hours=" + selected, { cache: "no-store" });
      if (request !== generation) return;
      if (res.status === 204) return clear("等待首个完整结算小时");
      if (!res.ok) throw Error();
      const data = await res.json();
      if (request !== generation) return;
      if (data.hours !== selected) throw Error();
      if (current && current.revision === data.revision) return;
      current = data;
      show(data);
    } catch {
      if (request !== generation) return;
      clear("暂时无法核对近期排名，稍后重新读取");
    }
  }

  hours.addEventListener("change", refresh);
  order.addEventListener("change", draw);
  merge.addEventListener("change", draw);
  window.addEventListener("hashchange", link);
  link();
  refresh();
  setInterval(refresh, 60000);
})();
