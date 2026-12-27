(() => {
  "use strict";
  const pane = el("attribution");
  const clock = el("diagnosisWhen");
  const choice = el("diagnosisAccount");
  const message = el("diagnosisNotice");
  const local = stamp => time(stamp + 28800).slice(5, 16);
  const timeLabel = t => local(t) + " 至 " + local(t + 3600).slice(6);
  const terms = ["pnl", "direction", "selection", "size", "spread", "fee", "funding", "reserve"];
  let last = null;
  let fetching = false;

  function openLinked() {
    if (location.hash !== "#attribution" || pane.hidden) return;
    pane.open = true;
    pane.scrollIntoView({block: "start"});
  }

  function explanation(row) {
    const lines = document.createDocumentFragment();
    function pair(name, text) {
      if (!text) return;
      const term = document.createElement("dt");
      term.textContent = name;
      const detail = document.createElement("dd");
      detail.textContent = text;
      lines.append(term, detail);
    }
    const day = time(row.issued / 1000 + 28800).slice(5, 19);
    el("diagnosisName").textContent = row.name + " · " + row.market;
    el("diagnosisStage").textContent = row.status + " · 第 " + row.versions + " 版";
    pair("事前建议", day + " 北京时间记录，" + row.choice + (row.focus.length ? "，关注 " + row.focus.join("、") : ""));
    pair("交易依据", row.argument);
    pair("相反证据", row.opposition);
    pair("失效条件", row.invalidate);
    pair("建议修订", row.revision);
    pair("实际执行", row.action + "。已结算净收益 " + value(row.pnl) + " USDT。");
    if (row.pnl < 0) pair("亏损假设", row.reason);
    pair("方向复核", row.grade);
    pair("经验记录", row.lesson);
    el("diagnosisExplanation").replaceChildren(lines);
    const options = document.createDocumentFragment();
    for (const horizon of [1, 6]) {
      for (const item of row.comparisons[horizon] || []) {
        const tr = document.createElement("tr");
        addCell(tr, horizon + " 小时");
        addCell(tr, item.action);
        addNumber(tr, item.net);
        addNumber(tr, item.change);
        addCell(tr, item.orders);
        options.append(tr);
      }
    }
    el("diagnosisOptions").replaceChildren(options);
  }

  function selectAccount(key) {
    choice.value = key;
    for (const button of pane.querySelectorAll("button[data-account]")) {
      const on = key === button.dataset.account;
      button.setAttribute("aria-pressed", String(on));
      button.closest("tr").classList.toggle("chosen", on);
    }
    const start = clock.value === "latest" ? last.through - 3600 : Number(clock.value);
    const selected = last.rows.find(r => r.account === key && r.start === start);
    if (selected) explanation(selected);
  }

  function draw() {
    if (!last) return;
    const start = clock.value === "latest" ? last.through - 3600 : Number(clock.value);
    const sample = last.rows.filter(r => r.start === start).sort((a, b) => b.pnl - a.pnl || a.account.localeCompare(b.account));
    if (!sample.length) return;
    const collection = document.createDocumentFragment();
    const ids = [];
    for (const item of sample) {
      const line = document.createElement("tr");
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = item.name;
      button.dataset.account = item.account;
      button.addEventListener("click", () => selectAccount(item.account));
      addCell(line, "").append(button);
      for (const key of terms) addNumber(line, item[key]);
      addCell(line, item.worst ? item.worst.replace(/USDT$/, "") : "—");
      addNumber(line, item.worst ? item.loss : null);
      collection.append(line);
      ids.push(new Option(item.name, item.account));
    }
    const previous = choice.value;
    choice.replaceChildren(...ids);
    el("diagnosisRows").replaceChildren(collection);
    selectAccount(sample.some(r => r.account === previous) ? previous : sample[0].account);
    const positive = sample.filter(r => r.pnl > 0).length;
    const weakest = sample[sample.length - 1];
    el("diagnosisStatement").textContent = "北京时间 " + timeLabel(start) + "，" + positive + " / " + sample.length +
      " 个账户盈利。最高为" + sample[0].name + "，" + value(sample[0].pnl) + " USDT。最低为" +
      weakest.name + "，" + value(weakest.pnl) + " USDT。";
  }

  async function refresh() {
    if (fetching) return;
    fetching = true;
    try {
      const response = await fetch("/api/forward-diagnosis", {cache: "no-store"});
      if (response.status === 204) return;
      if (!response.ok) throw new Error();
      const data = await response.json();
      if (!data.rows.length || data.hours < 1 || data.through - data.first !== data.hours * 3600) throw new Error();
      if (forwardData && data.trial !== forwardData.trial) throw new Error();
      if (last && data.through < last.through) throw new Error();
      if (!last || last.through !== data.through) {
        const initial = !last;
        const focus = clock.value;
        last = data;
        const hours = [new Option("最新已结算小时", "latest")];
        for (let t = data.through - 3600; t >= data.first; t -= 3600) hours.push(new Option(timeLabel(t), t));
        clock.replaceChildren(...hours);
        if (focus && hours.some(o => o.value === focus)) clock.value = focus;
        for (const [id, file] of [["diagnosisEffects", "effects"], ["diagnosisReviews", "reviews"]]) {
          el(id).href = "/api/forward-diagnosis/" + file + ".csv?through=" + data.through;
        }
        el("diagnosisAsOf").textContent = data.hours + " 小时 · 复盘至北京时间 " + local(data.through);
        draw();
        pane.hidden = false;
        if (initial) openLinked();
      }
      message.textContent = forwardData?.through > last.through ? "最新时段正在复核，表中保留上次已核验结果。" : "";
    } catch {
      message.textContent = "无法更新复盘，请核对数据服务。";
    } finally {
      fetching = false;
    }
  }
  clock.addEventListener("change", draw);
  choice.addEventListener("change", () => selectAccount(choice.value));
  window.addEventListener("hashchange", openLinked);
  window.addEventListener("forward-updated", refresh);
  refresh();
  setInterval(refresh, 60000);
})();
