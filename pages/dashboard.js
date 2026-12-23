"use strict";

const byId = (id) => document.getElementById(id);
const groups = JSON.parse(byId("archive").textContent);
const numeric = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 3 });
const percent = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 1 });
const metrics = {
  p50_latency_ms: { name: "P50 延迟", unit: "ms" },
  avg_latency_ms: { name: "平均延迟", unit: "ms" },
  p90_latency_ms: { name: "P90 延迟", unit: "ms" },
  p95_latency_ms: { name: "P95 延迟", unit: "ms" },
  throughput_rps: { name: "吞吐量", unit: "req/s" },
  working_set_mib: { name: "工作集内存", unit: "MiB" },
  performance_rate: { name: "性能通过率", unit: "%", counts: "performance_counts" },
  accuracy_rate: { name: "精度通过率", unit: "%", counts: "accuracy_counts" },
};
const backendNames = { ort_default: "ORT Default", epc_tile: "EPC Tile", epc_mlir: "EPC MLIR" };
const state = { group: 0, suite: "performance", embed: false, section: "" };
const latest = (group) => group.runs[group.runs.length - 1];
const groupName = (group) => group.target.toUpperCase() + " / " + (backendNames[group.backend] || group.backend);
const groupSlug = (group) => group.target + "/" + group.backend + "/" + group.os;
const groupShortSlug = (group) => group.target + "/" + group.backend;
const utc = (run) => run.run_date.replace("T", " ").slice(0, 19);
const shortCommit = (run) => run.ep_commit.slice(0, 10);
const caseLabel = (row) => [row.model_id, row.config_id].filter(Boolean).join(" / ");
const total = (counts) => Object.values(counts).reduce((sum, value) => sum + value, 0);
const bad = (counts) => counts ? (counts.FAIL || 0) + (counts.ERROR || 0) : 0;
const number = (value) => value == null ? "—" : numeric.format(value);
const change = (value) => (value > 0 ? "+" : "") + numeric.format(value) + "%";

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function options(select, choices, preferred) {
  select.replaceChildren(...choices.map(([value, text]) => new Option(text, value)));
  if (choices.some(([value]) => String(value) === String(preferred))) select.value = preferred;
}

function passCount(counts) {
  return counts ? (counts.PASS || 0) + " / " + total(counts) : "未记录";
}

function aggregate(field) {
  const result = {};
  for (const group of groups) {
    for (const [status, count] of Object.entries(latest(group)[field] || {})) {
      result[status] = (result[status] || 0) + count;
    }
  }
  return result;
}

function stat(label, value, suffix, note) {
  const box = element("div", null, "stat");
  const amount = element("strong", value);
  if (suffix) amount.append(element("small", " / " + suffix));
  box.append(element("span", label), amount, element("p", note));
  return box;
}

function parseParams() {
  const raw = new URLSearchParams(window.location.search || "");
  const get = (key) => (raw.get(key) || "").trim();
  const embedRaw = get("embed").toLowerCase();
  const suiteRaw = (get("suite") || get("tab")).toLowerCase();
  const sectionRaw = get("section").toLowerCase();
  return {
    group: get("group"),
    suite: suiteRaw === "accuracy" ? "accuracy" : suiteRaw === "performance" ? "performance" : "",
    status: get("status").toUpperCase(),
    query: get("q"),
    metric: get("metric"),
    caseKey: get("case"),
    embed: embedRaw === "1" || embedRaw === "true",
    section: ["overview", "trends", "records"].includes(sectionRaw) ? sectionRaw : "",
  };
}

function resolveGroupIndex(param, fallback) {
  if (!param) return fallback;
  const needle = param.trim().toLowerCase();
  const byRecency = (a, b) =>
    Date.parse(latest(b.group).run_date) - Date.parse(latest(a.group).run_date) ||
    latest(b.group).performance.length - latest(a.group).performance.length;
  const indexed = groups.map((group, index) => ({ group, index }));
  for (const matcher of [
    ({ group }) => groupSlug(group).toLowerCase() === needle,
    ({ group }) => groupShortSlug(group).toLowerCase() === needle,
    ({ group }) => group.target.toLowerCase() === needle,
  ]) {
    const matches = indexed.filter(matcher).sort(byRecency);
    if (matches.length) return matches[0].index;
  }
  return fallback;
}

function buildStateQuery({ includeEmbed = false } = {}) {
  const params = new URLSearchParams();
  if (groups[state.group]) {
    const group = groups[state.group];
    const sameShort = groups.filter((g) => groupShortSlug(g) === groupShortSlug(group)).length > 1;
    params.set("group", sameShort ? groupSlug(group) : groupShortSlug(group));
  }
  if (state.suite !== "performance") params.set("suite", state.suite);
  const status = byId("status").value;
  if (status) params.set("status", status);
  const query = byId("query").value.trim();
  if (query) params.set("q", query);
  const metric = byId("metric").value;
  if (metric && metric !== "p50_latency_ms") params.set("metric", metric);
  if (includeEmbed) {
    if (state.embed) params.set("embed", "1");
    if (state.section) params.set("section", state.section);
  }
  return params.toString();
}

function updateExternalLinks(syncAddressBar = false) {
  const openFull = byId("open-full");
  if (state.embed && openFull) {
    const qs = buildStateQuery({ includeEmbed: false });
    const base = window.location.href.split(/[?#]/)[0];
    const hash = state.section === "trends" ? "#trends" : state.section === "records" ? "#records" : "";
    openFull.href = base + (qs ? "?" + qs : "") + hash;
  }
  if (syncAddressBar && (window.location.protocol === "http:" || window.location.protocol === "https:")) {
    try {
      const qs = buildStateQuery({ includeEmbed: true });
      const url = window.location.pathname + (qs ? "?" + qs : "") + window.location.hash;
      window.history.replaceState(null, "", url);
    } catch (_) {
      // Ignore history restrictions in sandboxed iframes.
    }
  }
}

function applyLayoutMode(embed, section) {
  state.embed = embed;
  state.section = section;
  if (embed) {
    document.documentElement.classList.add("embed");
    const openFull = byId("open-full");
    if (openFull) openFull.hidden = false;
  }
  const overviewGrid = document.querySelector(".overview-grid");
  const sections = {
    overview: [byId("totals"), overviewGrid],
    trends: [byId("trends")],
    records: [byId("records")],
  };
  if (section && sections[section]) {
    for (const [name, nodes] of Object.entries(sections)) {
      const hide = name !== section;
      for (const node of nodes) {
        if (node) node.hidden = hide;
      }
    }
  }
  if (embed) {
    const first = Array.from(byId("dashboard").children).find((node) => !node.hidden);
    if (first) first.classList.add("embed-first");
  }
}

function renderOverview() {
  const perf = aggregate("performance_counts");
  const acc = aggregate("accuracy_counts");
  const measured = groups.filter((group) => latest(group).accuracy_counts !== null).length;
  const rate = (counts) => total(counts) ? percent.format((counts.PASS || 0) * 100 / total(counts)) + "%" : "—";
  byId("totals").replaceChildren(
    stat("性能通过", perf.PASS || 0, String(total(perf)), "通过率 " + rate(perf) + " · 含跳过用例"),
    stat("精度通过", measured ? acc.PASS || 0 : "—", measured ? String(total(acc)) : "", "通过率 " + rate(acc) + " · " + measured + "/" + groups.length + " 组有记录"),
    stat("性能异常", bad(perf), "", (perf.FAIL || 0) + " 失败 · " + (perf.ERROR || 0) + " 错误"),
    stat("精度异常", measured ? bad(acc) : "—", "", measured ? (acc.FAIL || 0) + " 失败 · " + (acc.ERROR || 0) + " 错误" : "暂无精度记录")
  );
  const digest = byId("digest-list");
  const item = (title, text) => {
    const line = element("li");
    line.append(element("strong", title + "　"), document.createTextNode(text));
    digest.append(line);
  };
  for (const [field, label] of [["performance_counts", "性能"], ["accuracy_counts", "精度"]]) {
    const ranked = groups.filter((g) => latest(g)[field]).sort((a, b) => bad(latest(b)[field]) - bad(latest(a)[field]));
    if (ranked.length && bad(latest(ranked[0])[field])) {
      const worst = ranked[0];
      item(label + "异常最多", groupName(worst) + "（" + worst.os + "）有 " + bad(latest(worst)[field]) + " 项失败或错误。");
    } else {
      item(label, ranked.length ? "有记录的分组均无失败或错误。" : "暂无归档。");
    }
  }
  const compared = groups.flatMap((group) => latest(group).performance
    .filter((row) => row.p50_delta_pct != null).map((row) => ({ group, row })))
    .sort((a, b) => b.row.p50_delta_pct - a.row.p50_delta_pct);
  if (!compared.length) {
    item("P50 变化", groups.every((g) => g.runs.length === 1) ? "各分组当前只有首轮跑分，正在建立基线。" : "相邻两轮暂无可比的 P50 用例。");
  } else {
    const describe = ({ group, row }) => groupName(group) + " · " + caseLabel(row) + "（" + change(row.p50_delta_pct) + "）。";
    if (compared[0].row.p50_delta_pct > 0) item("P50 上升最多", describe(compared[0]));
    const best = compared[compared.length - 1];
    if (best.row.p50_delta_pct < 0) item("P50 下降最多", describe(best));
    if (best.row.p50_delta_pct === 0 && compared[0].row.p50_delta_pct === 0) item("P50 变化", compared.length + " 个可比用例均持平。");
  }
}

function renderLatest() {
  byId("latest-rows").replaceChildren(...groups.map((group, index) => {
    const run = latest(group);
    const tr = element("tr", null, index === state.group ? "selected" : "");
    const pick = element("button", groupName(group), "group-link");
    pick.type = "button";
    pick.setAttribute("aria-pressed", String(index === state.group));
    pick.setAttribute("aria-controls", "trends records");
    pick.onclick = () => {
      selectGroup(index);
      updateExternalLinks(true);
      const target = !byId("trends").hidden ? byId("trends") : byId("records");
      if (target && !target.hidden) target.scrollIntoView();
    };
    const groupCell = element("td");
    groupCell.append(pick, element("span", group.os, "sub"));
    const commit = element("td", shortCommit(run));
    commit.title = run.ep_commit;
    commit.append(element("span", utc(run), "sub"));
    tr.append(groupCell, commit, element("td", passCount(run.performance_counts), "num"),
      element("td", passCount(run.accuracy_counts), "num"));
    return tr;
  }));
}

function selectGroup(index, initial = {}) {
  state.group = index;
  byId("group").value = String(index);
  const recordGroup = byId("record-group");
  if (recordGroup) recordGroup.value = String(index);
  const group = groups[index];
  const cases = new Map();
  for (const run of group.runs) {
    for (const row of run.performance) cases.set(row.case_key, caseLabel(row));
  }
  const choices = Array.from(cases).sort((a, b) => a[1].localeCompare(b[1]));
  let preferredCase = latest(group).performance.find((row) => row.status === "PASS" && row.p50_latency_ms != null)?.case_key;
  if (initial.caseKey) {
    const exact = choices.find(([key]) => key === initial.caseKey);
    const fuzzy = !exact && choices.find(([key, label]) =>
      key.toLowerCase().includes(initial.caseKey.toLowerCase()) ||
      label.toLowerCase().includes(initial.caseKey.toLowerCase()));
    if (exact) preferredCase = exact[0];
    else if (fuzzy) preferredCase = fuzzy[0];
  }
  options(byId("case"), choices, preferredCase);
  options(byId("record"), group.runs.map((run, i) => [i, utc(run) + " · " + shortCommit(run)]).reverse(), group.runs.length - 1);
  byId("run-count").textContent = group.runs.length + " 次归档";
  renderLatest();
  renderTrend();
  selectRecord(initial.status);
}

function trendPoints() {
  const metric = byId("metric").value;
  const info = metrics[metric];
  return groups[state.group].runs.map((run) => {
    if (info.counts) {
      const counts = run[info.counts];
      const value = counts && total(counts) ? (counts.PASS || 0) * 100 / total(counts) : null;
      return { run, value, comparable: true, detail: passCount(counts) };
    }
    const row = run.performance.find((r) => r.case_key === byId("case").value);
    return { run, value: row?.status === "PASS" ? row[metric] : null, comparable: Boolean(row?.comparable), detail: "" };
  });
}

function svg(tag, attrs, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (text != null) node.textContent = text;
  return node;
}

function drawChart(points, info) {
  const chart = byId("chart");
  const width = Math.max(200, chart.getBoundingClientRect().width);
  const left = 59, right = width - 14, top = 15, bottom = 151;
  chart.setAttribute("viewBox", "0 0 " + width + " 190");
  chart.replaceChildren();
  const values = points.map((p) => p.value).filter((v) => v != null);
  if (!values.length) {
    chart.append(svg("text", { x: width / 2, y: 94, "text-anchor": "middle" }, "暂无有效测点"));
    return;
  }
  const min = values.reduce((a, b) => Math.min(a, b));
  const max = values.reduce((a, b) => Math.max(a, b));
  const padding = (max - min) * 0.15 || max * 0.15 || 1;
  const low = info.counts ? 0 : Math.max(0, min - padding);
  const high = info.counts ? 100 : max + padding;
  const x = (i) => points.length === 1 ? (left + right) / 2 : left + (right - left) * i / (points.length - 1);
  const y = (v) => bottom - (bottom - top) * (v - low) / (high - low);
  for (let i = 0; i <= 3; i++) {
    const value = low + (high - low) * i / 3;
    chart.append(svg("line", { x1: left, x2: right, y1: y(value), y2: y(value), class: "grid-line" }),
      svg("text", { x: left - 8, y: y(value) + 4, "text-anchor": "end" }, number(value)));
  }
  const path = [];
  const dots = [];
  points.forEach((point, i) => {
    if (point.value == null) return;
    const joins = i > 0 && points[i - 1].value != null && point.comparable;
    path.push((joins ? "L" : "M") + x(i) + "," + y(point.value));
    const dot = svg("circle", { cx: x(i), cy: y(point.value), r: 5 });
    dot.append(svg("title", {}, utc(point.run) + " UTC · " + shortCommit(point.run) + " · " + number(point.value) + " " + info.unit));
    dots.push(dot);
  });
  if (path.some((command) => command.startsWith("L"))) chart.append(svg("path", { d: path.join(" "), class: "series" }));
  chart.append(...dots);
  for (const i of new Set([0, points.length - 1])) {
    const anchor = points.length === 1 ? "middle" : i === 0 ? "start" : "end";
    chart.append(svg("text", { x: x(i), y: 177, "text-anchor": anchor }, points[i].run.run_date.slice(0, 10)));
  }
}

function renderTrend() {
  const info = metrics[byId("metric").value];
  byId("case-label").hidden = Boolean(info.counts);
  const points = trendPoints();
  const measured = points.filter((p) => p.value != null).length;
  const last = points[points.length - 1];
  byId("plot-title").textContent = info.name + "（" + info.unit + "）";
  byId("plot-value").textContent = last.value == null ? "本次无测点" : "本次 " + number(last.value) + " " + info.unit;
  const note = info.counts ? "分母为当次归档用例数，包含跳过项。" : "配置、模型、Bundle、板型、系统或频率变化时断线。";
  const count = measured === 1 ? "当前只有 1 个实测点。" : measured + " 个实测点。";
  byId("plot-note").textContent = count + "横轴按归档先后排列。" + note;
  drawChart(points, info);
  byId("point-rows").replaceChildren(...points.slice().reverse().map((point) => {
    const tr = element("tr");
    const value = point.value == null ? "未记录" : number(point.value) + " " + info.unit;
    tr.append(element("td", utc(point.run)), element("td", shortCommit(point.run)),
      element("td", value + (info.counts && point.value != null ? "（" + point.detail + "）" : ""), "num"));
    return tr;
  }));
}

function selectedRun() {
  return groups[state.group].runs[Number(byId("record").value)];
}

function selectRecord(preferredStatus) {
  const run = selectedRun();
  const board = run.board;
  byId("record-meta").textContent = [groupName(groups[state.group]), run.ep_ref, shortCommit(run)].filter(Boolean).join(" · ");
  const fields = [
    ["EP 提交", run.ep_commit], ["跑分时间（UTC）", utc(run)], ["归档目录", "results/" + run.record],
    ["设备", [board.host, board.model].filter(Boolean).join(" · ")],
    ["系统", [groups[state.group].os, board.os_distro, board.kernel].filter(Boolean).join(" · ")],
    ["GP 频率", board.gp_clock_mhz && board.gp_clock_mhz + " MHz"], ["AI 频率", board.ai_clock_mhz && board.ai_clock_mhz + " MHz"],
    ["用例 SHA-256", run.cases_sha256], ["模型清单 SHA-256", run.models_manifest_sha256], ...Object.entries(run.deps),
  ];
  byId("record-fields").replaceChildren(...fields.filter(([, value]) => value)
    .flatMap(([key, value]) => [element("dt", key), element("dd", value)]));
  const rows = run[state.suite] || [];
  const statuses = Array.from(new Set(rows.map((r) => r.status))).sort();
  options(byId("status"), [["", "全部状态"], ...statuses.map((s) => [s, s])],
    preferredStatus !== undefined ? preferredStatus : byId("status").value);
  byId("show-performance").setAttribute("aria-pressed", String(state.suite === "performance"));
  byId("show-accuracy").setAttribute("aria-pressed", String(state.suite === "accuracy"));
  renderDetails();
}

function statusCell(status) {
  const colors = { PASS: "pass", FAIL: "bad", ERROR: "bad", WARN: "warn" };
  return element("td", status || "—", "status " + (colors[status] || "muted"));
}

function renderDetails() {
  const perf = state.suite === "performance";
  const archived = selectedRun()[state.suite];
  const needle = byId("query").value.trim().toLowerCase();
  const status = byId("status").value;
  const rows = (archived || []).filter((row) => (!status || row.status === status) &&
    (!needle || [row.model_id, row.config_id, row.data_type, row.case_key].join(" ").toLowerCase().includes(needle)));
  const fields = Object.keys(metrics).filter((key) => !metrics[key].counts);
  const headers = ["模型 / 配置", "数据类型", "状态", ...(perf ?
    ["模型精度", ...fields.map((key) => metrics[key].name + " (" + metrics[key].unit + ")"), "较上次 P50"] : ["诊断信息"])];
  const head = element("tr");
  head.append(...headers.map((name, i) => element("th", name, perf && i >= 4 ? "num" : "")));
  byId("detail-head").replaceChildren(head);
  byId("row-count").textContent = archived == null ? "此归档未记录精度测试。" : "显示 " + rows.length + " / " + archived.length + " 条用例";
  byId("detail-rows").replaceChildren(...rows.map((row) => {
    const tr = element("tr");
    const model = element("td");
    if (perf && !byId("trends").hidden) {
      const pick = element("button", row.model_id, "case-link");
      pick.title = "查看此用例的历史趋势";
      pick.onclick = () => {
        byId("case").value = row.case_key;
        if (metrics[byId("metric").value].counts) byId("metric").value = "p50_latency_ms";
        renderTrend();
        byId("trends").scrollIntoView();
      };
      model.append(pick);
    } else model.textContent = row.model_id;
    model.append(element("span", row.config_id, "sub"));
    tr.append(model, element("td", row.data_type || "—"), statusCell(row.status));
    if (perf) {
      tr.append(statusCell(row.accuracy_status), ...fields.map((key) => element("td", number(row[key]), "num")),
        element("td", row.p50_delta_pct == null ? "—" : change(row.p50_delta_pct), "num"));
    } else tr.append(element("td", row.message || "—"));
    return tr;
  }));
}

function start() {
  const params = parseParams();
  if (!groups.length) {
    byId("scope").textContent = "暂无跑分归档。首次结果入库并重新生成后即可查看。";
    document.querySelector("nav").hidden = true;
    return;
  }
  const allRuns = groups.flatMap((g) => g.runs);
  const sorted = groups.slice().sort((a, b) => Date.parse(latest(b).run_date) - Date.parse(latest(a).run_date) ||
    latest(b).performance.length - latest(a).performance.length);
  byId("scope").textContent = groups.length + " 个分组取各自最新一轮 · 历史共 " + allRuns.length +
    " 条归档、" + new Set(allRuns.map((r) => r.ep_commit)).size + " 个 EP 提交";
  byId("latest-time").textContent = utc(latest(sorted[0]));
  byId("latest-stamp").hidden = false;
  byId("dashboard").hidden = false;
  applyLayoutMode(params.embed, params.section);

  const groupChoices = groups.map((g, i) => [i, groupName(g) + " · " + g.os]);
  options(byId("group"), groupChoices);
  const recordGroup = byId("record-group");
  if (recordGroup) options(recordGroup, groupChoices);
  options(byId("metric"), Object.entries(metrics).map(([key, info]) => [key, info.name]),
    params.metric && metrics[params.metric] ? params.metric : "p50_latency_ms");
  if (params.suite) state.suite = params.suite;
  if (params.query) byId("query").value = params.query;

  renderOverview();
  const initialGroup = resolveGroupIndex(params.group, groups.indexOf(sorted[0]));
  selectGroup(initialGroup, { status: params.status || undefined, caseKey: params.caseKey });
  updateExternalLinks(false);

  const onGroupChange = (value) => { selectGroup(Number(value)); updateExternalLinks(true); };
  byId("group").onchange = () => onGroupChange(byId("group").value);
  if (recordGroup) recordGroup.onchange = () => onGroupChange(recordGroup.value);
  byId("metric").onchange = () => { renderTrend(); updateExternalLinks(true); };
  byId("case").onchange = renderTrend;
  byId("record").onchange = () => selectRecord();
  byId("status").onchange = () => { renderDetails(); updateExternalLinks(true); };
  byId("query").oninput = () => { renderDetails(); updateExternalLinks(true); };
  for (const suite of ["performance", "accuracy"]) {
    byId("show-" + suite).onclick = () => { state.suite = suite; selectRecord(); updateExternalLinks(true); };
  }
  if (!byId("trends").hidden) {
    new ResizeObserver(() => drawChart(trendPoints(), metrics[byId("metric").value])).observe(byId("chart"));
  }
  if (window.location.hash) {
    const anchor = byId(window.location.hash.slice(1));
    if (anchor && !anchor.hidden) anchor.scrollIntoView();
  }
}

start();
