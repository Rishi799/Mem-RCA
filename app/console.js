/* Mem-RCA · Incident Intelligence front end. Talks to scripts/serve_console.py; no external libraries. */
"use strict";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toFixed(d));
const pct = (v) => (v === null || v === undefined || Number.isNaN(v) ? "–" : `${Math.round(100 * v)}%`);
const SVGNS = "http://www.w3.org/2000/svg";
const SERIES = ["--s1", "--s2", "--s3", "--s4", "--s5", "--s6", "--s7", "--s8"];

/* plain-language names for fault types; names an engineer enrols are shown as typed */
const FAULT_NAMES = {
  cpu: "CPU overload", mem: "Memory pressure", disk: "Disk slowdown", delay: "Network delay", loss: "Packet loss",
  socket: "Connection exhaustion", f1: "Code bug F1", f2: "Code bug F2", f3: "Code bug F3", f4: "Code bug F4", f5: "Code bug F5", unknown: "Unknown",
};
const SHORT_NAMES = { cpu: "CPU", mem: "Memory", disk: "Disk", delay: "Delay", loss: "Loss", socket: "Sockets" };
const nice = (type) => FAULT_NAMES[type] || type;
const short = (type) => SHORT_NAMES[type] || type;
const METRIC_NAMES = {
  cpu: "CPU", mem: "memory", diskio: "disk I/O", socket: "sockets", workload: "requests",
  "latency-50": "median latency", "latency-90": "p90 latency", latency: "latency", load: "requests", error: "errors",
};
const niceMetric = (m) => METRIC_NAMES[m] || m;
const niceText = (text) => text.replace(/\b(cpu|mem|disk|delay|loss|socket)\b/g, (m) => nice(m));
const shortName = (s) => String(s || "").replace(/^ts-/, "").replace(/-service$/, "").replace(/service$/, "");
const normSvc = (s) => String(s || "").toLowerCase().replace(/^ts-/, "").replace(/-?service$/, "").replace(/-/g, "");
const incidentId = (step) => `INC-${String(step).padStart(4, "0")}`;

/* service criticality tiers for business impact classification */
const TIER1_KEYS = ["frontend", "checkout", "payment", "cart", "order", "preserve", "travel", "login", "ui", "gateway", "auth"];
const TIER2_KEYS = ["currency", "catalog", "product", "shipping", "user", "route", "seat", "ticket", "price", "station", "train", "basic", "security", "recommend"];
function serviceTier(name) {
  const n = normSvc(name);
  if (TIER1_KEYS.some((k) => n.includes(k))) return { level: 1, cls: "t1", label: "Tier 1, customer-facing (inferred from name)" };
  if (TIER2_KEYS.some((k) => n.includes(k))) return { level: 2, cls: "t2", label: "Tier 2, core domain (inferred from name)" };
  return { level: 3, cls: "t3", label: "Tier 3, supporting (inferred from name)" };
}

const app = {
  scenarios: [], state: null, incident: null, prop: null, forensics: null,
  timer: null, propTimer: null, showTruth: false, colors: new Map(), busy: false,
  propView: innerWidth < 600 ? "list" : "graph", propLive: false, propBase: 0, propAll: false,
  mode: "live", live: null, focusSvc: null, selectedMetric: null, run: 0, pendingNext: null,
};

/* one replay session per browser tab */
const SESSION = (() => {
  let id = null;
  try { id = sessionStorage.getItem("memrca-session"); } catch (_) { /* ignore */ }
  if (!id) {
    id = Math.random().toString(36).slice(2) + Date.now().toString(36);
    try { sessionStorage.setItem("memrca-session", id); } catch (_) { /* ignore */ }
  }
  return id;
})();

async function api(path, body) {
  const headers = { "X-Session": SESSION };
  let res;
  try {
    res = await fetch(path, body === undefined ? { headers } : {
      method: "POST", headers: { ...headers, "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
  } catch (_) {
    throw new Error("The console server is not responding. Check that scripts/serve_console.py is still running, then try again.");
  }
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error === "start a scenario first" ? "The server was restarted, so this session has ended. Reload the page to start a new one." : data.error || res.statusText);
  }
  return data;
}
/* a problem the user has to know about; cleared by the next thing that works */
function notify(message) {
  $("notice").hidden = !message;
  $("notice").textContent = message || "";
}
/* how many times the normal spread a metric moved; beyond 1,000 the exact figure only says that normal was almost flat */
const timesText = (x, sign = false) => {
  const s = x < 0 ? "-" : sign && x > 0 ? "+" : "";
  return Math.abs(x) >= 1000 ? `over ${s}1,000×` : `${s}${Math.abs(x)}×`;
};
const errPct = (v) => (v > 0 && v < 0.005 ? "<1%" : pct(v));

function typeColor(type) {
  if (!app.colors.has(type)) {
    const slot = app.colors.size;
    app.colors.set(type, slot < SERIES.length ? `var(${SERIES[slot]})` : "var(--ink-3)");
  }
  return app.colors.get(type);
}

/* ---------- tooltip ---------- */
const tip = $("tooltip");
function showTip(text, x, y) {
  tip.textContent = text;
  tip.hidden = false;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = `${Math.min(window.innerWidth - w - 8, x + 14)}px`;
  tip.style.top = `${Math.max(8, y - h - 10)}px`;
}
document.addEventListener("mousemove", (e) => {
  const el = e.target.closest ? e.target.closest("[data-tip]") : null;
  if (el) showTip(el.getAttribute("data-tip"), e.clientX, e.clientY);
  else if (!e.target.closest || !e.target.closest(".crosshair-zone")) tip.hidden = true;
});

/* ---------- SVG helpers ---------- */
function svg(w, h, cls = "") {
  const s = document.createElementNS(SVGNS, "svg");
  s.setAttribute("viewBox", `0 0 ${w} ${h}`);
  s.setAttribute("preserveAspectRatio", "xMidYMid meet");
  if (cls) s.setAttribute("class", cls);
  return s;
}
function el(name, attrs = {}, parent) {
  const node = document.createElementNS(SVGNS, name);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
}
function text(parent, x, y, str, attrs = {}) {
  const t = el("text", { x, y, ...attrs }, parent);
  t.textContent = str;
  return t;
}
function barPath(x0, x1, y, h, r = 4) {
  if (x1 < x0) [x0, x1] = [x1, x0];
  const rr = Math.min(r, (x1 - x0), h / 2);
  return `M${x0},${y} H${x1 - rr} Q${x1},${y} ${x1},${y + rr} V${y + h - rr} Q${x1},${y + h} ${x1 - rr},${y + h} H${x0} Z`;
}
function columnPath(x, y0, y1, w, r = 4) {
  const rr = Math.min(r, (y0 - y1), w / 2);
  return `M${x},${y0} V${y1 + rr} Q${x},${y1} ${x + rr},${y1} H${x + w - rr} Q${x + w},${y1} ${x + w},${y1 + rr} V${y0} Z`;
}

function barList(container, rows, { max = 1, format = (v) => fmt(v), color = "var(--primary)", highlight = null, tipFor = null } = {}) {
  container.innerHTML = rows.map((r) => {
    const w = Math.max(0, Math.min(100, (100 * r.value) / (max || 1)));
    const c = typeof color === "function" ? color(r) : color;
    const tipText = tipFor ? tipFor(r) : `${r.name}: ${format(r.value)}`;
    const name = r.swatch ? `<span class="swatch" style="background:${r.swatch}"></span>${esc(r.name)}` : esc(r.name);
    return `<div class="bar-row" data-tip="${esc(tipText)}"><span class="name ${highlight && r.name === highlight ? "anchor" : ""}">${name}</span>` +
      `<span class="track"><i style="width:${w}%;background:${c}"></i></span><span class="val">${format(r.value)}</span></div>`;
  }).join("");
}

/* ======================= SCENARIOS & SESSION ======================= */
async function loadScenarios() {
  app.scenarios = await api("/api/scenarios");
  const select = $("scenario");
  const groups = {};
  for (const s of app.scenarios) (groups[s.group] ||= []).push(s);
  select.innerHTML = Object.entries(groups).map(([g, list]) =>
    `<optgroup label="${esc(g)}">${list.map((s) => `<option value="${esc(s.id)}">${esc(s.title.replace(/\b(cpu|mem|disk|delay|loss|socket)\b/g, (m) => nice(m)))}</option>`).join("")}</optgroup>`).join("");
  const preferred = app.scenarios.find((s) => s.id === "re2:ob:fold1") || app.scenarios.find((s) => s.id === "re2:tt:fold1");
  if (preferred) select.value = preferred.id;
  describeScenario();
  $("demo").disabled = !app.scenarios.some((s) => s.id === DEMO_SCENARIO);
  if (!app.scenarios.length) showNoData();
}

/* a fresh clone has no data/ or experiments/ folder (both are ignored by Git): say so instead of showing an empty dashboard */
function showNoData() {
  $("scenario-desc").textContent = "No recorded incidents found.";
  $("scenario").innerHTML = "<option>No data found</option>";
  $("ih-title").textContent = "No recorded incidents found";
  $("ih-id").textContent = "No data";
  $("ih-sev").textContent = "No data";
  $("ih-env").textContent = "Setup needed";
  $("start").disabled = true;
  setIdleState(true, "The console needs its data folders",
    "GitHub holds only the code. Copy the <b>data</b> and <b>experiments</b> folders into the project folder, next to <b>app</b> and <b>src</b>, then restart the server and reload this page. The README explains how to get them.");
}

function describeConfig(config) {
  const [space, rest] = config.split(":");
  const [pooling, memory] = rest.split("+");
  const view = pooling.replace(/_(pred|shift|oracle)$/, "");
  const viewName = { anchor: "root-anchored", global_max: "strongest symptom", global_mean: "service average", hybrid: "origin + strongest symptom" }[view] || view;
  const memoryName = memory.startsWith("split") ? `k-NN familiarity (k=${memory.slice(5)}) + prototypes` : memory;
  return { viewName, memoryName, space };
}

function describeScenario() {
  const s = app.scenarios.find((x) => x.id === $("scenario").value);
  if (!s) return;
  $("scenario-desc").textContent = niceText(s.description);
  const c = describeConfig(s.config);
  $("config").innerHTML = [
    `<span>Origin engine: <b>${s.id.startsWith("re3") ? "largest metric deviation" : "deep localiser (LSTM + GAT)"}</b></span>`,
    `<span>Pattern signature: <b>${esc(c.viewName)}</b></span>`,
    `<span>Memory: <b>${esc(c.memoryName)}</b></span>`,
    `<span>Forecasting: <b>PropagationNet</b></span>`,
  ].join("");
}

const systemName = () => (app.state ? app.state.title.split(" · ")[0] : "");

function setStatus(text, mode = "") {
  const elNode = $("status-pill");
  elNode.className = `sb-status ${mode}`;
  elNode.querySelector("span").textContent = text;
}

function setIdleState(visible, title = "No active incident", text = "") {
  $("idle-state").hidden = !visible;
  if (title) $("idle-title").textContent = title;
  if (text) $("idle-text").innerHTML = text;
}

/* No incident is open: every panel that describes one goes back to its empty state, in all views and the right rail,
   so nothing from the previous incident or system is left on screen. */
function clearIncidentPanels() {
  $("ih-id").textContent = "—";
  $("ih-sev").className = "sev-pill"; $("ih-sev").textContent = "—";
  $("ih-env").textContent = systemName();
  $("ih-title").textContent = app.mode === "live" ? `Monitoring ${systemName()}` : "No incident open";
  $("ih-badges").innerHTML = "";
  ["ih-root", "ih-conf-delta", "ih-diag", "rv-score", "blast-kpi", "blast-risk-delta"].forEach((id) => { $(id).textContent = "—"; });
  $("prop-clock-top").textContent = $("prop-clock").textContent = "+0 s";
  $("prop-sub").textContent = "How the failure spreads across the microservice call graph";
  $("prop-table").innerHTML = '<p class="muted">The forecast appears once an incident is diagnosed.</p>';
  $("prop-all").hidden = true;
  renderRightAlerts();
  $("ftl").innerHTML = '<li class="muted">No events yet.</li>';
  $("blast-crit").innerHTML = '<li class="muted">No services impacted.</li>';
  $("xai-history").innerHTML = '<p class="muted">Shown once an incident is diagnosed.</p>';
  ["metric-cards", "fingerprint", "service-matrix", "obs-logs", "obs-traces", "obs-deps"].forEach((id) => {
    $(id).innerHTML = '<p class="muted">No incident open.</p>';
  });
}

async function startScenario() {
  stopPlay();
  app.run += 1;  // answers still on their way belong to the previous session
  app.busy = true;
  $("start").disabled = true;
  try {
    await app.pendingNext?.catch(() => {});
    const { state } = await api("/api/session", { scenario: $("scenario").value, threshold: $("threshold").value });
    app.colors = new Map();
    state.types.forEach((t) => typeColor(t.type));
    app.state = state;
    app.incident = null;
    app.prop = null;
    app.forensics = null;
    app.focusSvc = null;
    stopPropPlay();
    $("incident-workspace").hidden = true;
    $("incident-body").hidden = true; $("incident-empty").hidden = false;
    $("prop-body").hidden = true; $("prop-empty").hidden = false;
    $("verdict-body").hidden = true; $("verdict-empty").hidden = false;
    setIdleState(true, app.mode === "live" ? `Monitoring ${systemName()}` : `Ready · ${state.total} recorded incidents`,
      app.mode === "live"
        ? `Streaming normal telemetry for <b>${esc(systemName())}</b>. An incident opens automatically once a sustained anomaly is confirmed.`
        : `Press <b>Next Incident</b> or <b>Auto</b> to inspect recorded incidents in <b>${esc(systemName())}</b>.`);
    setStatus(`${app.mode === "live" ? "Monitoring" : "Ready"} · ${systemName()}`, "live");
    $("next").disabled = false; $("play").disabled = false;
    $("start").textContent = "Restart";
    clearIncidentPanels();
    renderState();
    notify("");
    return true;
  } catch (err) {
    notify(err.message);
  } finally {
    app.busy = false;
    $("start").disabled = false;
  }
}

async function nextIncident() {
  if (app.busy) return;
  app.busy = true;
  const run = app.run;
  try {
    app.pendingNext = api("/api/next", {});
    const { incident, state } = await app.pendingNext;
    if (run !== app.run) return;
    app.state = state;
    if (!incident) {
      stopPlay();
      $("next").disabled = true; $("play").disabled = true;
      setStatus("Session complete", "done");
    } else {
      app.incident = incident;
      app.forensics = null;
      app.focusSvc = null;
      setIdleState(false);
      $("incident-workspace").hidden = false;
      renderIncident();
      await Promise.all([loadPropagation(), loadForensics(300)]);
      if (run !== app.run) return;
      renderAllIncidentViews();
    }
    renderState();
    notify("");
  } catch (err) {
    if (run === app.run) { stopPlay(); notify(err.message); }
  } finally {
    if (run === app.run) app.busy = false;
  }
}

function togglePlay() {
  if (app.timer) return stopPlay();
  $("play").textContent = "Pause";
  app.timer = setInterval(nextIncident, 6000);
  nextIncident();
}
function stopPlay() {
  clearInterval(app.timer);
  app.timer = null;
  $("play").textContent = "Auto";
}

async function enrol(candidateId, name) {
  const input = $(`name-${candidateId}`), typed = name.trim().toLowerCase();
  const fail = (message) => {
    const row = input.closest(".candidate");
    row.querySelector(".field-error")?.remove();
    row.insertAdjacentHTML("beforeend", `<p class="field-error" role="alert">${esc(message)}</p>`);
    input.focus();
  };
  const same = app.state.types.find((t) => typed && [t.type, nice(t.type)].some((n) => n.toLowerCase() === typed));
  if (same) return fail(`${nice(same.type)} is already in the pattern library. Choose another name.`);
  let state;
  try {
    ({ state } = await api("/api/enrol", { candidate: candidateId, name }));
  } catch (err) {
    return fail(err.message);
  }
  app.state = state;
  state.types.forEach((t) => typeColor(t.type));
  renderState();
  renderKpiLibrary();
  renderRightAlerts();
}

/* ======================= STATE & PATTERN LIBRARY ======================= */
function renderState() {
  const s = app.state;
  if (!s) return;
  const k = s.kpis;
  $("progress").style.width = `${(100 * s.position) / Math.max(1, s.total)}%`;
  const cov = [
    ["Processed", `${k.processed}`, `of ${s.total} incidents`],
    ["Known matches", `${k.recognised}`, "recognised in library", "var(--success)"],
    ["Novel classes", `${k.novel}`, "held for review", "var(--novel)"],
    ["Enrolled", `${k.enrolled}`, "learned in session", "var(--primary)"],
    ["Library size", `${k.types}`, `threshold tau ${fmt(s.tau)}`],
    ["Open-set acc.", app.showTruth ? pct(k.open_set_accuracy) : "--", app.showTruth ? "evaluation mode" : "enable in settings"],
  ];
  $("kpis").innerHTML = cov.map(([label, value, hint, dot]) =>
    `<div class="cov"><span class="label">${dot ? `<i style="background:${dot}"></i>` : ""}${label}</span><b>${value}</b><span class="sub">${hint}</span></div>`).join("");

  const candCount = s.candidates.length;
  const tabCount = $("tab-memory-count");
  if (tabCount) {
    tabCount.hidden = !candCount;
    tabCount.textContent = String(candCount);
  }

  $("memory-sub").textContent = `${s.types.length} known patterns · ${s.buffer.length} unclassified incidents`;
  $("types").innerHTML = s.types.map((t) =>
    `<div class="type-row ${t.enrolled ? "new" : ""}" data-tip="${esc(`${t.type}: ${t.stored} stored incidents${t.enrolled ? " (enrolled in this session)" : ""}`)}">` +
    `<span class="type-row-left"><span class="swatch" style="background:${typeColor(t.type)}"></span><span>${esc(nice(t.type))}</span></span>` +
    `<span class="type-row-right">${t.enrolled ? '<span class="new-tag">ENROLLED</span>' : ""}<span>${t.stored}</span></span></div>`).join("");

  renderCandidates();
  renderMap();
  renderTimeline();
  renderKpiLibrary();
}

function renderCandidates() {
  const s = app.state, box = $("candidates");
  if (!s.candidates.length) {
    box.innerHTML = `<p class="sub">${s.buffer.length ? `${s.buffer.length} unclassified incident${s.buffer.length > 1 ? "s" : ""} buffered. A new failure class is proposed once three look alike.` :
      "Incidents that match no known pattern collect here. Once three look alike they are proposed as a new failure class for expert review."}</p>`;
    return;
  }
  box.innerHTML = s.candidates.map((c) => {
    const truth = app.showTruth ? ` · ground truth mostly <b>${esc(nice(c.truth_majority))}</b>` : "";
    return `<div class="candidate"><div class="kicker">New failure type, awaiting review</div>` +
      `<div style="font-weight:600;margin-top:4px">${c.size} similar unclassified incidents</div>` +
      `<div class="meta">Strongest origin signals: ${c.signature.map((m) => `<b>${esc(niceMetric(m))}</b>`).join(", ")}${truth}</div>` +
      `<div class="row"><input type="text" id="name-${c.id}" placeholder="Name failure class, e.g. ${esc(niceMetric(c.signature[0]))} saturation" aria-label="Name for the new failure class">` +
      `<button class="btn sm primary" data-enrol="${c.id}">Enroll class</button></div></div>`;
  }).join("");
  box.querySelectorAll("[data-enrol]").forEach((b) => b.addEventListener("click", () => {
    const id = Number(b.dataset.enrol);
    enrol(id, $(`name-${id}`).value);
  }));
}

function renderKpiLibrary() {
  const s = app.state;
  if (!s) return;
  $("lib-kpi").textContent = `${s.types.length} types`;
  const cands = s.candidates.length;
  $("lib-delta").textContent = cands ? `${cands} ready to enrol` : `${s.buffer.length} novel buffered`;
}

function renderTimeline() {
  const h = app.state.history;
  if (!h.length) { $("timeline").innerHTML = '<span class="sub">No incidents yet.</span>'; return; }
  $("timeline").innerHTML = h.map((r) => {
    const novel = r.verdict === "NOVEL";
    const wrong = app.showTruth && !r.truth.correct;
    const label = `${incidentId(r.step)}: ${novel ? "New failure class (NOVEL)" : nice(r.verdict)}` +
      (app.showTruth ? `\nground truth: ${nice(r.truth.type)} at ${r.truth.root}${wrong ? "\nwrong" : "\ncorrect"}` : "");
    return `<span class="tick ${novel ? "novel" : "known"} ${wrong ? "wrong" : ""}" data-tip="${esc(label)}">${novel ? "N" : "K"}</span>`;
  }).join("");
}

function renderMap() {
  const s = app.state, box = $("map");
  if (!s || !box) return;
  const W = Math.max(320, box.clientWidth || 540), H = Math.round(W * 0.6), P = 20;
  const pts = [...s.map.stored.map((p) => p.xy), ...s.map.prototypes.map((p) => p.xy), ...s.map.buffer.map((p) => p.xy)];
  if (app.incident) pts.push(app.incident.map);
  s.candidates.forEach((c) => pts.push(c.map));
  if (!pts.length) return;
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const sx = (x) => P + ((x - x0) / ((x1 - x0) || 1)) * (W - 2 * P);
  const sy = (y) => H - P - ((y - y0) / ((y1 - y0) || 1)) * (H - 2 * P);
  const root = svg(W, H);
  for (const p of s.map.stored) {
    el("circle", { cx: sx(p.xy[0]), cy: sy(p.xy[1]), r: 3.5, fill: typeColor(p.type), "fill-opacity": 0.55, "data-tip": `past incident · ${nice(p.type)}` }, root);
  }
  for (const p of s.map.buffer) {
    el("circle", { cx: sx(p.xy[0]), cy: sy(p.xy[1]), r: 6, fill: "none", stroke: "var(--novel)", "stroke-width": 2, "data-tip": "unclassified incident" }, root);
  }
  for (const c of s.candidates) {
    el("circle", { cx: sx(c.map[0]), cy: sy(c.map[1]), r: 16, fill: "var(--novel)", "fill-opacity": 0.14, stroke: "var(--novel)", "stroke-dasharray": "3 3", "stroke-width": 1.5, "data-tip": `new failure class · ${c.size} incidents` }, root);
  }
  for (const p of s.map.prototypes) {
    const cx = sx(p.xy[0]), cy = sy(p.xy[1]);
    el("circle", { cx, cy, r: 7, fill: typeColor(p.type), stroke: "var(--panel)", "stroke-width": 2, "data-tip": `pattern centre · ${nice(p.type)}` }, root);
    text(root, cx + 10, cy + 4, short(p.type), { class: "label-text", "font-weight": 600 });
  }
  if (app.incident) {
    const [cx, cy] = [sx(app.incident.map[0]), sy(app.incident.map[1])];
    el("circle", { cx, cy, r: 11, fill: "none", stroke: "var(--ink)", "stroke-width": 2 }, root);
    el("circle", { cx, cy, r: 4, fill: "var(--ink)", "data-tip": `current incident · ${app.incident.verdict === "NOVEL" ? "new failure class" : nice(app.incident.verdict)}` }, root);
  }
  box.replaceChildren(root);
  $("map-legend").innerHTML = `<span><span class="swatch" style="background:var(--ink-3)"></span>past incident</span>` +
    `<span><span class="swatch" style="background:var(--ink-2);width:11px;height:11px"></span>pattern centre</span>` +
    `<span><span class="ring"></span>unclassified</span><span>◎ current incident</span>`;
}

/* ======================= FORENSICS (REAL LOGS & TRACES) ======================= */
async function loadForensics(until_s = 300) {
  const run = app.run;
  let found = null;
  try { found = await api("/api/forensics", { until_s }); } catch (_) { /* the panels say that nothing was recorded */ }
  if (run !== app.run) return;
  app.forensics = found;
  renderEvidenceCards();
  renderObservability();
  renderForensicTimeline();
}

/* ======================= INCIDENT INTELLIGENCE RENDERERS ======================= */
function getIncidentSummary() {
  const inc = app.incident;
  if (!inc) return null;
  const novel = inc.verdict === "NOVEL";
  const learned = inc.ranking.learned;
  const shift = inc.ranking.metric_shift || [];
  const root = inc.anchor || (learned || shift)[0].service;
  let conf = null, confSource = "largest metric deviation";
  if (learned && learned.length) {
    conf = (learned.find((r) => r.service === root) || learned[0]).score;
    confSource = "localiser score (LSTM + graph attention)";
  } else if (shift.length >= 2) {
    const s0 = Math.max(0, shift[0].score), s1 = Math.max(0, shift[1].score);
    conf = s0 / Math.max(s0 + s1, 1e-6);
    confSource = "metric shift margin";
  }
  let blast = null;
  if (app.prop && app.prop.case === inc.case) {
    const t = Number($("prop-time").value);
    const nodes = propState(t);
    const others = nodes.filter((n) => !n.root);
    const hit = others.filter((n) => n.hit).sort((a, b) => a.actual - b.actual);
    const soon = others.filter((n) => serviceStatus(n, t).cls === "soon").sort((a, b) => (a.q50 ?? 999) - (b.q50 ?? 999));
    const maxRisk = others.filter((n) => !n.hit).reduce((m, n) => Math.max(m, n.p), 0);
    const impactedAll = [nodes.find((n) => n.root), ...hit, ...soon].filter(Boolean);
    const tier1Count = impactedAll.filter((n) => serviceTier(n.service).level === 1).length;
    const tier2Count = impactedAll.filter((n) => serviceTier(n.service).level === 2).length;
    blast = { t, nodes, others, hit, soon, maxRisk, tier1Count, tier2Count, totalCurrent: 1 + hit.length, totalPredicted: 1 + hit.length + soon.length };
  }
  const rootTier = serviceTier(root);
  let sev = { code: "Medium", cls: "medium" };
  if (rootTier.level === 1 || (blast && (blast.tier1Count > 0 || blast.totalPredicted >= 4))) sev = { code: "Critical", cls: "critical" };
  else if (rootTier.level === 2 || novel || (blast && blast.totalPredicted >= 2)) sev = { code: "High", cls: "high" };
  else if (blast && blast.totalPredicted <= 1) sev = { code: "Low", cls: "low" };

  return { inc, novel, root, conf, confSource, blast, rootTier, sev };
}

function renderConfRing(container, value) {
  const W = 64, R = 25, C = 2 * Math.PI * R;
  const v = value === null || value === undefined ? 0 : Math.max(0, Math.min(1, value));
  const color = v >= 0.75 ? "var(--success)" : v >= 0.45 ? "var(--warning)" : "var(--critical)";
  const root = svg(W, W);
  el("circle", { cx: 32, cy: 32, r: R, fill: "none", stroke: "var(--panel-3)", "stroke-width": 6 }, root);
  el("circle", {
    cx: 32, cy: 32, r: R, fill: "none", stroke: color, "stroke-width": 6, "stroke-linecap": "round",
    "stroke-dasharray": `${(C * v).toFixed(1)} ${C.toFixed(1)}`, transform: "rotate(-90 32 32)",
  }, root);
  text(root, 32, 36, value === null ? "--" : `${Math.round(v * 100)}%`, {
    "text-anchor": "middle", fill: "var(--ink)", "font-size": 13, "font-weight": 700,
  });
  container.replaceChildren(root);
}

function recommendedAction(verdict, root, novel) {
  const s = shortName(root);
  if (novel) {
    return {
      text: `Hold automated remediation. Inspect ${root} telemetry and recent changes, isolate downstream callers if error rate climbs, and enroll this failure class once confirmed.`,
      sub: "Unrecognised pattern · requires on-call verification before runbook automation",
    };
  }
  const map = {
    cpu: { text: `Scale ${root} replicas or raise CPU limits, and capture a CPU profile to isolate hot threads.`, sub: `Runbook: CPU saturation on ${s}` },
    mem: { text: `Restart ${root} pods to restore memory headroom, inspect heap/OOM logs, and verify memory limits.`, sub: `Runbook: Memory exhaustion on ${s}` },
    disk: { text: `Inspect disk I/O saturation and volume latency on ${root}; offload or rotate heavy write queues.`, sub: `Runbook: Storage I/O bottleneck on ${s}` },
    delay: { text: `Check network RTT and downstream timeouts on ${root}; enable circuit breakers or fallback paths.`, sub: `Runbook: Network latency injection on ${s}` },
    loss: { text: `Verify node network health and packet drops around ${root}; drain affected nodes or reroute traffic.`, sub: `Runbook: Packet loss degradation on ${s}` },
    socket: { text: `Recycle connection pools on ${root}, check file descriptor limits, and throttle upstream retries.`, sub: `Runbook: Connection exhaustion on ${s}` },
  };
  return map[verdict] || {
    text: `Inspect ${root} error traces and recent deployments; prepare rollback if downstream latency continues climbing.`,
    sub: `Pattern matched: ${nice(verdict)}`,
  };
}

function renderIncident() {
  const inc = app.incident;
  if (!inc) return;
  $("incident-empty").hidden = true; $("incident-body").hidden = false;
  $("verdict-empty").hidden = true; $("verdict-body").hidden = false;

  const learned = inc.ranking.learned;
  const strongestShift = inc.ranking.metric_shift?.[0]?.service;
  const firstRanked = learned?.[0]?.service;
  $("rank-basis").textContent = firstRanked
    ? `Deep localiser ranks ${firstRanked} first.` + (strongestShift
      ? (firstRanked === strongestShift ? " Confirmed by largest metric deviation." : ` Largest raw metric deviation is on ${strongestShift}.`)
      : "")
    : (strongestShift ? `Metric-shift localiser identifies ${strongestShift} as the origin.` : "");
  $("rank-learned").innerHTML = learned ? "" : '<p class="sub">No trained localiser for this suite; origin uses metric deviation.</p>';
  if (learned) barList($("rank-learned"), learned.map((r) => ({ name: r.service, value: r.score })), {
    max: 1, format: (v) => pct(v), highlight: inc.anchor, tipFor: (r) => `${r.name}: ${pct(r.value)} root probability`,
  });
  const shift = inc.ranking.metric_shift;
  barList($("rank-shift"), shift.map((r) => ({ name: r.service, value: r.score })), {
    max: Math.max(...shift.map((r) => r.score), 1e-6), format: (v) => fmt(v, 1), color: "var(--ink-3)", highlight: inc.anchor,
    tipFor: (r) => `${r.name}: largest shift ${fmt(r.value, 2)} (log10 robust z)`,
  });

  app.selectedMetric = inc.all_series?.[0]?.metric || inc.series?.metric || null;
  renderMetricExplorer();
  const activeSeries = (inc.all_series || []).find((m) => m.metric === app.selectedMetric) || inc.series;
  if (activeSeries) {
    const [svc, ...metric] = activeSeries.metric.split("_");
    $("series-title").textContent = `${shortName(svc)} · ${niceMetric(metric.join("_"))} before and after fault onset`;
  } else $("series-title").textContent = "Origin telemetry";
  lineChart($("series"), clipSeries(activeSeries));

  const t = inc.truth;
  $("incident-truth").hidden = !app.showTruth;
  $("incident-truth").innerHTML = `Ground truth: <b>${esc(nice(t.type))}</b> injected at <b>${esc(t.root)}</b>` +
    `${t.known_at_start ? "" : " · unseen at session start"} · verdict <b>${t.correct ? "correct" : "wrong"}</b>`;

  renderVerdict(inc);
  renderAllIncidentViews();
}

function renderAllIncidentViews() {
  renderKpiLibrary();
  renderSituation();
  renderExecutive();
  renderBlastAnalytics();
  renderEvidenceCards();
  renderExplainability();
  renderForensicTimeline();
  renderRightAlerts();
  renderObservability();
}

function renderSituation() {
  const sum = getIncidentSummary();
  if (!sum) return;
  const { inc, novel, root, conf, confSource, blast, sev } = sum;
  $("ih-sev").className = `sev-pill ${sev.cls}`;
  $("ih-sev").textContent = sev.code;
  $("ih-id").textContent = incidentId(inc.step);
  $("ih-env").textContent = systemName();

  const ev0 = inc.explanation?.evidence?.[0];
  const symptom = ev0 ? niceMetric(ev0.metric) : "metric anomaly";
  $("ih-title").textContent = novel ? `Unclassified failure on ${root} (${symptom})` : `${nice(inc.verdict)} originating at ${root}`;

  const flags = [];
  if (app.showTruth) {
    flags.push(root === inc.truth.root ? ["good", "Origin ✓"] : ["crit", `Actual: ${inc.truth.root}`]);
    flags.push(inc.truth.correct ? ["good", "Pattern ✓"] : ["crit", `Actual: ${nice(inc.truth.type)}`]);
  }
  $("ih-badges").innerHTML = flags.map(([c, t]) => `<span class="flag ${c}">${esc(t)}</span>`).join("");

  $("ih-root").textContent = shortName(root);
  $("ih-conf-delta").textContent = `${conf !== null ? pct(conf) : "--"} ${sum.confSource === "metric shift margin" ? "shift margin" : sum.confSource.startsWith("localiser") ? "localiser score" : ""}`;
  $("ih-diag").textContent = novel ? "New failure type" : nice(inc.verdict);
  $("rv-score").textContent = `similarity ${fmt(inc.familiarity)}, threshold ${fmt(inc.tau)}`;
  $("ih-conf-sub").textContent = confSource;
}

function renderExecutive() {
  const sum = getIncidentSummary();
  if (!sum) return;
  const { inc, novel, root } = sum;
  const act = recommendedAction(inc.verdict, root, novel);
  $("exec-action").textContent = act.text;
  $("exec-action-sub").textContent = act.sub;
}

function renderRightAlerts() {
  const sum = getIncidentSummary();
  const box = $("rb-alerts");
  if (!box) return;
  if (!sum) { box.innerHTML = '<li class="muted">No active alerts.</li>'; return; }
  const { inc, novel, root, conf, blast } = sum;
  const items = [
    { cls: "crit", ico: "!", title: `Root cause: ${shortName(root)}`, sub: `${incidentId(inc.step)}, ${conf !== null ? `${pct(conf)} ${sum.confSource.startsWith("localiser") ? "localiser score" : "shift margin"}` : "largest metric shift"}` },
    { cls: novel ? "novel" : "", ico: novel ? "?" : "✓", title: novel ? "New failure type held for review" : `Matches ${nice(inc.verdict)}`, sub: `Similarity ${fmt(inc.familiarity)}, threshold ${fmt(inc.tau)}` },
  ];
  if (blast) {
    items.push({ cls: "warn", ico: "!", title: `${blast.totalCurrent} affected, ${blast.soon.length} at risk`, sub: blast.soon.length ? `Next: ${shortName(blast.soon[0].service)} ${eta(blast.soon[0], blast.t)}` : "Contained on call graph" });
  }
  const cands = app.state?.candidates?.length || 0;
  if (cands) {
    items.push({ cls: "novel", ico: "+", title: `${cands} novel cluster${cands > 1 ? "s" : ""} ready`, sub: "Open Pattern Memory to enroll" });
  }
  box.innerHTML = items.map((it) => `<li><span class="rb-ico ${it.cls}">${it.ico}</span><div class="rb-text"><strong>${esc(it.title)}</strong><span>${esc(it.sub)}</span></div></li>`).join("");
}

function renderBlastAnalytics() {
  const sum = getIncidentSummary();
  if (!sum || !sum.blast) {
    $("blast-sub").textContent = "No propagation forecast available";
    $("blast-kpi").textContent = "1 service";
    $("blast-risk-delta").textContent = "No spread forecast";
    $("blast-chart").innerHTML = '<p class="muted">No propagation forecast available for this incident.</p>';
    $("blast-crit").innerHTML = '<li class="muted">No downstream services impacted.</li>';
    return;
  }
  const { blast } = sum;
  const P = app.prop;
  $("blast-sub").textContent = `At +${blast.t} s · ${P.horizon_s / 60} min forecast window`;
  $("blast-kpi").textContent = `${blast.totalCurrent} now, ${blast.totalPredicted} forecast`;
  $("blast-risk-delta").textContent = `peak risk ${pct(blast.maxRisk)}`;
  $("prop-clock-top").textContent = `+${blast.t} s`;

  /* Current vs Forecast spread chart over 0..horizon_s */
  const box = $("blast-chart");
  const W = Math.max(280, box.clientWidth || 380), H = 112, Lp = 28, R = 10, Tp = 10, B = 20;
  const steps = [];
  for (let s = 0; s <= P.horizon_s; s += P.bin_s) steps.push(s);
  const k = forecastIndex(blast.t);
  const f = P.forecasts[k];
  const actualCum = steps.map((s) => 1 + blast.others.filter((n) => n.actual !== null && n.actual <= s && s <= blast.t).length);
  const forecastCum = steps.map((s) => {
    let exp = 1;
    P.services.forEach((svc, i) => {
      if (svc === P.root) return;
      const act = P.actual_s[i];
      if (act !== null && act <= Math.min(s, blast.t)) exp += 1;
      else if (f.p_hit[i] >= 0.5 && (f.q50[i] === null || f.q50[i] <= s)) exp += 1;
    });
    return exp;
  });
  const yMax = Math.max(3, ...actualCum, ...forecastCum);
  const x = (s) => Lp + (s / P.horizon_s) * (W - Lp - R);
  const y = (v) => Tp + (1 - v / yMax) * (H - Tp - B);
  const rootSvg = svg(W, H);
  [0, Math.ceil(yMax / 2), yMax].filter((v, i, a) => a.indexOf(v) === i).forEach((v) => {
    el("line", { x1: Lp, x2: W - R, y1: y(v), y2: y(v), class: "grid-line" }, rootSvg);
    text(rootSvg, Lp - 6, y(v) + 3, v, { class: "axis-text", "text-anchor": "end" });
  });
  [0, Math.round(P.horizon_s / 2), P.horizon_s].forEach((s, i) => {
    text(rootSvg, x(s), H - 5, `+${s}s`, { class: "axis-text", "text-anchor": ["start", "middle", "end"][i] });
  });
  const fPath = steps.map((s, i) => `${i ? "L" : "M"}${x(s).toFixed(1)},${y(forecastCum[i]).toFixed(1)}`).join(" ");
  el("path", { d: `${fPath} L${x(P.horizon_s)},${y(0)} L${x(0)},${y(0)} Z`, fill: "var(--risk)", "fill-opacity": 0.12 }, rootSvg);
  el("path", { d: fPath, fill: "none", stroke: "var(--risk)", "stroke-width": 2, "stroke-dasharray": "4 3" }, rootSvg);
  const curSteps = steps.filter((s) => s <= blast.t);
  if (curSteps.length) {
    const cPath = curSteps.map((s, i) => `${i ? "L" : "M"}${x(s).toFixed(1)},${y(actualCum[i]).toFixed(1)}`).join(" ");
    el("path", { d: cPath, fill: "none", stroke: "var(--affected)", "stroke-width": 2.5 }, rootSvg);
    const lastI = curSteps.length - 1;
    el("circle", { cx: x(curSteps[lastI]), cy: y(actualCum[lastI]), r: 4, fill: "var(--affected)" }, rootSvg);
  }
  box.replaceChildren(rootSvg);

  /* Right sidebar Impacted Services list (SnowUI Contacts style) */
  const ranked = blast.nodes.filter((n) => n.root || n.hit || serviceStatus(n, blast.t).cls === "soon")
    .sort((a, b) => (serviceTier(a.service).level - serviceTier(b.service).level) || byStatus(blast.t)(a, b))
    .slice(0, 7);
  $("blast-crit").innerHTML = ranked.map((n) => {
    const st = serviceStatus(n, blast.t);
    return `<li data-focus-svc="${esc(n.service)}"><span class="rb-svc-dot ${st.cls}"></span>` +
      `<span class="rb-svc-name">${esc(shortName(n.service))}</span>` +
      `<span class="rb-svc-eta">${n.root ? "root" : n.hit ? `+${n.actual}s` : eta(n, blast.t)}</span></li>`;
  }).join("");
  $("blast-crit").querySelectorAll("[data-focus-svc]").forEach((row) => row.addEventListener("click", () => {
    switchView("blast");
    focusService(row.dataset.focusSvc);
  }));
}

function renderEvidenceCards() {
  const sum = getIncidentSummary();
  if (!sum) return;
  const { inc, root, blast } = sum;
  const rNorm = normSvc(root);

  /* 1. Metric evidence */
  const ev = inc.explanation?.evidence || [];
  const topSeg = inc.segments?.[0];
  const metricLines = [];
  if (topSeg) {
    const pairs = inc.metric_types.map((m, i) => ({ m, v: topSeg.values[i] })).filter((p) => Math.abs(p.v) > 0.05)
      .sort((a, b) => Math.abs(b.v) - Math.abs(a.v)).slice(0, 3);
    pairs.forEach((p) => metricLines.push(`<div class="ev-line"><span>${esc(niceMetric(p.m))}</span><span>${p.v > 0 ? "+" : ""}${fmt(p.v, 2)} log-z</span></div>`));
  }
  $("ev-metric").innerHTML = ev.length
    ? `<div class="ev-headline up">${timesText(ev[0].times, true)} ${esc(niceMetric(ev[0].metric))}</div>` +
      `<div class="sub" style="margin-bottom:8px">Peak shift on ${esc(shortName(root))}</div>${metricLines.join("")}`
    : `<p class="ev-none">No metric shifts available.</p>`;

  /* 2. Log evidence */
  const logs = app.forensics?.logs;
  if (logs && logs.services?.length) {
    const rootLog = logs.services.find((s) => s.norm === rNorm);
    const totalErrAfter = logs.services.reduce((a, s) => a + s.errors_after, 0);
    const totalErrBefore = logs.services.reduce((a, s) => a + s.errors_before, 0);
    const sample = logs.samples.find((s) => s.norm === rNorm) || logs.samples[0];
    $("ev-log").innerHTML =
      `<div class="ev-headline ${totalErrAfter > totalErrBefore ? "up" : ""}">${totalErrAfter} error lines</div>` +
      `<div class="sub" style="margin-bottom:8px">Baseline before onset: ${totalErrBefore}</div>` +
      (rootLog ? `<div class="ev-line"><span>${esc(rootLog.service)} rate</span><span>${fmt(rootLog.rate_before, 1)} → ${fmt(rootLog.rate_after, 1)} /s</span></div>` : "") +
      `<div class="ev-line"><span>Services with errors</span><span>${logs.services.filter((s) => s.errors_after > 0).length} / ${logs.services.length}</span></div>` +
      (sample ? `<div class="ev-quote">${esc(sample.service)}: ${esc(sample.message.slice(0, 90))}</div>` : "");
  } else {
    $("ev-log").innerHTML = `<p class="ev-none">No log stream recorded for this suite.</p>`;
  }

  /* 3. Trace evidence */
  const tr = app.forensics?.traces;
  if (tr && tr.services?.length) {
    const rootTr = tr.services.find((s) => s.norm === rNorm);
    const topOp = tr.operations?.[0];
    const headline = rootTr && rootTr.p95_before_ms && rootTr.p95_after_ms
      ? `${fmt(rootTr.p95_after_ms / rootTr.p95_before_ms, 1)}× p95 latency`
      : (topOp && topOp.ratio ? `${fmt(topOp.ratio, 1)}× op latency` : `${tr.services.length} traced services`);
    $("ev-trace").innerHTML =
      `<div class="ev-headline ${rootTr && rootTr.p95_after_ms > (rootTr.p95_before_ms || 0) * 1.25 ? "up" : ""}">${headline}</div>` +
      `<div class="sub" style="margin-bottom:8px">${rootTr ? esc(rootTr.service) : "Span telemetry across call graph"}</div>` +
      (rootTr ? `<div class="ev-line"><span>Root p95 latency</span><span>${fmt(rootTr.p95_before_ms, 1)} → ${fmt(rootTr.p95_after_ms, 1)} ms</span></div>` : "") +
      (rootTr ? `<div class="ev-line"><span>Root span errors</span><span>${errPct(rootTr.err_after)}</span></div>` : "") +
      (topOp ? `<div class="ev-line"><span>Slowest op</span><span>${esc(topOp.operation.split("/").pop().slice(0, 22))}</span></div>` : "");
  } else {
    $("ev-trace").innerHTML = `<p class="ev-none">No distributed traces recorded for this suite.</p>`;
  }

  /* 4. Dependency evidence */
  if (blast) {
    const callers = blast.others.filter((n) => n.up === 1);
    const callees = blast.others.filter((n) => n.down === 1);
    const hitCallers = callers.filter((n) => n.hit).length;
    $("ev-dep").innerHTML =
      `<div class="ev-headline ${blast.hit.length ? "up" : ""}">${blast.hit.length} downstream hit</div>` +
      `<div class="sub" style="margin-bottom:8px">${blast.soon.length} additional services forecast at risk</div>` +
      `<div class="ev-line"><span>Direct callers hit</span><span>${hitCallers} / ${callers.length}</span></div>` +
      `<div class="ev-line"><span>Direct callees</span><span>${callees.length}</span></div>` +
      `<div class="ev-line"><span>Peak spread risk</span><span>${pct(blast.maxRisk)}</span></div>`;
  } else {
    $("ev-dep").innerHTML = `<p class="ev-none">Dependency propagation model not loaded.</p>`;
  }
}

function renderExplainability() {
  const sum = getIncidentSummary();
  if (!sum) return;
  const { inc, root, conf, blast } = sum;
  const shift = inc.ranking.metric_shift || [];
  /* Measured signals behind the diagnosis: raw values only, no invented weighting */
  const thr = inc.tau;
  const rows = [];
  if (shift.length) {
    const s0 = shift[0], s1 = shift[1];
    rows.push(["Largest metric shift", `${shortName(s0.service)} ${fmt(s0.score, 2)}`,
      s1 ? `Next largest is ${shortName(s1.service)} at ${fmt(s1.score, 2)} (log10 robust z).` : "Only one service moved (log10 robust z).", "neutral"]);
  }
  if (inc.ranking.learned?.length) {
    const l0 = inc.ranking.learned[0], l1 = inc.ranking.learned[1];
    rows.push(["Localiser score", `${shortName(l0.service)} ${pct(l0.score)}`,
      l1 ? `Runner-up ${shortName(l1.service)} at ${pct(l1.score)}.` : "No runner-up candidate.", "neutral"]);
  }
  const known = inc.familiarity >= thr;
  rows.push(["Memory similarity", `${fmt(inc.familiarity)} vs ${fmt(thr)}`,
    known ? "At or above the threshold, so it matches a stored failure type." : "Below the threshold, so it is held as a new failure type.", known ? "ok" : "novel"]);
  if (blast) {
    rows.push(["Spread so far", `${blast.hit.length} of ${blast.others.length} services`,
      blast.soon.length ? `${blast.soon.length} more forecast within the window.` : "No further services forecast.", blast.hit.length ? "warn" : "ok"]);
  }
  $("xai-checks").innerHTML = rows.map(([k, v, why, tone]) =>
    `<div class="sig-row"><div class="sig-k"><i class="sig-dot ${tone}"></i>${esc(k)}</div><div class="sig-v">${esc(v)}</div><div class="sig-why">${esc(why)}</div></div>`).join("");

  /* SnowUI Rounded Vertical Column Chart ("Traffic by Device" style) for Top Metric Shifts */
  const colBox = $("origin-columns");
  const seg = inc.segments?.[0];
  if (colBox && seg) {
    const rows = inc.metric_types.map((m, i) => ({ m, v: Math.abs(seg.values[i]), raw: seg.values[i] }))
      .sort((a, b) => b.v - a.v).slice(0, 6);
    const palette = ["var(--accent)"]; /* one series, one colour */
    const W = Math.max(300, colBox.clientWidth || 420), H = 196, L = 32, R = 10, T = 12, B = 28;
    const maxV = Math.max(1, ...rows.map((r) => r.v)) * 1.15;
    const y = (v) => T + (1 - v / maxV) * (H - T - B);
    const cSvg = svg(W, H);
    [0, maxV / 2, maxV].forEach((v) => {
      el("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "grid-line" }, cSvg);
      text(cSvg, L - 6, y(v) + 3, fmt(v, 1), { class: "axis-text", "text-anchor": "end" });
    });
    const step = (W - L - R) / Math.max(1, rows.length);
    const bw = Math.min(28, step * 0.45);
    rows.forEach((r, idx) => {
      const x = L + idx * step + (step - bw) / 2;
      el("path", { d: columnPath(x, y(0), y(r.v), bw, 7), fill: palette[idx % palette.length], "data-tip": `${niceMetric(r.m)}: ${r.raw > 0 ? "+" : ""}${fmt(r.raw, 2)} log-z` }, cSvg);
      text(cSvg, x + bw / 2, H - 8, niceMetric(r.m).split(" ")[0], { class: "axis-text", "text-anchor": "middle" });
    });
    colBox.replaceChildren(cSvg);
  }

  /* historical matches */
  const nbrs = inc.neighbours || [];
  $("xai-history").innerHTML = nbrs.length ? nbrs.map((n) => {
    const ev = n.evidence?.[0];
    return `<div class="hist"><b>${esc(nice(n.type))}</b>` +
      `<div><span class="sim">${fmt(n.similarity)}</span> similarity · ${esc(shortName(n.root))}</div>` +
      `<div class="sub">${ev ? `${esc(niceMetric(ev.metric))} ${timesText(ev.times, true)} normal` : esc(n.case)}</div></div>`;
  }).join("") : '<p class="sub">No historical matches available.</p>';
}

function renderForensicTimeline() {
  const sum = getIncidentSummary();
  if (!sum) return;
  const { inc, root, novel, blast } = sum;
  const L = app.live;
  const fmtRel = (s) => (app.mode === "live" && L?.tele) ? liveClock(s) : `+${Math.max(0, Math.round(s))} s`;

  const events = [];
  events.push({ t: 0, kind: "root", title: `Fault onset at ${shortName(root)}`, detail: inc.explanation?.evidence?.[0] ? `${niceMetric(inc.explanation.evidence[0].metric)} shifted ${timesText(inc.explanation.evidence[0].times)} normal` : "Primary anomaly begins", causal: true });

  if (app.mode === "live" && L?.tele && L.tele.detect_s !== null) {
    events.push({ t: L.tele.detect_s, kind: "alert", title: `${incidentId(inc.step)} alert opened`, detail: `First confirmed anomaly on ${L.first.length ? L.first.map(shortName).join(", ") : shortName(root)}`, causal: true });
  }
  if (app.forensics?.logs?.services) {
    app.forensics.logs.services.filter((s) => s.first_error_s !== null).sort((a, b) => a.first_error_s - b.first_error_s).slice(0, 2).forEach((s) => {
      events.push({ t: s.first_error_s, kind: "log", title: `Log errors on ${shortName(s.service)}`, detail: `${s.errors_after} error lines recorded in window` });
    });
  }
  if (app.forensics?.traces?.services) {
    app.forensics.traces.services.filter((s) => s.first_error_s !== null).sort((a, b) => a.first_error_s - b.first_error_s).slice(0, 2).forEach((s) => {
      events.push({ t: s.first_error_s, kind: "trace", title: `Trace span errors on ${shortName(s.service)}`, detail: `${errPct(s.err_after)} span error rate` });
    });
  }
  if (blast) {
    const prevByTime = [root];
    blast.hit.slice(0, 5).forEach((n) => {
      events.push({ t: n.actual, kind: "anomaly", title: `${shortName(n.service)} degraded`, detail: `${relation(n)[1]}`, cause: `propagated from ${shortName(prevByTime[prevByTime.length - 1])}`, causal: true });
      prevByTime.push(n.service);
    });
    blast.soon.slice(0, 2).forEach((n) => {
      events.push({ t: n.q50 ?? (blast.t + 30), kind: "forecast", title: `${shortName(n.service)} forecast at risk`, detail: `${pct(n.p)} impact probability · ${eta(n, blast.t)}` });
    });
  }
  const rcaT = (app.mode === "live" && L) ? L.analysisAt : 120;
  events.push({ t: rcaT, kind: "rca", title: `AI RCA identified ${shortName(root)}`, detail: novel ? "Flagged as New Failure Class (under review)" : `Matched known pattern: ${nice(inc.verdict)}` });
  if (app.mode === "live" && L?.closed) {
    events.push({ t: L.endAt || 300, kind: "close", title: `${incidentId(inc.step)} window closed`, detail: `Forecast window complete` });
  }

  events.sort((a, b) => a.t - b.t);
  $("ftl").innerHTML = events.slice(0, 7).map((e) =>
    `<li><span class="rb-dot k-${e.kind}"></span><div class="rb-text"><strong>${esc(e.title)}</strong><span>${esc(fmtRel(e.t))} · ${esc(e.detail)}</span></div></li>`).join("");
}

function renderMetricExplorer() {
  const inc = app.incident;
  const cardsBox = $("metric-cards"), matBox = $("service-matrix");
  if (!inc || !cardsBox || !matBox) return;
  const list = inc.all_series || [];
  if (list.length) {
    cardsBox.innerHTML = list.map((m) => {
      const active = m.metric === app.selectedMetric;
      const cls = m.z > 0.25 ? "up" : m.z < -0.25 ? "down" : "";
      const chg = m.pct_change !== null ? `${m.pct_change > 0 ? "+" : ""}${m.pct_change}%` : timesText(m.times, true);
      const fmtNum = (v) => (v === null ? "--" : Math.abs(v) >= 1000 ? v.toExponential(1) : Number(v.toPrecision(3)));
      return `<button type="button" class="mcard ${active ? "active" : ""}" data-metric-col="${esc(m.metric)}">` +
        `<div class="mcard-top"><span class="mcard-name">${esc(niceMetric(m.type))}</span><span class="mcard-z ${cls}">${m.z > 0 ? "+" : ""}${fmt(m.z, 2)} z</span></div>` +
        `<div class="mcard-val">${esc(chg)}</div>` +
        `<div class="mcard-sub">${fmtNum(m.before)} → ${fmtNum(m.after)}</div></button>`;
    }).join("");
    cardsBox.querySelectorAll("[data-metric-col]").forEach((btn) => btn.addEventListener("click", () => {
      app.selectedMetric = btn.dataset.metricCol;
      renderMetricExplorer();
      const chosen = list.find((m) => m.metric === app.selectedMetric);
      if (chosen) {
        const [svc, ...metric] = chosen.metric.split("_");
        $("series-title").textContent = `${shortName(svc)} · ${niceMetric(metric.join("_"))} before and after fault onset`;
        lineChart($("series"), clipSeries(chosen));
      }
    }));
  } else {
    cardsBox.innerHTML = '<p class="sub">No raw per-metric time series available for this suite.</p>';
  }

  const mat = inc.service_matrix || [];
  const types = inc.metric_types || [];
  const rNorm = normSvc(inc.anchor || (inc.ranking.learned || inc.ranking.metric_shift)[0].service);
  if (mat.length && types.length) {
    matBox.innerHTML = `<table><thead><tr><th>Service</th><th class="num">Peak |z|</th>${types.map((t) => `<th class="num">${esc(niceMetric(t))}</th>`).join("")}</tr></thead><tbody>` +
      mat.slice(0, 18).map((row) => {
        const isRoot = normSvc(row.service) === rNorm;
        return `<tr class="${isRoot ? "is-root" : ""}"><td><button class="svc-link" data-focus-svc="${esc(row.service)}">${esc(shortName(row.service))}</button></td>` +
          `<td class="num"><b>${fmt(row.peak, 2)}</b></td>` +
          row.values.map((v) => {
            const h = v >= 1.5 ? "heat-hi" : v >= 0.7 ? "heat-med" : v <= -0.7 ? "heat-neg" : "";
            return `<td class="num ${h}">${Math.abs(v) > 0.01 ? `${v > 0 ? "+" : ""}${fmt(v, 2)}` : "0"}</td>`;
          }).join("") + `</tr>`;
      }).join("") + `</tbody></table>`;
    matBox.querySelectorAll("[data-focus-svc]").forEach((b) => b.addEventListener("click", () => focusService(b.dataset.focusSvc)));
  } else {
    matBox.innerHTML = '<p class="sub">No fleet metric matrix available.</p>';
  }
}

function renderObservability() {
  const sum = getIncidentSummary();
  const rNorm = sum ? normSvc(sum.root) : "";
  const hitNorms = new Set((sum?.blast?.hit || []).map((n) => normSvc(n.service)));
  renderMetricExplorer();

  /* Dependencies tab */
  const depsBox = $("obs-deps");
  if (depsBox) {
    if (sum?.blast) {
      const P = app.prop;
      const t = sum.blast.t;
      const rows = sum.blast.nodes.slice().sort(byStatus(t));
      depsBox.innerHTML =
        `<table><thead><tr><th>Service</th><th>Tier</th><th>Relation to origin</th><th class="num">Hops</th><th class="num">Impact chance</th><th class="num">Expected</th><th class="num">Observed</th><th>Status</th></tr></thead><tbody>` +
        rows.map((n) => {
          const st = serviceStatus(n, t), tier = serviceTier(n.service);
          const hops = n.root ? "0" : (n.any !== null ? String(n.any) : "--");
          const cls = n.root ? "is-root" : n.hit ? "is-hit" : "";
          return `<tr class="${cls}"><td><button class="svc-link" data-focus-svc="${esc(n.service)}">${esc(shortName(n.service))}</button></td>` +
            `<td><span class="tier ${tier.cls}">T${tier.level}</span></td><td>${esc(relation(n)[1])}</td>` +
            `<td class="num">${hops}</td><td class="num">${n.root ? "100%" : pct(n.hit ? n.p0 : n.p)}</td>` +
            `<td class="num">${n.q50 !== null ? `+${n.q50}s` : "--"}</td>` +
            `<td class="num">${n.actual !== null && (n.actual <= t || app.showTruth) ? `+${n.actual}s` : "--"}</td>` +
            `<td><i class="svc-dot ${st.cls}"></i>${esc(st.text)}</td></tr>`;
        }).join("") + `</tbody></table>`;
    } else {
      depsBox.innerHTML = '<p class="empty">No dependency propagation graph loaded for this incident.</p>';
    }
  }

  /* Logs tab */
  const logs = app.forensics?.logs;
  if (logs && logs.services?.length) {
    const rows = logs.services.slice().sort((a, b) => (b.errors_after - a.errors_after) || (b.rate_after - a.rate_after));
    $("obs-logs").innerHTML =
      `<table><thead><tr><th>Service</th><th class="num">Baseline /s</th><th class="num">Post-onset /s</th><th class="num">Errors before</th><th class="num">Errors after</th><th class="num">First error</th></tr></thead><tbody>` +
      rows.map((r) => {
        const cls = r.norm === rNorm ? "is-root" : hitNorms.has(r.norm) ? "is-hit" : "";
        return `<tr class="${cls}"><td><button class="svc-link" data-focus-svc="${esc(r.service)}">${esc(r.service)}</button></td>` +
          `<td class="num">${fmt(r.rate_before, 2)}</td><td class="num">${fmt(r.rate_after, 2)}</td>` +
          `<td class="num">${r.errors_before}</td><td class="num ${r.errors_after > r.errors_before ? "delta-up" : ""}">${r.errors_after}</td>` +
          `<td class="num">${r.first_error_s !== null ? `+${r.first_error_s}s` : "--"}</td></tr>`;
      }).join("") + `</tbody></table>` +
      (logs.samples.length ? `<span class="micro">Top error log signatures after onset</span>` +
        logs.samples.slice(0, 6).map((s) => `<div class="ev-quote"><b>${esc(s.service)}</b> (${s.count}× · first +${s.first_s}s): ${esc(s.message)}</div>`).join("") : "");
  } else {
    $("obs-logs").innerHTML = '<p class="empty">No raw log telemetry recorded for this incident suite.</p>';
  }

  /* Traces tab */
  const tr = app.forensics?.traces;
  if (tr && tr.services?.length) {
    const rows = tr.services.slice().sort((a, b) => ((b.p95_after_ms || 0) / (b.p95_before_ms || 1)) - ((a.p95_after_ms || 0) / (a.p95_before_ms || 1)));
    $("obs-traces").innerHTML =
      `<table><thead><tr><th>Service</th><th class="num">Rate /s</th><th class="num">p95 before (ms)</th><th class="num">p95 after (ms)</th><th class="num">Change</th><th class="num">Error rate</th></tr></thead><tbody>` +
      rows.map((r) => {
        const cls = r.norm === rNorm ? "is-root" : hitNorms.has(r.norm) ? "is-hit" : "";
        const ratio = r.p95_before_ms && r.p95_after_ms ? r.p95_after_ms / r.p95_before_ms : null;
        return `<tr class="${cls}"><td><button class="svc-link" data-focus-svc="${esc(r.service)}">${esc(r.service)}</button></td>` +
          `<td class="num">${fmt(r.rate_after, 1)}</td><td class="num">${fmt(r.p95_before_ms, 2)}</td><td class="num">${fmt(r.p95_after_ms, 2)}</td>` +
          `<td class="num ${ratio && ratio > 1.3 ? "delta-up" : ""}">${ratio ? `${fmt(ratio, 2)}×` : "--"}</td>` +
          `<td class="num ${(r.err_after || 0) > (r.err_before || 0) ? "delta-up" : ""}">${errPct(r.err_after)}</td></tr>`;
      }).join("") + `</tbody></table>` +
      (tr.operations.length ? `<span class="micro">Most degraded traced operations</span>` +
        `<table><thead><tr><th>Service</th><th>Operation</th><th class="num">p95 before</th><th class="num">p95 after</th><th class="num">Ratio</th><th class="num">Err %</th></tr></thead><tbody>` +
        tr.operations.slice(0, 8).map((o) => `<tr><td>${esc(o.service)}</td><td><code>${esc(o.operation)}</code></td>` +
          `<td class="num">${fmt(o.p95_before_ms, 1)} ms</td><td class="num">${fmt(o.p95_after_ms, 1)} ms</td>` +
          `<td class="num ${o.ratio && o.ratio > 1.3 ? "delta-up" : ""}">${o.ratio ? `${fmt(o.ratio, 2)}×` : "--"}</td><td class="num">${errPct(o.err_after)}</td></tr>`).join("") + `</tbody></table>` : "");
  } else {
    $("obs-traces").innerHTML = '<p class="empty">No distributed trace spans recorded for this incident suite.</p>';
  }

  document.querySelectorAll('#view-telemetry [data-focus-svc]').forEach((b) => b.addEventListener("click", () => { switchView("blast"); focusService(b.dataset.focusSvc); }));
}

function focusService(name) {
  if (!app.prop) return;
  const target = normSvc(name);
  const match = app.prop.services.find((s) => normSvc(s) === target) || name;
  app.focusSvc = app.focusSvc === match ? null : match;
  renderPropagation();
  $("propagation-card").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

/* ---------- Verdict, Gauge, Fingerprint, Line Chart ---------- */
function renderVerdict(inc) {
  const novel = inc.verdict === "NOVEL";
  $("verdict").className = `verdict ${novel ? "novel" : "known"}`;
  $("verdict").innerHTML = novel
    ? `<div class="kicker">New failure type</div>` +
      `<div class="title">Unclassified failure pattern</div>` +
      `<div class="detail">Best match similarity ${fmt(inc.familiarity)} is below the ${inc.threshold === "balanced" ? "balanced" : "keep-95 %"} threshold ${fmt(inc.tau)}. Held for expert clustering and zero-retraining enrollment.</div>` +
      `<span class="review">Awaiting engineer review</span>`
    : `<div class="kicker">Matches a known type</div>` +
      `<div class="title">${esc(nice(inc.verdict))}</div>` +
      `<div class="detail">Matched stored pattern with similarity ${fmt(inc.familiarity)} (above threshold ${fmt(inc.tau)}).${inc.anchor ? ` Anchored on <b>${esc(inc.anchor)}</b>.` : ""}</div>`;

  gauge($("gauge"), inc.familiarity, inc.tau, novel);
  const sims = inc.similar_types;
  barList($("similar"), sims.map((r) => ({ name: nice(r.type), code: r.type, value: Math.max(0, r.similarity), raw: r.similarity, swatch: typeColor(r.type) })), {
    max: 1, format: (v) => fmt(v), color: (r) => typeColor(r.code), tipFor: (r) => `similarity to ${r.name}: ${fmt(r.raw, 3)}`,
  });
  fingerprintPanels($("fingerprint"), inc.segments, inc.metric_types);
}

function gauge(container, value, tau, novel) {
  const W = Math.max(240, container.clientWidth || 380), H = 50, L = 8, R = 8;
  const lo = Math.min(-0.2, value - 0.05), hi = 1;
  const x = (v) => L + ((v - lo) / (hi - lo)) * (W - L - R);
  const root = svg(W, H);
  el("rect", { x: L, y: 16, width: W - L - R, height: 8, rx: 4, fill: "var(--panel-3)" }, root);
  el("path", { d: barPath(x(Math.max(lo, Math.min(0, value))), x(value), 16, 8, 4), fill: novel ? "var(--novel)" : "var(--success)" }, root);
  el("line", { x1: x(tau), x2: x(tau), y1: 8, y2: 32, stroke: "var(--ink)", "stroke-width": 2 }, root);
  text(root, x(tau), 44, `τ = ${fmt(tau)}`, { class: "axis-text", "text-anchor": "middle", "font-weight": 600 });
  text(root, L, 10, "familiarity", { class: "axis-text" });
  text(root, Math.min(W - R - 2, Math.max(L + 40, x(value))), 10, fmt(value), { class: "axis-text", "text-anchor": "end", "font-weight": 600 });
  root.setAttribute("data-tip", `familiarity ${fmt(value, 3)} vs threshold τ ${fmt(tau, 3)}`);
  container.replaceChildren(root);
}

function fingerprintPanels(container, segments, types) {
  const span = Math.max(1, ...segments.flatMap((s) => s.values.map((v) => Math.abs(v))));
  container.innerHTML = segments.map((seg) => `<div class="fp-panel"><div class="fp-title">${esc(seg.name)}</div>` +
    types.map((t, i) => {
      const v = seg.values[i], w = (50 * Math.abs(v)) / span;
      const bar = Math.abs(v) > 1e-9 ? `<i class="${v > 0 ? "pos" : "neg"}" style="width:${w}%"></i>` : "";
      const tipText = `${seg.name} · ${t}: ${v > 0 ? "+" : ""}${fmt(v)} (log10 robust z)`;
      return `<div class="fp-row" data-tip="${esc(tipText)}"><span>${esc(niceMetric(t))}</span><span class="fp-track">${bar}</span>` +
        `<span class="val">${Math.abs(v) > 1e-9 ? `${v > 0 ? "+" : ""}${fmt(v, 1)}` : "0"}</span></div>`;
    }).join("") + "</div>").join("");
}

function clipSeries(series) {
  const L = app.live;
  if (!series || app.mode !== "live" || !L || !L.tele || !L.opened) return series;
  const keep = series.t.map((t) => t <= L.tau);
  return { ...series, t: series.t.filter((_, i) => keep[i]), v: series.v.filter((_, i) => keep[i]) };
}

function lineChart(container, series) {
  if (!series || !series.t.length) { container.innerHTML = '<p class="sub">Raw telemetry not available for this incident.</p>'; return; }
  const W = Math.max(300, container.clientWidth || 560), H = 180, L = 44, R = 10, T = 12, B = 24;
  const ts = series.t, vs = series.v;
  const [t0, t1] = [Math.min(...ts), Math.max(...ts)];
  let [v0, v1] = [Math.min(...vs), Math.max(...vs)];
  if (v1 - v0 < 1e-9) { v0 -= 1; v1 += 1; }
  const pad = (v1 - v0) * 0.08; v0 -= pad; v1 += pad;
  const x = (t) => L + ((t - t0) / ((t1 - t0) || 1)) * (W - L - R);
  const y = (v) => T + (1 - (v - v0) / (v1 - v0)) * (H - T - B);
  const root = svg(W, H, "crosshair-zone");
  for (let k = 0; k <= 3; k++) {
    const v = v0 + ((v1 - v0) * k) / 3;
    el("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "grid-line" }, root);
    text(root, L - 6, y(v) + 3, Math.abs(v) >= 1000 ? v.toExponential(1) : Number(v.toPrecision(3)), { class: "axis-text", "text-anchor": "end" });
  }
  [t0, 0, t1].forEach((t) => text(root, x(t), H - 6, `${t > 0 ? "+" : ""}${t}s`, { class: "axis-text", "text-anchor": "middle" }));
  el("rect", { x: x(0), y: T, width: W - R - x(0), height: H - T - B, fill: "var(--affected)", "fill-opacity": 0.09 }, root);
  el("line", { x1: x(0), x2: x(0), y1: T, y2: H - B, stroke: "var(--affected)", "stroke-width": 1.5, "stroke-dasharray": "4 3" }, root);
  text(root, x(0) + 6, T + 10, "fault onset", { class: "axis-text", fill: "var(--affected)" });
  el("path", { d: ts.map((t, i) => `${i ? "L" : "M"}${x(t).toFixed(1)},${y(vs[i]).toFixed(1)}`).join(" "), fill: "none", stroke: "var(--primary)", "stroke-width": 2, "stroke-linejoin": "round" }, root);
  const cross = el("line", { y1: T, y2: H - B, stroke: "var(--ink-3)", "stroke-width": 1, visibility: "hidden" }, root);
  const dot = el("circle", { r: 4, fill: "var(--primary)", stroke: "var(--panel)", "stroke-width": 2, visibility: "hidden" }, root);
  const zone = el("rect", { x: L, y: T, width: W - L - R, height: H - T - B, fill: "transparent" }, root);
  zone.addEventListener("mousemove", (e) => {
    const box = root.getBoundingClientRect();
    const t = t0 + ((e.clientX - box.left) / box.width * W - L) / (W - L - R) * (t1 - t0);
    let i = 0, best = Infinity;
    ts.forEach((tt, k) => { const d = Math.abs(tt - t); if (d < best) { best = d; i = k; } });
    cross.setAttribute("x1", x(ts[i])); cross.setAttribute("x2", x(ts[i])); cross.setAttribute("visibility", "visible");
    dot.setAttribute("cx", x(ts[i])); dot.setAttribute("cy", y(vs[i])); dot.setAttribute("visibility", "visible");
    showTip(`${ts[i] > 0 ? "+" : ""}${ts[i]}s after onset\n${series.metric}: ${Number(vs[i].toPrecision(4))}`, e.clientX, e.clientY);
  });
  zone.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); dot.setAttribute("visibility", "hidden"); tip.hidden = true; });
  container.replaceChildren(root);
}

/* ======================= PROPAGATION & DEPENDENCY MAP ======================= */
async function loadPropagation() {
  const run = app.run;
  try {
    const forecast = await api("/api/propagation", {});
    if (run !== app.run) return;
    app.prop = forecast;
  } catch (err) {
    if (run !== app.run) return;
    app.prop = null;
    $("prop-empty").hidden = false; $("prop-body").hidden = true;
    $("prop-empty").innerHTML = `<p class="sub">${esc(err.message)}</p>`;
    return;
  }
  stopPropPlay();
  $("prop-empty").hidden = true; $("prop-body").hidden = false;
  $("prop-time").max = app.prop.horizon_s - app.prop.bin_s;
  $("prop-time").step = app.prop.bin_s;
  $("prop-time").value = 0;
  app.propAll = false;
  app.propBase = 0;
  renderPropagation();
}

const forecastIndex = (t) => {
  const last = app.prop.forecasts.length - 1, base = Math.min(app.propBase, last);
  return app.propLive ? Math.max(base, Math.min(Math.floor(t / app.prop.bin_s), last)) : base;
};

function propState(t) {
  const P = app.prop, k = forecastIndex(t);
  const f = P.forecasts[k], f0 = P.forecasts[0];
  return P.services.map((s, i) => {
    const actual = P.actual_s[i];
    return {
      service: s, i, root: s === P.root, inGraph: P.in_graph[i] || s === P.root,
      hit: actual !== null && actual <= t, actual, p: f.p_hit[i], q10: f.q10[i], q50: f.q50[i], q90: f.q90[i],
      p0: f0.p_hit[i], q10_0: f0.q10[i], q50_0: f0.q50[i], q90_0: f0.q90[i],
      up: P.hop_up[i], down: P.hop_down[i], any: P.hop_any[i],
    };
  });
}

function relation(n) {
  if (n.root) return ["root", "Origin service"];
  if (!n.inGraph) return ["off", "No traced link"];
  const caller = n.up !== null && (n.down === null || n.up <= n.down);
  if (caller) return n.up === 1 ? ["up1", "Direct caller"] : ["up2", `Upstream caller (${n.up} hops)`];
  if (n.down !== null) return n.down === 1 ? ["down1", "Direct callee"] : ["down2", `Downstream (${n.down} hops)`];
  return ["side", "Indirectly linked"];
}
const LANES = [
  ["root", "Root cause", "Origin of the failure."],
  ["up1", "Direct callers", "Typically impacted first while waiting on slow or failing responses."],
  ["up2", "Upstream callers", "Two or more hops upstream in the call chain."],
  ["down1", "Direct callees", "Services called by the failing service."],
  ["down2", "Further downstream", "Two or more hops downstream."],
  ["side", "Linked via other services", "Connected outside the direct call chain."],
  ["off", "No traced link", "Only impacted or at-risk services are shown."],
];
const STATUS_ORDER = { root: 0, hit: 1, soon: 2, late: 3, maybe: 4, calm: 5 };

function eta(n, t) {
  if (n.q50 === null) return "likely";
  return n.q50 > t ? `in ~${n.q50 - t} s` : "due now";
}

function serviceStatus(n, t) {
  if (n.root) return { cls: "root", text: "root cause" };
  if (n.hit) return { cls: "hit", text: n.actual === 0 ? "affected at onset" : `affected at +${n.actual} s` };
  if (n.p >= 0.5 && n.q50 !== null && t > n.q50 + app.prop.bin_s) return { cls: "late", text: `forecast ~+${n.q50} s · not hit yet` };
  if (n.p >= 0.5) return { cls: "soon", text: `${n.q50 !== null && n.q50 > t ? "expected " : ""}${eta(n, t)} · ${pct(n.p)}` };
  if (n.p >= 0.3) return { cls: "maybe", text: `possible · ${pct(n.p)}` };
  return { cls: "calm", text: `healthy · ${pct(n.p)} risk` };
}

function byStatus(t) {
  return (a, b) => {
    const sa = serviceStatus(a, t).cls, sb = serviceStatus(b, t).cls;
    if (sa !== sb) return STATUS_ORDER[sa] - STATUS_ORDER[sb];
    if (sa === "hit") return a.actual - b.actual;
    if (sa === "soon") return (a.q50 ?? 999) - (b.q50 ?? 999);
    return b.p - a.p;
  };
}

function graphLayout(P) {
  if (P.layout) return P.layout;
  const n = P.services.length, ri = P.services.indexOf(P.root);
  const key = (a, b) => (a < b ? `${a}-${b}` : `${b}-${a}`);
  const nbr = P.services.map(() => new Set()), traced = new Set(), links = [];
  const add = (a, b, kind) => {
    if (a === b || nbr[a].has(b)) return;
    nbr[a].add(b); nbr[b].add(a);
    if (kind === "traced") traced.add(key(a, b));
    links.push([a, b]);
  };
  P.edges.forEach(([a, b]) => add(a, b, "traced"));
  (P.doc_edges || []).forEach(([a, b]) => add(a, b, "doc"));

  const comp = new Array(n).fill(-1), comps = [];
  for (let s0 = 0; s0 < n; s0++) {
    if (comp[s0] >= 0) continue;
    const members = [], queue = [s0];
    comp[s0] = comps.length;
    while (queue.length) {
      const u = queue.shift();
      members.push(u);
      nbr[u].forEach((v) => { if (comp[v] < 0) { comp[v] = comps.length; queue.push(v); } });
    }
    comps.push(members);
  }
  const largest = comps.reduce((a, b) => (b.length > a.length ? b : a));
  const own = comps[comp[ri]];
  const main = own.length >= Math.min(5, largest.length) ? own : largest;
  const centre = main === own ? ri : main.reduce((a, b) => (nbr[b].size > nbr[a].size ? b : a));

  const depth = new Array(n).fill(null), parent = new Array(n).fill(null), kids = P.services.map(() => []);
  depth[centre] = 0;
  for (const queue = [centre]; queue.length;) {
    const u = queue.shift();
    [...nbr[u]].sort((a, b) => a - b).forEach((v) => {
      if (depth[v] === null) { depth[v] = depth[u] + 1; parent[v] = u; kids[u].push(v); queue.push(v); }
    });
  }
  const leaves = new Array(n).fill(1);
  const count = (u) => (leaves[u] = kids[u].length ? kids[u].reduce((sum, v) => sum + count(v), 0) : 1);
  count(centre);
  const maxDepth = Math.max(1, ...depth.filter((d) => d !== null));
  const ring = (d) => (d ? d + 0.6 : 0), units = ring(maxDepth);
  const W = 1300, ry = Math.min(85, 320 / units), rx = Math.min(200, (W / 2 - 150) / units);
  const radialH = Math.round(2 * (ry * units + 52)), cx = W / 2, cy = radialH / 2;
  const pos = new Array(n).fill(null);
  pos[centre] = [cx, cy];
  const place = (u, a0, a1) => {
    let a = a0;
    kids[u].forEach((v) => {
      const span = (a1 - a0) * leaves[v] / leaves[u], mid = a + span / 2;
      pos[v] = [cx + rx * ring(depth[v]) * Math.cos(mid), cy + ry * ring(depth[v]) * Math.sin(mid)];
      place(v, a, a + span);
      a += span;
    });
  };
  place(centre, -Math.PI / 2, 1.5 * Math.PI);

  const name = (i) => shortName(P.services[i]);
  const rest = comps.filter((c) => c !== main)
    .sort((a, b) => (b.includes(ri) - a.includes(ri)) || (b.length - a.length) || name(a[0]).localeCompare(name(b[0])));
  const band = new Set(), STEP = 122, GAP = 26, ROW = 64;
  let x = 60, row = 0;
  const bandTop = radialH + 34;
  rest.forEach((group) => {
    const head = group.includes(ri) ? ri : group.reduce((a, b) => (nbr[b].size > nbr[a].size ? b : a));
    const ordered = [head, ...group.filter((g) => g !== head).sort((a, b) => name(a).localeCompare(name(b)))];
    if (x + STEP * (ordered.length - 1) > W - 60 && x > 60) { x = 60; row += 1; }
    ordered.forEach((g) => {
      if (x > W - 60) { x = 60; row += 1; }
      pos[g] = [x, bandTop + 14 + row * ROW];
      band.add(g);
      x += STEP;
    });
    x += GAP;
  });
  const H = band.size ? bandTop + 14 + row * ROW + 44 : radialH;
  return (P.layout = { pos, nbr, traced, links, depth, parent, maxDepth, ring, W, H, cx, cy, rx, ry, centre, band, bandTop, key });
}

function impactTime(n, t) {
  if (n.root) return 0;
  if (n.hit) return n.actual;
  return serviceStatus(n, t).cls === "soon" && n.q50 !== null ? n.q50 : null;
}

function renderPropGraph(nodes, t) {
  const P = app.prop, L = graphLayout(P);
  const box = $("prop-graph");
  box.innerHTML = "";
  const root = svg(L.W, L.H, "dep-graph");
  for (let d = 1; d <= L.maxDepth; d++) el("ellipse", { cx: L.cx, cy: L.cy, rx: L.rx * L.ring(d), ry: L.ry * L.ring(d), class: "g-ring" }, root);
  if (L.centre !== P.services.indexOf(P.root)) {
    text(root, 16, 22, `${shortName(P.root)} is outside the main traced component; centred on ${shortName(P.services[L.centre])}`, { class: "g-note" });
  }
  if (L.band.size) {
    el("line", { x1: 16, x2: L.W - 16, y1: L.bandTop - 8, y2: L.bandTop - 8, class: "g-band-rule" }, root);
    text(root, 16, L.bandTop + 2, "Unlinked services", { class: "g-note" });
  }
  L.links.forEach(([a, b]) => {
    const tree = L.parent[a] === b || L.parent[b] === a;
    const kind = L.traced.has(L.key(a, b)) ? (tree ? "tree" : "extra") : "doc";
    el("line", { x1: L.pos[a][0], y1: L.pos[a][1], x2: L.pos[b][0], y2: L.pos[b][1], class: `g-edge ${kind}` }, root);
  });

  const times = nodes.map((n) => impactTime(n, t));
  const depthOf = (i) => L.depth[i] ?? 99;
  const paths = el("g", {}, root), pills = el("g", {}, root);
  nodes.forEach((n, v) => {
    if (n.root || times[v] === null) return;
    let from = null;
    L.nbr[v].forEach((u) => {
      if (times[u] === null || times[u] > times[v]) return;
      if (from === null || times[u] > times[from] || (times[u] === times[from] && depthOf(u) < depthOf(from))) from = u;
    });
    const route = [v];
    if (from === null) {
      for (let u = L.parent[v]; u !== null; u = L.parent[u]) {
        route.push(u);
        if (times[u] !== null && times[u] <= times[v]) { from = u; break; }
      }
    } else route.push(from);
    if (from === null) return;
    const actual = n.hit && (nodes[from].hit || nodes[from].root);
    for (let k = 0; k + 1 < route.length; k++) {
      const [a, b] = [L.pos[route[k]], L.pos[route[k + 1]]];
      el("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], class: `g-edge ${actual ? "spread" : "expected"}` }, paths);
    }
    const delay = times[v] - times[from];
    if (delay === 0 || nodes[from].root || !actual) return;
    const [x1, y1] = L.pos[route[1]], [x2, y2] = L.pos[v];
    const mx = (x1 + x2) / 2, my = (y1 + y2) / 2, label = `+${delay}s`, w = 10 + 6.4 * label.length;
    const pill = el("g", { class: "g-pill spread", "data-tip": `${shortName(nodes[from].service)} → ${shortName(n.service)}\naffected ${delay} s later` }, pills);
    el("rect", { x: mx - w / 2, y: my - 10, width: w, height: 20, rx: 10 }, pill);
    text(pill, mx, my + 4, label, { "text-anchor": "middle" });
  });

  const layer = el("g", {}, root), boxes = [];
  const fits = (b) => !boxes.some((o) => b[0] < o[2] && o[0] < b[2] && b[1] < o[3] && o[1] < b[3]);
  const order = nodes.map((_, v) => v).sort((a, b) => (serviceStatus(nodes[a], t).cls === "calm") - (serviceStatus(nodes[b], t).cls === "calm"));
  order.forEach((v) => {
    const n = nodes[v];
    const st = serviceStatus(n, t), [x, y] = L.pos[v];
    const focused = app.focusSvc === n.service;
    const tipText = `${n.service}\n${serviceTier(n.service).label}\n${relation(n)[1]}\n${st.text}`;
    const g = el("g", { class: `g-node ${st.cls} ${focused ? "focus" : ""}`, "data-tip": tipText }, layer);
    g.addEventListener("click", () => { app.focusSvc = focused ? null : n.service; renderPropGraph(nodes, t); });
    if (n.hit && n.actual > t - P.bin_s) el("circle", { cx: x, cy: y, r: 10, class: "g-pulse" }, g);
    el("circle", { cx: x, cy: y, r: n.root ? 14 : st.cls === "calm" ? 6 : 9.5, class: "g-core" }, g);
    const sub = n.root ? "ROOT CAUSE" : st.cls === "hit" ? (n.actual === 0 ? "hit at onset" : `+${n.actual} s`)
      : st.cls === "soon" ? `${eta(n, t)} · ${pct(n.p)}` : st.cls === "late" ? `not hit · ~+${n.q50} s` : st.cls === "maybe" ? pct(n.p) : "";
    let ax = x, ay = y + (n.root ? 30 : 23), anchor = "middle";
    if (!L.band.has(v) && v !== L.centre) {
      const dx = x - L.cx, dy = y - L.cy;
      if (Math.abs(dx) > 40) { ax = x + Math.sign(dx) * 14; ay = y + (sub ? -1 : 4); anchor = dx > 0 ? "start" : "end"; }
      else if (dy < 0) ay = y - (sub ? 28 : 14);
    }
    const label = shortName(n.service), w = 7 * Math.max(label.length, sub.length * 0.9) + 4;
    const x0 = anchor === "start" ? ax : anchor === "end" ? ax - w : ax - w / 2;
    const b = [x0, ay - 12, x0 + w, ay + (sub ? 18 : 4)];
    if (st.cls === "calm" && !focused && !fits(b)) return;
    boxes.push(b);
    text(g, ax, ay, label, { class: "g-name", "text-anchor": anchor });
    if (sub) text(g, ax, ay + 14, sub, { class: "g-sub", "text-anchor": anchor });
  });
  box.appendChild(root);
}

function renderPropagation() {
  const P = app.prop;
  if (!P) return;
  const t = Number($("prop-time").value);
  const nodes = propState(t);
  const forecastAt = forecastIndex(t) * P.bin_s;
  const rootName = shortName(P.root);
  $("prop-clock").textContent = `+${t} s`;
  $("prop-sub").textContent = `Origin: ${P.root} · ${P.fault_used === "unknown" ? "unclassified fault pattern" : nice(P.fault_used)}`;

  const others = nodes.filter((n) => !n.root);
  const hit = others.filter((n) => n.hit).sort((a, b) => a.actual - b.actual);
  const soon = others.filter((n) => serviceStatus(n, t).cls === "soon").sort((a, b) => (a.q50 ?? 999) - (b.q50 ?? 999));

  /* Propagation chain strip */
  const chainItems = [nodes.find((n) => n.root), ...hit.slice(0, 4), ...soon.slice(0, 3)].filter(Boolean);
  $("prop-chain").innerHTML = `<span class="lbl">Propagation chain</span>` + chainItems.map((n, idx) => {
    const st = serviceStatus(n, t);
    const arrow = idx ? `<span class="chain-arrow">→ ${n.hit ? `+${n.actual}s` : (n.q50 !== null ? `~+${n.q50}s` : "")}</span>` : "";
    return `${arrow}<span class="chain-node ${st.cls}" data-focus-svc="${esc(n.service)}"><i></i>${esc(shortName(n.service))}</span>`;
  }).join("");
  $("prop-chain").querySelectorAll("[data-focus-svc]").forEach((elNode) => elNode.addEventListener("click", () => focusService(elNode.dataset.focusSvc)));

  const names = (list) => list.slice(0, 3).map((n) => `<b>${esc(shortName(n.service))}</b>`).join(", ") + (list.length > 3 ? ` and ${list.length - 3} more` : "");
  $("prop-story").innerHTML =
    `<div class="story-time">${t === 0 ? "Fault confirmed" : `+${t} s after fault onset`} at <b>${esc(rootName)}</b></div>` +
    `<div class="story-line"><span class="story-dot hit"></span>${hit.length ? `${hit.length} dependent service${hit.length === 1 ? "" : "s"} affected so far: ${names(hit)}.` : "No dependent services affected yet."}</div>` +
    `<div class="story-line"><span class="story-dot soon"></span>${soon.length ? `At risk next: ${soon.slice(0, 3).map((n) => `<b>${esc(shortName(n.service))}</b> ${eta(n, t)}`).join(", ")}${soon.length > 3 ? ` and ${soon.length - 3} more` : ""}.` : "No further propagation forecast."}</div>`;

  const graph = app.propView === "graph";
  $("prop-key").innerHTML = [["root", "Root cause"], ["hit", "Affected"], ["soon", "At-risk (50%+)"], ["maybe", "Possible (30–50%)"], ["calm", "Healthy"]]
    .map(([c, l]) => `<span><i class="svc-dot ${c}"></i>${l}</span>`).join("") +
    (graph ? `<span><i class="key-line"></i>Active spread</span><span><i class="key-line expected"></i>Forecast path</span><span><i class="key-line traced"></i>Traced call</span><span><i class="key-line doc"></i>Documented link</span>` : "");
  document.querySelectorAll("[data-pview]").forEach((b) => b.classList.toggle("active", b.dataset.pview === app.propView));
  $("prop-graph").hidden = !graph;
  $("prop-lanes").hidden = graph;
  if (graph) {
    renderPropGraph(nodes, t);
    const miniGraph = $("prop-graph-mini");
    const miniChain = $("prop-chain-mini");
    if (miniChain) miniChain.innerHTML = $("prop-chain").innerHTML;
    if (miniGraph && $("prop-graph").firstChild) miniGraph.replaceChildren($("prop-graph").firstChild.cloneNode(true));
  }

  const groups = new Map(LANES.map(([key]) => [key, []]));
  nodes.forEach((n) => groups.get(relation(n)[0]).push(n));
  $("prop-lanes").innerHTML = LANES.map(([key, title, hint]) => {
    let list = groups.get(key);
    let quiet = 0;
    if (!app.propAll && ["up2", "down2", "side", "off"].includes(key)) {
      const shown = list.filter((n) => n.hit || n.p >= 0.3);
      quiet = list.length - shown.length;
      list = shown;
    }
    if (!list.length && !quiet) return "";
    const boxes = list.sort(byStatus(t)).map((n) => {
      const st = serviceStatus(n, t);
      return `<div class="svc ${st.cls}"><b>${esc(shortName(n.service))}</b><span>${esc(st.text)}</span></div>`;
    }).join("");
    const more = quiet ? `<div class="svc-more">+ ${quiet} healthy</div>` : "";
    return `<div class="lane"><div class="lane-label"><b>${title}</b><span>${hint}</span></div><div class="lane-items">${boxes}${more}</div></div>`;
  }).join("");

  const rows = others.slice().sort(byStatus(t));
  const shownRows = app.propAll ? rows : rows.slice(0, 12);
  $("prop-table").innerHTML = `<div class="ptable"><div class="prow phead"><span>Service</span><span>Dependency</span><span>Impact probability</span><span>Expected</span><span>Observed</span><span>Status</span></div>` +
    shownRows.map((n) => {
      const st = serviceStatus(n, t);
      const p = n.hit ? n.p0 : n.p;
      const expected = n.hit ? (n.q50_0 !== null ? `+${n.q50_0} s` : "--") : (n.q50 !== null ? `+${n.q50} s` : "--");
      const actual = n.actual !== null && (n.actual <= t || app.showTruth) ? `+${n.actual} s` : (app.showTruth ? "none" : "--");
      return `<div class="prow"><span class="pname">${esc(shortName(n.service))}</span><span class="sub">${esc(relation(n)[1])}</span>` +
        `<span class="pchance"><span class="track"><i style="width:${Math.round(100 * p)}%"></i></span><span>${pct(p)}</span></span>` +
        `<span>${esc(expected)}</span><span>${esc(actual)}</span><span><i class="svc-dot ${st.cls}"></i>${esc(st.cls === "soon" ? "at risk" : st.cls === "hit" ? "affected" : st.cls === "calm" ? "healthy" : st.cls)}</span></div>`;
    }).join("") + "</div>";
  $("prop-all").hidden = false;
  $("prop-all").textContent = app.propAll ? "Show fewer" : `Show all ${rows.length} services`;

  const scored = others.filter((n) => n.actual !== 0);
  const done = t >= Number($("prop-time").max) || app.showTruth;
  if (done) {
    const real = scored.filter((n) => n.actual !== null);
    const predicted = scored.filter((n) => n.p0 >= 0.5);
    const right = real.filter((n) => n.p0 >= 0.5);
    const missed = real.length - right.length, alarms = predicted.length - right.length;
    const errors = right.filter((n) => n.q50_0 !== null).map((n) => Math.abs(n.q50_0 - n.actual));
    $("prop-score").hidden = false;
    $("prop-score").innerHTML = `<b>Forecast verification:</b> ` +
      (real.length ? `${real.length} service${real.length === 1 ? "" : "s"} impacted within ${P.horizon_s / 60} min; <b>${right.length}</b> predicted in advance${missed ? `, ${missed} missed` : ""}.` : `No other services impacted within ${P.horizon_s / 60} min.`) +
      ` ${alarms} false alarm${alarms === 1 ? "" : "s"}.` +
      (errors.length ? ` Mean timing error: ${Math.round(errors.reduce((a, b) => a + b, 0) / errors.length)} s.` : "");
  } else {
    $("prop-score").hidden = true;
  }
  $("prop-note").textContent = `Forecast issued at +${forecastAt} s using data available up to that point. Time 0 marks confirmed onset at ${P.root}.`;
}

function togglePropPlay() {
  if (app.propTimer) return stopPropPlay();
  stopPlay();
  pauseLive();
  $("prop-play").textContent = "Pause";
  if (Number($("prop-time").value) >= Number($("prop-time").max)) $("prop-time").value = 0;
  app.propTimer = setInterval(() => {
    const slider = $("prop-time");
    if (Number(slider.value) >= Number(slider.max)) return stopPropPlay();
    slider.value = Number(slider.value) + Number(slider.step);
    renderPropagation();
    renderSituation();
    renderExecutive();
    renderBlastAnalytics();
  }, 900);
}
function stopPropPlay() {
  clearInterval(app.propTimer);
  app.propTimer = null;
  $("prop-play").textContent = "Replay spread";
}

/* ======================= LIVE MONITORING ======================= */
const TICK_MS = 250, PRE_S = 150, ANALYSIS_S = 120;
const EMPTY = {};

function setMode(mode) {
  endDemo();
  stopLive(); stopPlay(); stopPropPlay();
  app.mode = mode;
  document.body.classList.toggle("mode-live", mode === "live");
  document.body.classList.toggle("mode-step", mode === "step");
  document.querySelectorAll("[data-mode]").forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
  $("start").textContent = app.state ? "Restart" : (mode === "live" ? "Start Monitoring" : "Start Session");
  if (mode === "step" && !app.incident) ["incident", "verdict", "prop"].forEach((k) => { $(`${k}-empty`).innerHTML = EMPTY[k]; });
}

function liveClock(tau) {
  const L = app.live;
  return new Date((L.tele.inject_unix + L.shift + tau) * 1000).toLocaleTimeString([], { hour12: false });
}
function listNames(services) {
  const names = services.map((x) => `<b>${esc(shortName(x))}</b>`);
  return names.length > 3 ? `${names.slice(0, 3).join(", ")} and ${names.length - 3} more` : names.join(", ");
}
function feedPush(text, cls = "info") {
  const L = app.live;
  L.feed.unshift({ time: L.tele ? liveClock(L.tau) : "", text, cls, fresh: true });
  L.feed.length = Math.min(L.feed.length, 40);
  $("feed").innerHTML = L.feed.map((f) => `<li class="${f.cls}"><time>${f.time}</time><span>${f.text}</span></li>`).join("");
}
function livePanels(message) {
  $("incident-body").hidden = true; $("incident-empty").hidden = false;
  $("verdict-body").hidden = true; $("verdict-empty").hidden = false;
  $("prop-body").hidden = true; $("prop-empty").hidden = false;
  ["incident", "verdict", "prop"].forEach((k) => { $(`${k}-empty`).innerHTML = `<p>${message}</p>`; });
}

async function startLive(guided = false) {
  stopLive();
  app.live = { timer: null, feed: [], tele: null, guided };
  $("feed").innerHTML = "";
  app.incident = null; app.prop = null; app.forensics = null;
  livePanels("No active incident. All services are within normal baselines.");
  clearIncidentPanels();
  $("live-pause").disabled = false; $("live-skip").disabled = false;
  if (await loadRecording() && !guided) resumeLive();
}
function resumeLive() {
  const L = app.live;
  if (!L || L.done) return;
  clearInterval(L.timer);
  L.timer = setInterval(liveTick, TICK_MS);
  $("live-pause").textContent = "Pause";
}
function pauseLive() {
  if (!app.live || !app.live.timer) return;
  clearInterval(app.live.timer);
  app.live.timer = null;
  $("live-pause").textContent = "Resume";
}
function stopLive() {
  if (app.live) { clearInterval(app.live.timer); app.live.timer = null; }
  $("live-pause").textContent = "Pause";
}

async function loadRecording() {
  const L = app.live;
  L.loading = true;
  let tele;
  try {
    tele = await api("/api/live/peek", {});
  } catch (err) {
    if (app.live === L) { stopLive(); L.done = true; $("live-pause").disabled = true; $("live-skip").disabled = true; notify(err.message); setStatus("Stream stopped", "alert"); }
    return false;
  }
  if (app.live !== L) return false;
  L.loading = false;
  if (tele.done) {
    L.done = true;
    stopLive();
    $("live-pause").disabled = true; $("live-skip").disabled = true;
    feedPush("All recorded incidents for this environment have been replayed.", "good");
    setStatus("Replay complete", "done");
    return false;
  }
  const n = tele.services.length;
  const shift = L.tele ? L.tele.inject_unix + L.shift + L.tau + 30 - (tele.inject_unix - PRE_S) : 0;
  Object.assign(L, {
    tele, shift, tau: -PRE_S, opened: false, analysing: false, analysed: false, closed: false, endAt: null, lastBin: null,
    seen: new Array(n).fill(false), first: [], incStep: null, pending: null,
    analysisAt: Math.max(ANALYSIS_S, tele.detect_s ?? ANALYSIS_S),
    worst: tele.t.map((_, k) => Math.max(0, ...tele.ratio.map((r) => r[k] ?? 0))),
  });
  buildTiles();
  feedPush(`Recording ${tele.recording} of ${tele.total}: monitoring ${n} services`, "info");
  setStatus(`Monitoring · ${systemName()}`, "live");
  renderLive();
  return true;
}

function liveTick() {
  const L = app.live;
  if (!L || !L.tele || L.loading) return;
  L.tau = Math.min(L.tau + (Number($("speed").value) * TICK_MS) / 1000, L.tele.end_s);
  advanceLive();
}

function advanceLive() {
  const L = app.live, T = L.tele;
  const fresh = [];
  T.confirmed.forEach((c, i) => { if (c !== null && c <= L.tau && !L.seen[i]) { L.seen[i] = true; fresh.push(i); } });
  if (fresh.length) {
    const names = fresh.map((i) => T.services[i]);
    if (!L.opened) openIncident(names);
    else feedPush(`${listNames(names)} ${names.length === 1 ? "is" : "are"} now anomalous`, "warn");
  }
  if (!L.analysing && !L.analysed && L.tau >= L.analysisAt) {
    if (!L.opened) openIncident([]);
    L.analysing = true;
    L.pending = analyseLive().catch((e) => { L.analysing = false; if (app.live !== L) return; stopLive(); L.done = true; $("live-pause").disabled = true; $("live-skip").disabled = true; feedPush(`Analysis failed: ${esc(e.message)}`, "crit"); notify(e.message); setStatus("Stream stopped", "alert"); });
  }
  if (L.analysed) followPropagation();
  if (L.analysed && !L.closed && L.tau >= L.endAt) closeIncident();
  if (!L.analysed && !L.analysing && L.tau >= T.end_s) closeIncident();
  renderLive();
}

function openIncident(services) {
  const L = app.live;
  L.opened = true;
  L.first = services;
  L.incStep = (app.state ? app.state.position : 0) + 1;
  stopPropPlay();
  app.incident = null; app.prop = null; app.forensics = null;
  setIdleState(false);
  $("incident-workspace").hidden = true;
  livePanels("Collecting telemetry for AI root cause analysis…");
  clearIncidentPanels();
  $("ih-id").textContent = incidentId(L.incStep);
  feedPush(`<b>${incidentId(L.incStep)}</b> opened: anomaly on ${services.length ? listNames(services) : "monitored services"}`, "crit");
  setStatus(`Incident open · ${incidentId(L.incStep)}`, "alert");
}

async function analyseLive() {
  const L = app.live;
  const { incident, state } = await api("/api/next", {});
  if (app.live !== L) return;
  app.state = state;
  if (!incident) { L.analysing = false; return; }
  app.incident = incident;
  $("incident-workspace").hidden = false;
  renderState();
  renderIncident();
  await Promise.all([loadPropagation(), loadForensics(L.analysisAt)]);
  if (app.live !== L) return;
  const P = app.prop;
  if (P) app.propBase = Math.max(0, Math.min(Math.floor((L.analysisAt - P.t0) / P.bin_s), P.forecasts.length - 1));
  L.analysed = true; L.analysing = false;
  L.endAt = Math.min(L.tele.end_s, Math.max(L.analysisAt + 60, P ? P.t0 + P.horizon_s : L.analysisAt + 120));
  followPropagation(true);
  renderAllIncidentViews();
  const sum = getIncidentSummary();
  feedPush(`Root cause: <b>${esc(sum.root)}</b> (${pct(sum.conf)}) · ${incident.verdict === "NOVEL" ? "<b>New failure class</b>" : `matches <b>${esc(nice(incident.verdict))}</b>`}`, "good");
}

function followPropagation(force = false) {
  const L = app.live, P = app.prop;
  if (!P || app.propTimer) return;
  const t = Math.max(0, Math.min(Math.floor((L.tau - P.t0) / P.bin_s) * P.bin_s, Number($("prop-time").max)));
  if (!force && t === L.lastBin) return;
  L.lastBin = t;
  $("prop-time").value = t;
  renderPropagation();
  renderSituation();
  renderExecutive();
  renderBlastAnalytics();
  renderForensicTimeline();
  if (app.incident) lineChart($("series"), clipSeries(app.incident.series));
}

function closeIncident() {
  const L = app.live;
  L.closed = true;
  const affected = L.seen.filter(Boolean).length;
  feedPush(`<b>${incidentId(L.incStep)}</b> closed · ${affected} service${affected === 1 ? "" : "s"} affected in total`, "info");
  setStatus(`Monitoring · ${systemName()}`, "live");
  if (app.incident) { renderSituation(); renderForensicTimeline(); }
  if (L.guided) { setStatus("Walkthrough complete", "done"); return; }
  L.loading = true;
  setTimeout(() => { if (app.live === L) loadRecording(); }, 2500);
}

async function skipLive() {
  const L = app.live;
  if (!L || !L.tele || L.loading || L.analysing) return;
  const alert = L.tele.detect_s ?? L.analysisAt;
  if (!L.opened) L.tau = L.tau < alert - 10 ? alert - 10 : alert;
  else if (!L.analysed) L.tau = Math.max(L.tau, L.analysisAt);
  else if (!L.closed) L.tau = Math.max(L.tau, L.endAt);
  advanceLive();
  if (L.pending) await L.pending;
}

/* ======================= GUIDED WALKTHROUGH ======================= */
const DEMO_SCENARIO = "re2:tt:fold1";

function endDemo() {
  if (app.live?.guided) app.live.guided = false;
  $("demo-panel").hidden = true;
  document.body.classList.remove("guided");
}

async function beginDemo() {
  if (app.busy) return;
  setMode("live");
  $("scenario").value = DEMO_SCENARIO;
  describeScenario();
  if ($("truth").checked) $("truth").click();
  $("demo").disabled = true;
  $("demo-next").disabled = true;
  document.body.classList.add("guided");
  $("demo-panel").hidden = false;
  $("demo-stage").textContent = "Loading Train Ticket incident";
  $("demo-detail").textContent = "";
  $("demo-results").replaceChildren();
  try {
    if (!await startScenario()) throw Error("Could not start the recording.");
    app.propLive = $("prop-live").checked = false;
    await startLive(true);
    const L = app.live;
    if (L.tele?.detect_s == null) throw Error("This recording has no confirmed alert.");
    L.tau = L.tele.detect_s;
    advanceLive();
    $("demo-stage").textContent = "1 / 3 · First confirmed alert";
    $("demo-detail").textContent = `${liveClock(L.tau)} · anomaly detected on ${L.first.join(", ")}`;
    setStatus("Paused · alert", "alert");
    $("demo-next").textContent = "Show diagnosis";
    $("demo-next").disabled = false;
  } catch (err) {
    $("demo-stage").textContent = "Walkthrough unavailable";
    $("demo-detail").textContent = err.message;
  } finally {
    $("demo").disabled = false;
  }
}

async function advanceDemo() {
  const L = app.live;
  if (!L?.guided || L.closed) return;
  $("demo-next").disabled = true;
  try {
    if (!L.demoForecast) {
      L.tau = L.analysisAt;
      advanceLive();
      await L.pending;
      if (!app.prop) throw Error("No forecast available.");
      L.demoForecast = propState(L.lastBin);
      L.demoIssued = L.lastBin;
      const ranks = app.incident.ranking.learned || [];
      $("demo-stage").textContent = "2 / 3 · AI Root Cause & Blast Radius Forecast";
      $("demo-detail").textContent = "Top candidates: " + ranks.slice(0, 3).map((r, i) => `${i + 1}. ${r.service}`).join(" · ") + ` | Forecast fixed at +${L.demoIssued} s`;
      setStatus("Paused · diagnosed");
      $("demo-next").textContent = "Show outcome";
      $("demo-next").disabled = false;
      return;
    }
    L.tau = L.endAt;
    advanceLive();
    const rows = L.demoForecast.filter((n) => !n.root && !n.hit).map((n) => {
      const observed = n.actual !== null && n.actual <= Math.min(app.prop.horizon_s, L.tau - app.prop.t0);
      const expected = n.p >= 0.5;
      return { n, observed, expected };
    }).filter((r) => r.observed || r.expected);
    $("demo-stage").textContent = "3 / 3 · Forecast vs Observed Outcome";
    $("demo-detail").textContent = "Impacts arriving after the forecast was issued (seconds from forecast start).";
    $("demo-results").innerHTML = rows.length ? tableHtml([
      { label: "Service", get: (r) => r.n.service },
      { label: "Forecast", get: (r) => r.expected && r.n.q50 !== null ? `+${r.n.q50} s` : "--" },
      { label: "Observed", get: (r) => r.observed ? `+${r.n.actual} s` : "--" },
      { label: "Timing error", get: (r) => r.observed && r.expected && r.n.q50 !== null ? `${r.n.q50 - r.n.actual} s` : "--" },
      { label: "Outcome", get: (r) => r.observed ? (r.expected ? "Hit" : "Missed") : "False alarm" },
    ], rows) : "No new impacts were predicted or observed.";
    $("demo-next").textContent = "Complete";
  } catch (err) {
    $("demo-detail").textContent = err.message;
  }
}

/* ---------- Fleet Health (Live) ---------- */
function sampleIndex(T, tau) {
  let lo = 0, hi = T.t.length - 1;
  if (tau <= T.t[0]) return 0;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (T.t[mid] <= tau) lo = mid; else hi = mid - 1; }
  return lo;
}

function buildTiles() {
  const L = app.live, T = L.tele;
  const order = T.services.map((_, i) => i).sort((a, b) => shortName(T.services[a]).localeCompare(shortName(T.services[b])));
  $("tiles").innerHTML = order.map((i) => `<div class="tile ok" data-i="${i}"><b>${esc(shortName(T.services[i]))}</b><i></i></div>`).join("");
  L.tiles = [];
  $("tiles").querySelectorAll(".tile").forEach((tile) => { L.tiles[Number(tile.dataset.i)] = { el: tile, bar: tile.querySelector("i"), cls: "ok" }; });
}

function renderLive() {
  const L = app.live;
  if (!L || !L.tele) return;
  const T = L.tele, k = sampleIndex(T, L.tau);
  let anomalous = 0;
  T.services.forEach((service, i) => {
    const tile = L.tiles[i], r = T.ratio[i][k];
    const bad = T.confirmed[i] !== null && T.confirmed[i] <= L.tau;
    anomalous += bad;
    const cls = r === null ? "nodata" : bad ? "bad" : r >= 0.8 ? "warm" : "ok";
    if (tile.cls !== cls) { tile.el.className = `tile ${cls}`; tile.cls = cls; }
    tile.bar.style.width = `${Math.min(100, ((r ?? 0) / 1.5) * 100)}%`;
    tile.el.dataset.tip = `${service}\nanomaly level ${r === null ? "no data" : fmt(r)} (1.0 = alert)` +
      (bad ? `\nanomalous since ${liveClock(T.confirmed[i])}` : "");
  });
  $("health-sub").textContent = `${liveClock(L.tau)} · ${$("speed").value}× replay · ${T.services.length} services · ` +
    `${anomalous ? `${anomalous} anomalous` : "all healthy"}`;
  healthChart(L, k);
  if (L.opened && !L.analysed) renderLiveHeader();
}

function healthChart(L, k) {
  const T = L.tele, box = $("health-chart");
  const W = Math.max(280, box.clientWidth || 440), H = 116, Lp = 30, R = 10, Tp = 8, B = 20;
  const x1 = Math.max(L.tau, T.t[0] + 60), x0 = x1 - 300;
  const pts = [];
  for (let j = 0; j <= k; j++) if (T.t[j] >= x0) pts.push([T.t[j], Math.min(L.worst[j], 8)]);
  const top = Math.max(1.5, ...pts.map((p) => p[1])) * 1.1;
  const x = (t) => Lp + ((t - x0) / (x1 - x0)) * (W - Lp - R);
  const y = (v) => Tp + (1 - v / top) * (H - Tp - B);
  const root = svg(W, H);
  [0, 1, Math.floor(top)].filter((v, i, a) => a.indexOf(v) === i && v <= top).forEach((v) => {
    el("line", { x1: Lp, x2: W - R, y1: y(v), y2: y(v), class: "grid-line" }, root);
    text(root, Lp - 6, y(v) + 3, v, { class: "axis-text", "text-anchor": "end" });
  });
  el("line", { x1: Lp, x2: W - R, y1: y(1), y2: y(1), stroke: "var(--critical)", "stroke-width": 1.5, "stroke-dasharray": "5 4" }, root);
  if (pts.length > 1) {
    const line = pts.map((p, i) => `${i ? "L" : "M"}${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join(" ");
    el("path", { d: `${line} L${x(pts[pts.length - 1][0]).toFixed(1)},${y(0)} L${x(pts[0][0]).toFixed(1)},${y(0)} Z`, fill: "var(--primary)", "fill-opacity": 0.14 }, root);
    el("path", { d: line, fill: "none", stroke: "var(--primary)", "stroke-width": 2, "stroke-linejoin": "round" }, root);
  }
  if (L.opened && T.detect_s !== null && T.detect_s >= x0) {
    el("line", { x1: x(T.detect_s), x2: x(T.detect_s), y1: Tp, y2: H - B, stroke: "var(--critical)", "stroke-width": 1.5 }, root);
  }
  [x0, (x0 + x1) / 2, x1].forEach((t, i) => text(root, x(t), H - 5, liveClock(Math.round(t)), { class: "axis-text", "text-anchor": ["start", "middle", "end"][i] }));
  box.replaceChildren(root);
}

function renderLiveHeader() {
  const L = app.live;
  const affected = L.seen.filter(Boolean).length;
  const start = L.tele.detect_s ?? L.tau, done = Math.min(1, Math.max(0, (L.tau - start) / Math.max(1, L.analysisAt - start)));
  $("ih-title").textContent = `Triaging anomaly (${Math.round(100 * done)}%) · ${affected} service${affected === 1 ? "" : "s"} anomalous`;
}

/* ======================= MODEL VALIDATION ======================= */
const SYSTEM_NAMES = { ob: "Online Boutique", ss: "Sock Shop", tt: "Train Ticket" };
const SYSTEM_SHORT = { ob: "Online Boutique (12)", ss: "Sock Shop", tt: "Train Ticket (~70)" };
const METHOD_COLORS = { "Mem-RCA": "var(--s1)", anchor: "var(--s2)", "global max": "var(--s3)", "global mean": "var(--s4)" };

function groupedColumns(container, groups, series, { domain = [0, 1], format = (v) => fmt(v), refLine = null, refLabel = "", labelSeries = null } = {}) {
  const W = Math.max(320, container.clientWidth || 560), H = 240, L = 34, R = 8, T = 16, B = 30;
  const y = (v) => T + (1 - (v - domain[0]) / (domain[1] - domain[0])) * (H - T - B);
  const root = svg(W, H);
  for (let k = 0; k <= 4; k++) {
    const v = domain[0] + ((domain[1] - domain[0]) * k) / 4;
    el("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "grid-line" }, root);
    text(root, L - 6, y(v) + 3, format(v), { class: "axis-text", "text-anchor": "end" });
  }
  const gw = (W - L - R) / groups.length, bw = Math.min(26, (gw - 24) / series.length - 2);
  groups.forEach((g, gi) => {
    const start = L + gi * gw + (gw - series.length * (bw + 2)) / 2;
    series.forEach((s, si) => {
      const v = s.values[gi];
      if (v === null || v === undefined || Number.isNaN(v)) return;
      const x = start + si * (bw + 2);
      el("path", { d: columnPath(x, y(domain[0]), y(Math.max(domain[0], v)), bw), fill: s.color, "data-tip": `${g.label}\n${s.name}: ${format(v)}` }, root);
      if (labelSeries === s.name) text(root, x + bw / 2, y(v) - 5, format(v), { class: "label-text", "text-anchor": "middle", "font-weight": 600 });
    });
    text(root, L + gi * gw + gw / 2, H - 10, g.label, { class: "axis-text", "text-anchor": "middle" });
  });
  if (refLine !== null) {
    el("line", { x1: L, x2: W - R, y1: y(refLine), y2: y(refLine), stroke: "var(--ink-3)", "stroke-dasharray": "4 4", "stroke-width": 1 }, root);
    text(root, W - R, y(refLine) - 4, refLabel, { class: "axis-text", "text-anchor": "end" });
  }
  const legend = document.createElement("div");
  legend.className = "legend";
  legend.innerHTML = series.map((s) => `<span><span class="swatch" style="background:${s.color}"></span>${esc(s.name)}</span>`).join("");
  container.replaceChildren(legend, root);
}

function tableHtml(columns, rows) {
  return `<table><thead><tr>${columns.map((c) => `<th class="${c.num ? "num" : ""}">${esc(c.label)}</th>`).join("")}</tr></thead><tbody>` +
    rows.map((r) => `<tr>${columns.map((c) => `<td class="${c.num ? "num" : ""}">${esc(c.get(r))}</td>`).join("")}</tr>`).join("") + "</tbody></table>";
}

function evidenceCard(title, takeaway) {
  const card = document.createElement("article");
  card.className = "card ev-card";
  card.innerHTML = `<h2>${esc(title)}</h2><p class="takeaway">${takeaway}</p><div class="chart"></div>`;
  $("evidence").appendChild(card);
  return card;
}

async function loadEvidence() {
  const ev = await api("/api/evidence");
  $("evidence").replaceChildren();
  const systems = ["ob", "ss", "tt"];
  const groups = systems.map((s) => ({ key: s, label: SYSTEM_SHORT[s] }));
  const roleSeries = (rows, mapping, metric = "auroc") => Object.entries(mapping).map(([name, role]) => ({
    name, color: METHOD_COLORS[name], values: systems.map((s) => (rows.find((r) => r.system === s && r.role === role) || {})[metric] ?? null),
  }));

  if (ev.re1) {
    const series = roleSeries(ev.re1, { "Mem-RCA": "Mem-RCA", anchor: "baseline anchor", "global max": "baseline global_max", "global mean": "baseline global_mean" });
    const card = evidenceCard("RE1 · Independent suite (held-out fault types)", "Leave-one-fault-type-out validation across 3 microservice applications.");
    groupedColumns(card.querySelector(".chart"), groups, series, { refLine: 0.5, refLabel: "chance", labelSeries: "Mem-RCA" });
    card.insertAdjacentHTML("beforeend", `<details><summary>Table view</summary>${tableHtml([
      { label: "System", get: (r) => SYSTEM_NAMES[r.system] }, { label: "Method", get: (r) => r.role },
      { label: "AUROC", num: true, get: (r) => fmt(r.auroc) }, { label: "OSCR", num: true, get: (r) => fmt(r.oscr) },
      { label: "Unseen flagged", num: true, get: (r) => pct(r.unseen_flagged_novel) },
    ], ev.re1)}</details>`);
  }
  if (ev.re3) {
    const series = roleSeries(ev.re3, { "Mem-RCA": "Mem-RCA", anchor: "baseline anchor", "global max": "baseline global_max", "global mean": "baseline global_mean" });
    const card = evidenceCard("RE3 · Unseen code-level faults", "Resource-fault memory detecting previously unseen code-level bugs.");
    groupedColumns(card.querySelector(".chart"), groups, series, { refLine: 0.5, refLabel: "chance", labelSeries: "Mem-RCA" });
    card.insertAdjacentHTML("beforeend", `<details><summary>Table view</summary>${tableHtml([
      { label: "System", get: (r) => SYSTEM_NAMES[r.system] }, { label: "Method", get: (r) => r.role },
      { label: "AUROC", num: true, get: (r) => fmt(r.auroc) }, { label: "Flagged NOVEL", num: true, get: (r) => pct(r.unseen_flagged_novel) },
      { label: "Known kept", num: true, get: (r) => pct(r.known_accepted) },
    ], ev.re3)}</details>`);
  }
  if (ev.re2_memrca) {
    const series = roleSeries(ev.re2_memrca, { "Mem-RCA": "Mem-RCA", anchor: "E2 anchor", "global max": "E2 global_max", "global mean": "E2 global_mean" });
    const card = evidenceCard("RE2 · Two unseen fault types (development)", "Mean over 3 seeds × 3 folds.");
    groupedColumns(card.querySelector(".chart"), groups, series, { refLine: 0.5, refLabel: "chance", labelSeries: "Mem-RCA" });
  }
  for (const [suite, title] of [["re3", "PropagationNet · RE3 forecast (confirmatory)"], ["re2", "PropagationNet · RE2 forecast (development)"]]) {
    const rows = ev[`propagation_${suite}`];
    if (!rows) continue;
    const split = suite === "re2" ? "rep-CV" : "RE3 (confirmatory)";
    const pick = (m, s, key) => (rows.find((r) => r.split === split && r.method === m && r.system === s) || {})[key] ?? null;
    const methods = { PropagationNet: "PropagationNet", memory: "memory", "graph table": "graph table", "all at once": "all at once" };
    const series = Object.entries(methods).map(([name, m], i) => ({ name, color: `var(${SERIES[i]})`, values: systems.map((s) => pick(m, s, "auroc")) }));
    const card = evidenceCard(title, `Pooled C-index: PropagationNet ${fmt(pick("PropagationNet", "all", "c_index"))} vs graph table ${fmt(pick("graph table", "all", "c_index"))}.`);
    groupedColumns(card.querySelector(".chart"), groups, series, { refLine: 0.5, refLabel: "chance", labelSeries: "PropagationNet" });
  }
  if (ev.service_holdout) {
    const methods = { "Learned localiser": "learned_head", "Metric shift, all services": "shift_all_services", "No telemetry": "no_telemetry_prior" };
    const unseen = ev.service_holdout.filter((r) => r.status === "unseen_root");
    const series = Object.entries(methods).map(([name, m], i) => ({ name, color: `var(${SERIES[i]})`, values: systems.map((s) => (unseen.find((r) => r.system === s && r.method === m) || {}).hit_at_1 ?? null) }));
    const card = evidenceCard("Service hold-out · unseen root services", "Hit@1 when the failing service was never a root during training.");
    groupedColumns(card.querySelector(".chart"), groups, series, { labelSeries: "Learned localiser" });
  }
}

function renderPipeline() {
  const steps = [
    ["Telemetry", "Per-service metrics, logs and traces around the alert."],
    ["Root localiser", "LSTM encoders + directed graph attention rank likely roots."],
    ["Signature", "Origin metric shifts + downstream symptoms as one vector."],
    ["Pattern memory", "Nearest-neighbour similarity vs threshold tau decides known vs novel."],
    ["Zero-retrain enroll", "Novel incidents cluster; engineers name and enroll in one click."],
    ["Blast forecast", "PropagationNet predicts which services fail next and when."],
  ];
  $("pipeline").innerHTML = steps.map(([title, body], i) => `<div class="step"><div class="num">0${i + 1}</div><b>${title}</b><p>${body}</p></div>`).join("");
}

async function loadOverview() {
  let ev;
  try { ev = await api("/api/evidence"); } catch (_) { $("bignums").innerHTML = ""; return; }
  const cards = [];
  const tt = (ev.re3 || []).find((r) => r.system === "tt" && r.role === "Mem-RCA");
  if (tt) {
    cards.push([fmt(tt.auroc), "Unseen failure AUROC", "Code-level faults never seen before on the 69-service app."]);
    cards.push([pct(tt.unseen_flagged_novel), "Novel faults caught", `While ${pct(tt.known_accepted)} of familiar faults are still recognised.`]);
  }
  const prop = ev.propagation_re3 || [];
  const pn = prop.find((r) => r.method === "PropagationNet" && r.system === "all");
  const gt = prop.find((r) => r.method === "graph table" && r.system === "all");
  if (pn && gt) cards.push([fmt(pn.c_index), "Impact ordering (C-index)", `PropagationNet vs ${fmt(gt.c_index)} for a per-hop table.`]);
  const hold = ev.service_holdout || [];
  const mean = (status, method) => {
    const rows = hold.filter((r) => r.status === status && r.method === method);
    return rows.length ? rows.reduce((a, r) => a + r.hit_at_1, 0) / rows.length : null;
  };
  const seen = mean("seen_root", "learned_head"), unseen = mean("unseen_root", "learned_head");
  if (seen !== null && unseen !== null) {
    cards.push([`${pct(seen)} → ${pct(unseen)}`, "Held-out root audit", "Measured localiser drop when the failing service was never a root in training.", true]);
  }
  $("bignums").innerHTML = cards.map(([num, what, how, warn]) =>
    `<div class="bignum"><div class="num ${warn ? "warnc" : ""}">${esc(num)}</div><div class="what">${esc(what)}</div><div class="how">${esc(how)}</div></div>`).join("");
}

/* ======================= NAVIGATION & WIRING ======================= */
const VIEW_LABELS = { console: "Overview", blast: "Blast Radius", memory: "Pattern Memory", telemetry: "Telemetry", evidence: "Benchmarks" };
function switchView(view) {
  document.querySelectorAll(".sb-item").forEach((t) => { const on = t.dataset.view === view; t.classList.toggle("active", on); t.setAttribute("aria-selected", on); });
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${view}`));
  if ($("bc-page")) $("bc-page").textContent = VIEW_LABELS[view] || view;
  if (view === "evidence") loadEvidence().catch((e) => { $("evidence").innerHTML = `<p class="pending">${esc(e.message)}</p>`; });
  if (view === "memory" && app.state) requestAnimationFrame(() => { renderMap(); if (app.incident) gauge($("gauge"), app.incident.familiarity, app.incident.tau, app.incident.verdict === "NOVEL"); });
  if (view === "blast" && app.prop) requestAnimationFrame(() => renderPropagation());
  if (view === "console") {
    requestAnimationFrame(() => {
      if (app.incident) { renderIncident(); renderExplainability(); }
      if (app.prop) { renderPropagation(); renderBlastAnalytics(); }
      renderLive();
    });
  }
}

function initTheme() {
  let saved = null;
  try { saved = localStorage.getItem("memrca-snow-theme"); } catch (_) { /* ignore */ }
  document.documentElement.dataset.theme = saved || "light";
  $("theme").addEventListener("click", () => {
    const cur = document.documentElement.dataset.theme || "light";
    const next = cur === "light" ? "dark" : "light";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("memrca-snow-theme", next); } catch (_) { /* ignore */ }
    if (app.state) renderState();
    if (app.incident) renderIncident();
    if (app.prop) renderPropagation();
    renderLive();
  });
}

document.querySelectorAll(".sb-item[data-view]").forEach((t) => t.addEventListener("click", () => switchView(t.dataset.view)));
document.querySelectorAll("[data-ctab]").forEach((btn) => btn.addEventListener("click", () => {
  const k = btn.dataset.ctab;
  document.querySelectorAll("[data-ctab]").forEach((b) => b.classList.toggle("active", b.dataset.ctab === k));
  document.querySelectorAll("[data-cpane]").forEach((p) => p.classList.toggle("active", p.dataset.cpane === k));
  requestAnimationFrame(() => {
    if (k === "telemetry" && app.incident) {
      const chosen = (app.incident.all_series || []).find((m) => m.metric === app.selectedMetric) || app.incident.series;
      lineChart($("series"), clipSeries(chosen));
    }
    if (k === "spread" && app.prop) renderBlastAnalytics();
    if (k === "topology" && app.prop) renderPropagation();
  });
}));
document.querySelectorAll("[data-env-prefix]").forEach((btn) => btn.addEventListener("click", async () => {
  const match = app.scenarios.find((s) => s.id.startsWith(btn.dataset.envPrefix));
  if (!match) return;
  document.querySelectorAll("[data-env-prefix]").forEach((b) => b.classList.toggle("active", b === btn));
  $("scenario").value = match.id;
  describeScenario();
  if (app.mode === "step") {
    await startScenario();
    await nextIncident();
    if (app.prop) { $("prop-time").value = Math.min(60, Number($("prop-time").max)); renderPropagation(); renderAllIncidentViews(); }
  } else await restartLive();
}));
$("toggle-left").addEventListener("click", () => $("shell").classList.toggle("hide-left"));
$("toggle-right").addEventListener("click", () => $("shell").classList.toggle("hide-right"));
document.querySelectorAll("[data-obs]").forEach((btn) => btn.addEventListener("click", () => {
  const key = btn.dataset.obs;
  document.querySelectorAll("[data-obs]").forEach((b) => b.classList.toggle("active", b.dataset.obs === key));
  document.querySelectorAll("[data-pane]").forEach((p) => p.classList.toggle("active", p.dataset.pane === key));
}));
/* Live mode: a new system or threshold starts a new session, so the stream restarts with it. */
async function restartLive() {
  const streaming = Boolean(app.live);
  endDemo();
  stopLive();
  app.live = null;
  if (await startScenario() && streaming) await startLive();
}
$("threshold").addEventListener("change", () => (app.mode === "live" ? restartLive() : startScenario()));
$("scenario").addEventListener("change", async () => {
  describeScenario();
  if (app.mode === "step") {
    await startScenario();
    await nextIncident();
    if (app.prop) { $("prop-time").value = Math.min(60, Number($("prop-time").max)); renderPropagation(); renderAllIncidentViews(); }
  } else await restartLive();
});
$("settings-toggle").addEventListener("click", () => {
  const drawer = $("settings-drawer");
  const open = drawer.hidden;
  drawer.hidden = !open;
  $("settings-toggle").setAttribute("aria-expanded", String(open));
});
$("demo").addEventListener("click", beginDemo);
$("demo-next").addEventListener("click", advanceDemo);
$("demo-close").addEventListener("click", endDemo);
$("start").addEventListener("click", async () => {
  endDemo();
  stopLive();
  await startScenario();
  if (app.mode === "live" && app.state) await startLive();
});
document.querySelectorAll("[data-mode]").forEach((b) => b.addEventListener("click", () => { if (b.dataset.mode !== app.mode) setMode(b.dataset.mode); }));
$("live-pause").addEventListener("click", () => (app.live && app.live.timer ? pauseLive() : resumeLive()));
$("live-skip").addEventListener("click", skipLive);
$("speed").addEventListener("change", renderLive);
$("next").addEventListener("click", nextIncident);
$("play").addEventListener("click", togglePlay);
$("prop-play").addEventListener("click", togglePropPlay);
$("prop-time").addEventListener("input", () => { stopPropPlay(); stopPlay(); pauseLive(); renderPropagation(); renderSituation(); renderExecutive(); renderBlastAnalytics(); renderForensicTimeline(); });
$("prop-live").addEventListener("change", (e) => { app.propLive = e.target.checked; renderPropagation(); renderSituation(); renderBlastAnalytics(); });
$("prop-all").addEventListener("click", () => { app.propAll = !app.propAll; renderPropagation(); });
document.querySelectorAll("[data-pview]").forEach((b) => b.addEventListener("click", () => { app.propView = b.dataset.pview; renderPropagation(); }));
$("truth").addEventListener("change", (e) => {
  app.showTruth = e.target.checked;
  if (app.state) renderState();
  if (app.incident) renderIncident();
  if (app.prop) renderPropagation();
});

let resizeTimer = null;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    if (app.state) renderMap();
    if (app.incident) renderIncident();
    if (app.prop) { renderPropagation(); renderBlastAnalytics(); }
    renderLive();
    if ($("view-evidence").classList.contains("active")) loadEvidence();
  }, 200);
});

async function autostart() {
  const q = new URLSearchParams(location.search);
  if (q.get("theme")) document.documentElement.dataset.theme = q.get("theme");
  if (q.get("view")) switchView(q.get("view"));
  if (!q.get("scenario")) {
    /* Auto-load the first recorded incident so the full Incident Command dashboard is immediately visible */
    if (app.scenarios.length) {
      setMode("step");
      await startScenario();
      await nextIncident();
      if (app.prop) {
        $("prop-time").value = Math.min(60, Number($("prop-time").max));
        renderPropagation();
        renderAllIncidentViews();
      }
    }
    return;
  }
  if (!q.get("view")) switchView("console");
  $("scenario").value = q.get("scenario");
  describeScenario();
  if (q.get("live")) {
    if (q.get("speed")) $("speed").value = q.get("speed");
    await startScenario();
    await startLive();
    for (let i = 0; i < Number(q.get("skip") || 0); i++) await skipLive();
    if (q.get("pause")) pauseLive();
    return;
  }
  setMode("step");
  await startScenario();
  for (let i = 0; i < Number(q.get("steps") || 0); i++) {
    await nextIncident();
    if (q.get("enrol") && app.state.candidates.length) {
      const c = app.state.candidates[0];
      await enrol(c.id, `${c.signature[0]}-fault`);
    }
  }
  if (q.get("truth")) { $("truth").checked = true; $("truth").dispatchEvent(new Event("change")); }
  if (q.get("plive")) { $("prop-live").checked = true; app.propLive = true; }
  if (q.get("ptime")) {
    await loadPropagation();
    $("prop-time").value = q.get("ptime");
    renderPropagation();
  }
}

["incident", "verdict", "prop"].forEach((k) => { EMPTY[k] = $(`${k}-empty`).innerHTML; });
initTheme();
loadOverview();
renderPipeline();
loadScenarios().then(autostart).catch((e) => { $("scenario-desc").textContent = `Could not reach the console server: ${e.message}`; });
