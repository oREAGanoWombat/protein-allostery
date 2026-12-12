/* Allosteric chaperone explorer - front end.
   Reads only what the pipeline wrote. No science is computed here. */

const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];
const STAGES = ["setup", "ddg", "tensor", "dual", "ml", "validate"];
const FOCAL = "#1f4e79", SOFT = "#9db4c8", ALARM = "#c1352b", GREY = "#6e6e6e";
const ARCH_COLS = [FOCAL, SOFT, GREY, "#8a6d1f", "#2e7d4f", "#7a4b8a"];

let pdbFile = null, jobId = null, R = null, viewer = null, pdbText = "";
let siteRescue = {}, watchSites = [], ssPair = [];

/* ===================== upload ===================== */
const drop = $("#drop");
drop.addEventListener("click", e => { if (e.target.tagName !== "BUTTON") $("#pdbfile").click(); });
$("#browse").onclick = () => $("#pdbfile").click();
["dragenter", "dragover"].forEach(e => drop.addEventListener(e, ev => {
  ev.preventDefault(); drop.classList.add("over");
}));
["dragleave", "drop"].forEach(e => drop.addEventListener(e, ev => {
  ev.preventDefault(); drop.classList.remove("over");
}));
drop.addEventListener("drop", ev => { if (ev.dataTransfer.files[0]) setFile(ev.dataTransfer.files[0]); });
$("#pdbfile").onchange = e => { if (e.target.files[0]) setFile(e.target.files[0]); };

function setFile(f) {
  pdbFile = f;
  $("#filename").textContent = `${f.name}  (${(f.size / 1024).toFixed(0)} kB)`;
  $("#run").disabled = false;
  $("#setup-msg").textContent = "";
}

$("#demo").onclick = async () => {
  const msg = $("#setup-msg");
  msg.className = "msg"; msg.textContent = "Fetching 1QM2 from RCSB...";
  try {
    const r = await fetch("https://files.rcsb.org/download/1QM2.pdb");
    if (!r.ok) throw new Error(`RCSB returned ${r.status}`);
    const txt = await r.text();
    setFile(new File([txt], "1QM2.pdb", { type: "chemical/x-pdb" }));
    msg.textContent = "1QM2 loaded.";
  } catch (e) {
    msg.className = "msg err";
    msg.textContent = `Could not reach RCSB (${e.message}). Download 1QM2.pdb yourself and drop it here.`;
  }
};

/* ============ library check ============ */
if (typeof $3Dmol === "undefined" || typeof Plotly === "undefined") {
  const m = $("#setup-msg");
  m.className = "msg err";
  m.textContent = "3Dmol or Plotly did not load. Populate static/vendor/ " +
    "(see README_app.md) or connect to the internet so the CDN fallback can run.";
} else if (window.__usedCDN) {
  console.info("Using CDN copies of 3Dmol/Plotly; vendor static/vendor/ to work offline.");
}

/* ============ previous runs ============ */
async function loadPrevious() {
  let jobs = [];
  try { jobs = await (await fetch("/api/jobs")).json(); } catch (e) { return; }
  const done = jobs.filter(j => j.state === "done");
  if (!done.length) return;
  const sel = $("#prev-runs");
  sel.innerHTML = '<option value="">reopen a previous run…</option>' +
    done.map(j => `<option value="${j.job_id}">${j.label}</option>`).join("");
  $("#prev-wrap").classList.remove("hidden");
  sel.onchange = async () => {
    if (!sel.value) return;
    jobId = sel.value;
    heatDone = false;
    $("#setup-msg").className = "msg";
    $("#setup-msg").textContent = "Loading…";
    const res = await fetch(`/api/results/${jobId}`);
    if (!res.ok) { $("#setup-msg").className = "msg err";
                   $("#setup-msg").textContent = "Could not load that run."; return; }
    R = await res.json();
    $("#setup-msg").textContent = "";
    $("#progress").classList.add("hidden");
    $("#results").classList.remove("hidden");
    renderAll();
    $("#results").scrollIntoView({ behavior: "smooth", block: "start" });
  };
}
loadPrevious();

/* ===================== run ===================== */
$("#run").onclick = async () => {
  if (!pdbFile) return;
  const fd = new FormData();
  fd.append("pdb", pdbFile);
  fd.append("chain", $("#chain").value || "A");
  fd.append("watch_sites", $("#watch").value);
  fd.append("architectures", $("#architectures").value);
  fd.append("refine_top", $("#refine").value);
  fd.append("permutations", $("#perms").value);
  if ($("#fulldual").checked) fd.append("full_dual", "on");

  $("#run").disabled = true;
  $("#setup-msg").className = "msg";
  $("#setup-msg").textContent = "Starting...";

  let j;
  try {
    const res = await fetch("/api/run", { method: "POST", body: fd });
    j = await res.json();
    if (!res.ok) throw new Error(j.error || res.statusText);
  } catch (e) {
    $("#setup-msg").className = "msg err";
    $("#setup-msg").textContent = e.message;
    $("#run").disabled = false;
    return;
  }

  jobId = j.job_id;
  watchSites = j.params.watch_sites;
  $("#setup-msg").textContent = "";
  $("#progress").classList.remove("hidden");
  $("#results").classList.add("hidden");
  $("#log").textContent = "";
  $("#livefacts").innerHTML = "";
  $$("#stages li").forEach(li => li.className = "");
  $("#progress").scrollIntoView({ behavior: "smooth", block: "start" });
  listen(jobId);
};

function listen(id) {
  const es = new EventSource(`/api/stream/${id}`);
  es.onmessage = ev => {
    const d = JSON.parse(ev.data);
    if (d.type === "close") { es.close(); return; }
    if (d.type === "progress") onProgress(d);
    else if (d.type === "done") { es.close(); onDone(d.summary); }
    else if (d.type === "error") { es.close(); onError(d); }
  };
  es.onerror = () => { es.close(); log("[stream closed]"); };
}

function log(line) {
  const el = $("#log");
  el.textContent += line + "\n";
  el.scrollTop = el.scrollHeight;
}

function onProgress(d) {
  const pct = Math.round(d.fraction * 100);
  $("#bar-fill").style.width = pct + "%";
  $("#pct").textContent = pct + "%";
  $("#stage-label").textContent = d.message;
  const i = STAGES.indexOf(d.stage);
  $$("#stages li").forEach((li, k) => {
    li.className = k < i ? "done" : k === i ? "active" : "";
  });
  log(`[${String(d.t).padStart(6)}s] ${d.stage.padEnd(9)} ${d.message}`);
  if (d.extra) absorb(d.extra);
}

function fact(label, value) {
  const el = document.createElement("div");
  el.className = "fact";
  el.innerHTML = `${label} <b>${value}</b>`;
  $("#livefacts").appendChild(el);
}

function absorb(x) {
  if (x.n_residues) {
    fact("Residues", x.n_residues);
    fact("Mutations", x.n_mutations.toLocaleString());
    fact("Evaluations", (x.n_mutations * x.n_residues).toLocaleString());
  }
  if (x.disulfides) {
    fact("Disulfide", x.disulfides.length
      ? x.disulfides.map(d => `${d[0]}-${d[1]}`).join(", ") : "none found");
    ssPair = x.ss_span || [];
  }
  if (x.fiedler_separates !== undefined && x.fiedler_separates !== null)
    fact("Fiedler splits the bridge", x.fiedler_separates ? "yes" : "no");
  if (x.top_distal) fact("Top distal sites", x.top_distal.join(", "));
  if (x.site_rescue) siteRescue = x.site_rescue;
  if (x.best_pair) fact("Best pair", `${x.best_pair[0]} + ${x.best_pair[1]}`);
  if (x.cv_r2 !== undefined) fact("ML CV R²", x.cv_r2.toFixed(3));
}

function onError(d) {
  $("#stage-label").textContent = "failed";
  $("#bar-fill").style.background = ALARM;
  log("\nERROR: " + d.error + "\n" + (d.traceback || ""));
  $("#run").disabled = false;
}

async function onDone() {
  $("#bar-fill").style.width = "100%";
  $("#pct").textContent = "100%";
  $("#stage-label").textContent = "done";
  $$("#stages li").forEach(li => li.className = "done");
  $("#run").disabled = false;

  const res = await fetch(`/api/results/${jobId}`);
  R = await res.json();
  $("#results").classList.remove("hidden");
  renderAll();
  $("#results").scrollIntoView({ behavior: "smooth", block: "start" });
}

/* ===================== tabs ===================== */
$$(".tab").forEach(b => b.onclick = () => {
  $$(".tab").forEach(x => x.classList.remove("active"));
  $$(".panel").forEach(p => p.classList.add("hidden"));
  b.classList.add("active");
  $("#" + b.dataset.tab).classList.remove("hidden");
  if (b.dataset.tab === "t-structure" && viewer) viewer.resize();
  if (b.dataset.tab === "t-heat") drawHeatmap();
  if (b.dataset.tab === "t-valid") { drawTable4(); drawImportance(); }
  if (b.dataset.tab === "t-arch") drawProfiles();
});

/* ===================== render ===================== */
function renderAll() {
  const s = R.summary || {};
  siteRescue = {};
  (R.sites || []).forEach(r => siteRescue[r.res_seq] = r.mean_rescue_kcal);
  watchSites = s.watch_sites || watchSites;
  ssPair = s.disulfide_macrocycle || ssPair;

  renderArchitectures();
  renderSites();
  renderPairs();
  renderMutations();
  renderValidation();
  renderFiles();
  loadStructure();
}

/* ---------- structure ---------- */
async function loadStructure() {
  const txt = await (await fetch(`/api/structure/${jobId}`)).text();
  pdbText = txt;
  const el = $("#viewer");
  el.innerHTML = "";
  viewer = $3Dmol.createViewer(el, { backgroundColor: "white" });
  viewer.addModel(txt, "pdb");

  const sel = $("#arch-pick");
  sel.innerHTML = '<option value="">none</option>';
  (R.architectures || []).forEach((a, i) => {
    sel.innerHTML += `<option value="${i}">${a.architecture}: ${a.anchor_a} + ${a.anchor_b}</option>`;
  });
  if (R.architectures && R.architectures.length) sel.value = "0";

  paint();
  viewer.zoomTo();
  viewer.render();

  viewer.setHoverable({}, true, (atom) => {
    if (!atom) return;
    const v = siteRescue[atom.resi];
    $("#hover-info").innerHTML = `<b>${atom.resn} ${atom.resi}</b>` +
      (v === undefined ? " — not scored" :
        ` — rescue <b>${v.toFixed(4)}</b> kcal/mol`);
  }, () => { });
}

function rescueColour(resi) {
  const v = siteRescue[resi];
  if (v === undefined || v === null) return "#dfe4e8";
  const vals = Object.values(siteRescue);
  const worst = Math.min(...vals);
  if (worst >= -1e-9) return "#dfe4e8";
  const f = Math.max(0, Math.min(1, v / worst));      // 0 = none, 1 = strongest
  const r = Math.round(223 + (31 - 223) * f);
  const g = Math.round(228 + (78 - 228) * f);
  const b = Math.round(232 + (121 - 232) * f);
  return `rgb(${r},${g},${b})`;
}

function paint() {
  if (!viewer) return;
  const mode = $("#colour-mode").value;
  viewer.setStyle({}, { cartoon: { color: "#dfe4e8" } });

  if (mode === "rescue") {
    viewer.setStyle({}, { cartoon: { colorfunc: a => rescueColour(a.resi) } });
    const vals = Object.values(siteRescue);
    const worst = vals.length ? Math.min(...vals) : 0;
    legend([[`Strongest rescue (${worst.toFixed(3)})`, FOCAL], ["No rescue (0)", "#dfe4e8"]]);
  } else if (mode === "sse") {
    viewer.setStyle({}, { cartoon: { colorscheme: "ssPyMOL" } });
    legend([["Helix", "#ee2222"], ["Sheet", "#ffdd22"], ["Loop", "#cccccc"]]);
  } else if (mode === "side") {
    const [lo, hi] = ssPair.length === 2 ? ssPair : [null, null];
    viewer.setStyle({}, {
      cartoon: {
        colorfunc: a => (lo && a.resi > lo && a.resi < hi) ? FOCAL : SOFT
      }
    });
    legend([["Inside the disulfide loop", FOCAL], ["Outside", SOFT]]);
  } else {
    legend([]);
  }

  if ($("#show-watch").checked) {
    watchSites.forEach(r => viewer.addStyle({ resi: r },
      { stick: { color: ALARM, radius: 0.32 } }));
  }
  if ($("#show-ss").checked && ssPair.length === 2) {
    viewer.addStyle({ resi: ssPair }, { stick: { color: "#e3b505", radius: 0.3 } });
  }

  const pick = $("#arch-pick").value;
  if (pick !== "" && R.architectures && R.architectures[pick]) {
    const a = R.architectures[pick];
    const ra = parseInt(String(a.anchor_a).replace(/\D/g, ""), 10);
    const rb = parseInt(String(a.anchor_b).replace(/\D/g, ""), 10);
    const col = ARCH_COLS[pick % ARCH_COLS.length];
    [ra, rb].forEach(r => viewer.addStyle({ resi: r },
      { sphere: { color: col, radius: 1.7 } }));
    viewer.removeAllShapes();
    const ca = {};
    pdbText.split("\n").forEach(l => {
      if (l.startsWith("ATOM") && l.slice(12, 16).trim() === "CA") {
        const n = parseInt(l.slice(22, 26), 10);
        if (n === ra || n === rb) ca[n] = {
          x: +l.slice(30, 38), y: +l.slice(38, 46), z: +l.slice(46, 54)
        };
      }
    });
    if (ca[ra] && ca[rb]) {
      viewer.addCylinder({
        start: ca[ra], end: ca[rb], radius: 0.14,
        color: col, dashed: true, fromCap: 1, toCap: 1
      });
    }
  } else {
    viewer.removeAllShapes();
  }
  viewer.render();
}

function legend(items) {
  $("#legend").innerHTML = items.map(([t, c]) =>
    `<div><span class="swatch" style="background:${c}"></span>${t}</div>`).join("");
}

["colour-mode", "arch-pick", "show-watch", "show-ss"].forEach(id =>
  $("#" + id).addEventListener("change", paint));
$("#spin").onchange = e => { if (viewer) viewer.spin(e.target.checked ? "y" : false); };
$("#reset-view").onclick = () => { if (viewer) { viewer.zoomTo(); viewer.render(); } };

function focusResidues(a, b) {
  $$(".tab").forEach(x => x.classList.remove("active"));
  $$(".panel").forEach(p => p.classList.add("hidden"));
  document.querySelector('[data-tab="t-structure"]').classList.add("active");
  $("#t-structure").classList.remove("hidden");
  if (!viewer) return;
  viewer.resize();
  [a, b].filter(Boolean).forEach(r => viewer.addStyle({ resi: r },
    { sphere: { color: ALARM, radius: 1.5 } }));
  viewer.zoomTo({ resi: [a, b].filter(Boolean) });
  viewer.render();
}

/* ---------- architectures ---------- */
function renderArchitectures() {
  const arch = R.architectures || [];
  const t = (R.summary || {}).disulfide_hypothesis_test || {};
  const p = t.p_crossing_rescues_more;
  $("#arch-verdict").innerHTML = p === undefined || p === null
    ? "Disulfide test unavailable for this run — raise <code>refine top</code> to 300 or more."
    : `Best pair overall <b>${(R.pairs[0] || {}).label_a} + ${(R.pairs[0] || {}).label_b}</b>, ` +
    `and it ${t.best_pair_crosses ? "does" : "does <b>not</b>"} cross the disulfide. ` +
    `One-sided test that crossing pairs rescue more: <b>p = ${(+p).toFixed(3)}</b>` +
    (p > 0.05 ? " — the hypothesis is not supported on raw rescue." : ".");

  $("#arch-cards").innerHTML = arch.map((a, i) => {
    const syn = a.mean_cooperativity_kcal < 0;
    return `<div class="acard" style="border-left:3px solid ${ARCH_COLS[i % ARCH_COLS.length]}">
      <h3>${a.architecture}</h3>
      <div class="anchors">${a.anchor_a} + ${a.anchor_b}</div>
      <div style="margin-top:7px">
        <span class="tag ${a.spans_disulfide ? "cross" : "same"}">
          ${a.spans_disulfide ? "crosses the bridge" : "same side"}</span>
        ${syn ? '<span class="tag syn">synergistic</span>' : ""}
      </div>
      <dl>
        <dt>Span</dt><dd>${a.anchor_span_A} Å</dd>
        <dt>Mean rescue</dt><dd>${(+a.mean_dual_rescue_kcal).toFixed(4)}</dd>
        <dt>Best pair</dt><dd>${(+a.best_pair_rescue_kcal).toFixed(4)}</dd>
        <dt>Cooperativity</dt><dd>${(+a.mean_cooperativity_kcal).toFixed(4)}</dd>
        <dt>Strongest at</dt><dd>${a.strongest_rescued_residue}</dd>
        <dt>Pairs in cluster</dt><dd>${a.n_pairs_in_cluster}</dd>
        <dt>Crossing</dt><dd>${a.pct_cluster_crossing_disulfide}%</dd>
      </dl>
      <p class="hint" style="margin-top:10px">${a.suggested_modality}</p>
    </div>`;
  }).join("");
}

function drawProfiles() {
  const mem = R.members || [];
  if (!mem.length) return;
  const cols = Object.keys(mem[0]).filter(k => k.startsWith("rescue_at_"));
  const xs = cols.map(c => c.replace("rescue_at_", ""));
  const traces = [...new Set(mem.map(m => m.cluster))].sort().map(c => {
    const rows = mem.filter(m => m.cluster === c);
    return {
      x: xs, type: "scatter", mode: "lines+markers",
      name: `ARCH-${c + 1}`,
      line: { color: ARCH_COLS[c % ARCH_COLS.length], width: 2.5 },
      marker: { size: 8 },
      y: cols.map(k => rows.reduce((s, r) => s + (+r[k] || 0), 0) / rows.length)
    };
  });
  Plotly.newPlot("arch-profiles", traces, {
    margin: { l: 62, r: 16, t: 34, b: 48 },
    title: { text: "Mean rescue profile per architecture", font: { size: 14 }, x: 0 },
    xaxis: { title: "Responding residue" },
    yaxis: { title: "Rescue (kcal/mol)", zeroline: true },
    showlegend: true, font: { size: 12 }, paper_bgcolor: "#fff", plot_bgcolor: "#fff"
  }, { displayModeBar: false, responsive: true });
}

/* ---------- heatmap ---------- */
let heatDone = false;
async function drawHeatmap() {
  if (heatDone) return;
  const h = await (await fetch(`/api/heatmap/${jobId}`)).json();
  const lim = Math.abs(h.worst) || 1;
  Plotly.newPlot("heatmap", [{
    z: h.z, x: h.probe_sites, y: h.mutated_residues,
    type: "heatmap", colorscale: "RdBu",
    zmin: -lim, zmax: lim,
    colorbar: { title: { text: "rescue<br>(kcal/mol)", side: "right" }, thickness: 14 },
    hovertemplate: "mutated %{y}<br>probe %{x}<br>%{z:.4f} kcal/mol<extra></extra>"
  }], {
    margin: { l: 70, r: 12, t: 36, b: 72 },
    title: { text: "Mutated position vs probe site", font: { size: 14 }, x: 0 },
    xaxis: { title: "Probe site" }, yaxis: { title: "Mutated residue", autorange: "reversed" },
    font: { size: 12 }, paper_bgcolor: "#fff"
  }, { displayModeBar: false, responsive: true });
  $("#heatmap").on("plotly_click", d => {
    const p = d.points[0];
    focusResidues(p.x, p.y);
  });
  heatDone = true;
}

/* ---------- generic sortable table ---------- */
function makeTable(el, rows, cols, opts = {}) {
  if (!rows.length) { el.innerHTML = "<tbody><tr><td>No rows.</td></tr></tbody>"; return; }
  let sortKey = opts.sortKey || cols[0].k, asc = opts.asc !== false;
  function draw() {
    const sorted = [...rows].sort((a, b) => {
      const x = a[sortKey], y = b[sortKey];
      if (x === null || x === undefined) return 1;
      if (y === null || y === undefined) return -1;
      return (typeof x === "number" ? x - y : String(x).localeCompare(String(y))) * (asc ? 1 : -1);
    });
    el.innerHTML =
      "<thead><tr>" + cols.map(c =>
        `<th data-k="${c.k}">${c.t}${sortKey === c.k ? (asc ? " ▲" : " ▼") : ""}</th>`).join("") +
      "</tr></thead><tbody>" +
      sorted.slice(0, 600).map(r =>
        `<tr class="${opts.onClick ? "clickable" : ""}" data-a="${r[opts.clickA] ?? ""}" data-b="${r[opts.clickB] ?? ""}">` +
        cols.map(c => {
          let v = r[c.k];
          if (v === null || v === undefined) v = "–";
          else if (c.f) v = c.f(v, r);
          else if (typeof v === "number") v = Number.isInteger(v) ? v : v.toFixed(4);
          const cls = (c.sign && typeof r[c.k] === "number")
            ? (r[c.k] < 0 ? "neg" : "pos") : "";
          return `<td class="${cls}">${v}</td>`;
        }).join("") + "</tr>").join("") +
      "</tbody>";
    el.querySelectorAll("th").forEach(th => th.onclick = () => {
      if (sortKey === th.dataset.k) asc = !asc; else { sortKey = th.dataset.k; asc = true; }
      draw();
    });
    if (opts.onClick) el.querySelectorAll("tbody tr").forEach(tr => tr.onclick = () =>
      opts.onClick(+tr.dataset.a, +tr.dataset.b));
  }
  draw();
}

/* ---------- sites ---------- */
function renderSites() {
  const cols = [
    { k: "label", t: "Site" }, { k: "sse", t: "Element" },
    { k: "covalent_side", t: "Side" },
    { k: "mean_rescue_kcal", t: "Mean rescue", sign: true },
    { k: "pct_mutants_stabilised", t: "% mutants helped", f: v => (+v).toFixed(1) },
    { k: "mean_rescue_cys_muts", t: "Rescue, Cys muts", sign: true },
    { k: "min_dist_to_watch", t: "Å to watch set", f: v => (+v).toFixed(1) },
    { k: "burial_8A", t: "Burial" },
  ];
  const go = () => {
    const distalIds = new Set((R.distal || []).map(d => d.res_seq));
    const q = $("#site-filter").value.trim().toLowerCase();
    let rows = R.sites || [];
    if ($("#distal-only").checked) rows = rows.filter(r => distalIds.has(r.res_seq));
    if (q) rows = rows.filter(r =>
      String(r.label).toLowerCase().includes(q) || String(r.sse).toLowerCase().includes(q));
    makeTable($("#site-table"), rows, cols, {
      sortKey: "mean_rescue_kcal", asc: true,
      clickA: "res_seq", onClick: a => focusResidues(a, null)
    });
  };
  $("#distal-only").onchange = go;
  $("#site-filter").oninput = go;
  go();
}

/* ---------- pairs ---------- */
function renderPairs() {
  const cols = [
    { k: "label_a", t: "Anchor A" }, { k: "label_b", t: "Anchor B" },
    { k: "dual_rescue_kcal", t: "Dual rescue", sign: true },
    { k: "span_A", t: "Span Å", f: v => (+v).toFixed(1) },
    { k: "cross_disulfide", t: "Crosses", f: v => (v === true || v === "True") ? "yes" : "no" },
    { k: "side_a", t: "Side A" }, { k: "side_b", t: "Side B" },
  ];
  const go = () => {
    const q = $("#pair-filter").value.trim().toLowerCase();
    let rows = R.pairs || [];
    if ($("#cross-only").checked)
      rows = rows.filter(r => r.cross_disulfide === true || r.cross_disulfide === "True");
    if (q) rows = rows.filter(r =>
      (r.label_a + " " + r.label_b).toLowerCase().includes(q));
    makeTable($("#pair-table"), rows, cols, {
      sortKey: "dual_rescue_kcal", asc: true,
      clickA: "site_a", clickB: "site_b", onClick: focusResidues
    });
  };
  $("#cross-only").onchange = go;
  $("#pair-filter").oninput = go;
  go();
}

/* ---------- mutations ---------- */
function renderMutations() {
  const cols = [
    { k: "mutID", t: "Mutation" }, { k: "sse", t: "Element" },
    { k: "ddG_total", t: "ΔΔG (descriptor)", sign: true },
    { k: "ddG_disulfide", t: "Disulfide term" },
    {
      k: "breaks_disulfide", t: "Breaks SS",
      f: v => (v === true || v === "True") ? "yes" : ""
    },
    {
      k: "cys_scramble_risk", t: "Scramble risk",
      f: v => (v === true || v === "True") ? "yes" : ""
    },
    { k: "is_hgmd", t: "HGMD", f: v => v === true ? "yes" : "" },
    { k: "eris_published", t: "Eris (published)" },
  ];
  const go = () => {
    const q = $("#mut-filter").value.trim().toUpperCase();
    let rows = R.ddg || [];
    if ($("#hgmd-only").checked) rows = rows.filter(r => r.is_hgmd === true);
    if ($("#cys-only").checked) rows = rows.filter(r =>
      r.breaks_disulfide === true || r.introduces_cys === true);
    if (q) rows = rows.filter(r => String(r.mutID).toUpperCase().includes(q));
    makeTable($("#mut-table"), rows, cols, {
      sortKey: "ddG_total", asc: false,
      clickA: "res_seq", onClick: a => focusResidues(a, null)
    });
  };
  ["hgmd-only", "cys-only"].forEach(id => $("#" + id).onchange = go);
  $("#mut-filter").oninput = go;
  go();
}

/* ---------- validation ---------- */
function renderValidation() {
  const s = R.summary || {};
  const t4 = s.validation_table4 || {}, eris = s.validation_vs_eris || {},
    ml = s.ml || {}, path = s.validation_pathogenic || {};
  const card = (title, value, cls, note) =>
    `<div class="vcard"><h3 style="margin:0;font-size:13px;color:#6a737d">${title}</h3>
     <div class="big ${cls}">${value}</div><p>${note}</p></div>`;

  const rho = +t4.spearman_rho;
  $("#valid-cards").innerHTML = [
    card("vs AlloSigMA Table 4", isNaN(rho) ? "–" : "ρ = " + rho.toFixed(2),
      rho > 0.5 ? "good" : "meh",
      `${t4.n_values || 0} published values, ${Math.round(100 * (t4.sign_agreement || 0))}% sign agreement.
       A stiffening probe can only reduce fluctuations, so this model cannot reproduce
       AlloSigMA's positive Δg values — the fair comparison is the constraining subset.`),
    card("vs real Eris ΔΔG", eris.spearman_vs_eris_average ?? "–", "bad",
      `${eris.n_overlapping || 0} overlapping mutations (Supp. Table 2).
       ${eris.pct_destabilising_surrogate}% destabilising here vs
       ${eris.pct_destabilising_eris}% in Eris. The ΔΔG scan is a structural
       descriptor, not a calibrated free energy.`),
    card("ML cross-validated R²", (+ml.cv_r2).toFixed(3),
      ml.cv_r2 > 0.5 ? "good" : "meh",
      `${ml.cv_scheme || "cross-validated"}; permutation p = ${ml.perm_null_p}.
       Check the importances: if distance dominates, the model is mostly
       rediscovering proximity.`),
    card("HGMD enrichment", "p = " + (path.p_one_sided ?? "–"),
      (path.p_one_sided ?? 1) < 0.05 ? "good" : "bad",
      `Pathogenic variants median ${path.median_ddG_pathogenic}
       vs ${path.median_ddG_other} for other substitutions. Given the Eris
       benchmark, a null result here is a statement about the surrogate.`),
  ].join("");
}

function drawTable4() {
  const d = R.table4 || [];
  if (!d.length) return;
  const x = d.map(r => r.allosigma_dg_published), y = d.map(r => r.enm_dg_this_work);
  const lo = Math.min(...x, ...y) - 0.3, hi = Math.max(...x, ...y) + 0.3;
  Plotly.newPlot("t4-plot", [
    {
      x: [lo, hi], y: [lo, hi], mode: "lines", line: { color: "#bbb", dash: "dash" },
      hoverinfo: "skip", showlegend: false
    },
    {
      x, y, mode: "markers", type: "scatter", showlegend: false,
      marker: { color: FOCAL, size: 8, opacity: .75 },
      text: d.map(r => `probe ${r.probe_site} → ${r.responding_residue}`),
      hovertemplate: "%{text}<br>published %{x:.2f}<br>model %{y:.3f}<extra></extra>"
    }], {
    margin: { l: 58, r: 14, t: 34, b: 48 },
    title: { text: "Published AlloSigMA Δg vs this model", font: { size: 14 }, x: 0 },
    xaxis: { title: "AlloSigMA Δg (kcal/mol)", zeroline: true },
    yaxis: { title: "This model (kcal/mol)", zeroline: true },
    font: { size: 12 }, paper_bgcolor: "#fff", plot_bgcolor: "#fff"
  }, { displayModeBar: false, responsive: true });
}

function drawImportance() {
  const d = (R.importance || []).slice(0, 8).reverse();
  if (!d.length) return;
  Plotly.newPlot("imp-plot", [{
    x: d.map(r => r.importance), y: d.map(r => r.feature.replace(/_/g, " ")),
    type: "bar", orientation: "h", marker: { color: FOCAL }
  }], {
    margin: { l: 185, r: 14, t: 34, b: 48 },
    title: { text: "What predicts a site's rescue power", font: { size: 14 }, x: 0 },
    xaxis: { title: "Gradient-boosting importance" },
    font: { size: 12 }, paper_bgcolor: "#fff", plot_bgcolor: "#fff"
  }, { displayModeBar: false, responsive: true });
}

/* ---------- files ---------- */
function renderFiles() {
  $("#filelist").innerHTML = (R.files || []).map(f =>
    `<li><a href="/api/download/${jobId}/${encodeURIComponent(f)}" download>${f}</a></li>`
  ).join("");
}
