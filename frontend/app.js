/* AlignRx dashboard.
 *
 * No framework and no build step. The whole UI is a few hundred lines of DOM
 * updates driven by four JSON endpoints, which keeps deployment to a single
 * container and makes the data flow easy to follow.
 */

const API = "";

/* Distinct, colour-blind-tolerant palette for territories. */
const TERRITORY_COLOURS = [
  "#4da3ff", "#ff6b6b", "#3fca8b", "#ffb454", "#b48ead", "#56c8d8",
  "#e78ac3", "#a6d854", "#ffd92f", "#8da0cb", "#fc8d62", "#66c2a5",
  "#d95f02", "#7570b3", "#1b9e77", "#e7298a", "#66a61e", "#e6ab02",
  "#a6761d", "#666666", "#8dd3c7", "#fb8072", "#80b1d3", "#fdb462",
  "#b3de69", "#fccde5", "#bc80bd", "#ccebc5", "#ffed6f", "#bebada",
  "#f781bf", "#999999", "#5ab4ac", "#d8b365", "#af8dc3", "#7fbf7b",
  "#c51b7d", "#4d9221", "#762a83", "#1a9850",
];

const TIER_COLOURS = {
  "A+": "#ff5d5d", "A": "#ffa33d", "B": "#4da3ff", "C": "#5a6b7d",
};

const el = (id) => document.getElementById(id);
const fmt = (n, d = 1) =>
  n === null || n === undefined || Number.isNaN(n)
    ? "—"
    : Number(n).toLocaleString(undefined, {
        minimumFractionDigits: d, maximumFractionDigits: d,
      });
const fmtInt = (n) =>
  n === null || n === undefined ? "—" : Math.round(n).toLocaleString();

let map, pointLayer, frontierChart, importanceChart;
let lastResult = null;

/* Map -------------------------------------------------------------------- */

function initMap() {
  map = L.map("map", { preferCanvas: true, zoomControl: true }).setView([40.2, -82.8], 7);
  L.tileLayer("https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png", {
    attribution:
      '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> ' +
      '&copy; <a href="https://carto.com/attributions">CARTO</a>',
    subdomains: "abcd",
    maxZoom: 18,
  }).addTo(map);
  pointLayer = L.layerGroup().addTo(map);
}

function drawPoints(result) {
  pointLayer.clearLayers();
  const byTier = el("color-by-tier").checked;

  result.points.forEach((p) => {
    const colour = byTier
      ? TIER_COLOURS[p.tier] || "#888"
      : TERRITORY_COLOURS[p.t % TERRITORY_COLOURS.length];
    L.circleMarker([p.lat, p.lon], {
      radius: p.tier === "A+" ? 5 : p.tier === "A" ? 4 : 3,
      color: colour,
      fillColor: colour,
      fillOpacity: 0.75,
      weight: 0.5,
    })
      .bindPopup(
        `<b>${p.city}</b><br>${p.spec}<br>` +
          `Territory ${p.t + 1} &middot; Tier ${p.tier}<br>` +
          `${fmtInt(p.clm)} claims &middot; potential ${fmtInt(p.pot)}`
      )
      .addTo(pointLayer);
  });

  /* Territory centroids, sized by call load. */
  result.territories.forEach((t) => {
    const colour = TERRITORY_COLOURS[t.territory_id % TERRITORY_COLOURS.length];
    L.circleMarker([t.centroid_lat, t.centroid_lon], {
      radius: 9,
      color: "#fff",
      fillColor: colour,
      fillOpacity: 0.95,
      weight: 2,
    })
      .bindPopup(
        `<b>Territory ${t.territory_id + 1}</b><br>` +
          `${fmtInt(t.n_prescribers)} prescribers<br>` +
          `${fmtInt(t.calls_per_quarter)} calls / quarter<br>` +
          `mean drive ${fmt(t.mean_travel_km)} km &middot; max ${fmt(t.max_travel_km)} km`
      )
      .addTo(pointLayer);
  });

  el("map-note").textContent =
    `Showing ${fmtInt(result.points_shown)} of ${fmtInt(result.points_total)} ` +
    `prescribers (sampled for rendering; all metrics use every record). ` +
    `Large rings are territory centres.`;
}

/* KPIs ------------------------------------------------------------------- */

function setDelta(node, pct, lowerIsBetter = true) {
  const improved = lowerIsBetter ? pct < 0 : pct > 0;
  node.textContent = `${pct > 0 ? "+" : ""}${fmt(pct)}% vs manual`;
  node.className = "kpi-delta " + (Math.abs(pct) < 0.05 ? "" : improved ? "good" : "bad");
}

function renderKpis(r) {
  el("kpi-travel").textContent = `${fmt(r.optimized.mean_travel_km)} km`;
  setDelta(el("kpi-travel-delta"), r.delta.travel_pct, true);

  el("kpi-cv").textContent = fmt(r.optimized.workload_cv, 3);
  setDelta(el("kpi-cv-delta"), r.delta.workload_cv_pct, true);

  el("kpi-ratio").textContent = `${fmt(r.optimized.max_min_ratio, 2)}×`;
  el("kpi-ratio-sub").textContent = `manual ${fmt(r.baseline.max_min_ratio, 2)}×`;
  el("kpi-ratio-sub").className =
    "kpi-delta " +
    (r.optimized.max_min_ratio <= r.baseline.max_min_ratio ? "good" : "bad");

  el("kpi-saved").textContent = fmtInt(r.delta.total_km_saved);
}

/* Charts ----------------------------------------------------------------- */

const CHART_BASE = {
  responsive: true,
  plugins: { legend: { labels: { color: "#8b9bab", font: { size: 11 } } } },
  scales: {
    x: { ticks: { color: "#8b9bab" }, grid: { color: "#2a3644" } },
    y: { ticks: { color: "#8b9bab" }, grid: { color: "#2a3644" } },
  },
};

async function loadFrontier(k) {
  const data = await fetch(`${API}/api/frontier?k=${k}&points=7`).then((r) => r.json());
  const pts = data.curve.map((c) => ({
    x: c.workload_cv, y: c.mean_travel_km, tol: c.tolerance,
  }));

  const cfg = {
    type: "scatter",
    data: {
      datasets: [
        {
          label: "Optimised alignments",
          data: pts,
          backgroundColor: "#4da3ff",
          pointRadius: 6,
          showLine: true,
          borderColor: "#2b6cb0",
          tension: 0.25,
        },
        {
          label: "Manual baseline",
          data: [{ x: data.baseline.workload_cv, y: data.baseline.mean_travel_km }],
          backgroundColor: "#ff6b6b",
          pointRadius: 9,
          pointStyle: "triangle",
        },
      ],
    },
    options: {
      ...CHART_BASE,
      plugins: {
        ...CHART_BASE.plugins,
        tooltip: {
          callbacks: {
            label: (c) =>
              c.raw.tol !== undefined
                ? `tolerance ±${(c.raw.tol * 100).toFixed(0)}% → ${fmt(c.raw.y)} km, CV ${fmt(c.raw.x, 3)}`
                : `manual: ${fmt(c.raw.y)} km, CV ${fmt(c.raw.x, 3)}`,
          },
        },
      },
      scales: {
        x: {
          ...CHART_BASE.scales.x,
          title: { display: true, text: "Workload inequality (CV) → worse", color: "#8b9bab" },
        },
        y: {
          ...CHART_BASE.scales.y,
          title: { display: true, text: "Mean travel per call (km)", color: "#8b9bab" },
        },
      },
    },
  };

  if (frontierChart) frontierChart.destroy();
  frontierChart = new Chart(el("frontier-chart"), cfg);
}

function renderImportance(items) {
  const top = items.slice(0, 8);
  if (importanceChart) importanceChart.destroy();
  importanceChart = new Chart(el("importance-chart"), {
    type: "bar",
    data: {
      labels: top.map((f) => f.feature.replace(/_/g, " ")),
      datasets: [
        {
          label: "Permutation importance (drop in R²)",
          data: top.map((f) => f.importance),
          backgroundColor: "#4da3ff",
        },
      ],
    },
    options: { ...CHART_BASE, indexAxis: "y" },
  });
}

/* Panels ----------------------------------------------------------------- */

function factRows(node, pairs) {
  node.innerHTML = pairs
    .map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`)
    .join("");
}

async function loadDataset() {
  const d = await fetch(`${API}/api/dataset`).then((r) => r.json());
  const badge = el("source-badge");
  if (d.is_real_data) {
    badge.className = "badge badge-real";
    badge.textContent = `Real CMS data · ${d.brand} · ${d.state}`;
  } else {
    badge.className = "badge badge-synthetic";
    badge.textContent = "Synthetic dev data — run scripts/fetch_data.py for real numbers";
  }

  factRows(el("facts"), [
    ["Prescribers", fmtInt(d.n_prescribers)],
    ["Cities", fmtInt(d.n_cities)],
    ["Total claims", fmtInt(d.total_claims)],
    ["Drug spend", "$" + fmtInt(d.total_drug_cost_usd)],
    ["Calls / quarter", fmtInt(d.total_calls_per_quarter)],
    ["Beneficiary counts suppressed", d.suppressed_share_pct + "%"],
    ["Geocoded exactly", d.geocode_exact_pct + "%"],
  ]);
  return d;
}

async function loadSuppression() {
  const s = await fetch(`${API}/api/suppression-impact`).then((r) => r.json());
  factRows(el("suppression"), [
    ["Prescribers suppressed", `${fmtInt(s.n_suppressed)} (${s.suppressed_share_pct}%)`],
    ["Median claims — suppressed", fmtInt(s.median_claims_suppressed)],
    ["Median claims — observed", fmtInt(s.median_claims_observed)],
    ["Market potential lost if dropped", `<b>${s.potential_lost_if_dropped_pct}%</b>`],
    ["Claims lost if dropped", s.claims_lost_if_dropped_pct + "%"],
    ["A/A+ targets lost if dropped", fmtInt(s.targets_lost_if_dropped)],
  ]);
}

async function loadModel() {
  const m = await fetch(`${API}/api/model`).then((r) => r.json());
  const s1 = m.stage1_panel_imputation || {};
  const s2 = m.stage2_expected_volume || {};
  const rec = s1.censoring_recovery_test || {};

  const rows = [
    ["Stage 1 — panel size, R²", fmt(s1.r2, 3)],
    ["Stage 1 — MAE (log scale)", fmt(s1.mae, 3)],
    ["Stage 2 — expected volume, R²", fmt(s2.r2, 3)],
    ["Stage 2 — MAE (log scale)", fmt(s2.mae, 3)],
    ["Validation", s2.validation || "GroupKFold by city"],
  ];
  if (rec.status === "ok") {
    rows.push(
      ["Censoring test — interval midpoint MAE", fmt(rec.mae_midpoint_baseline, 2)],
      ["Censoring test — naive extrapolation MAE", fmt(rec.mae_naive_extrapolation, 2)],
      ["Censoring test — censored EM MAE", fmt(rec.mae_censored_em, 2)],
      ["EM vs naive extrapolation", `<b>${rec.censored_vs_naive_pct}%</b> better`]
    );
  }
  factRows(el("model-facts"), rows);
  if (m.feature_importance) renderImportance(m.feature_importance);
}

async function loadTargets() {
  const d = await fetch(`${API}/api/prescribers?limit=40`).then((r) => r.json());
  const tbody = document.querySelector("#targets tbody");
  tbody.innerHTML = d.prescribers
    .map((p) => {
      const cls = "tier-" + p.priority_tier.toLowerCase().replace("+", "-plus");
      const name = `${p.first_name || ""} ${p.last_name || ""}`.trim() || p.npi;
      return `<tr>
        <td>${name}</td><td>${p.city}</td><td>${p.specialty}</td>
        <td class="num">${fmtInt(p.claims)}</td>
        <td class="num">${fmtInt(p.expected_claims)}</td>
        <td class="num">${fmtInt(p.opportunity_claims)}</td>
        <td><span class="pill ${cls}">${p.priority_tier}</span></td>
      </tr>`;
    })
    .join("");
}

/* Orchestration ---------------------------------------------------------- */

async function runAlignment() {
  const btn = el("run");
  btn.disabled = true;
  btn.textContent = "Optimising…";
  try {
    const body = {
      n_territories: Number(el("reps").value),
      tolerance: Number(el("tol").value) / 100,
      max_map_points: 4000,
    };
    const r = await fetch(`${API}/api/align`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((res) => res.json());

    lastResult = r;
    renderKpis(r);
    drawPoints(r);
    await loadFrontier(body.n_territories);
  } catch (err) {
    console.error(err);
    el("map-note").textContent = "Alignment failed — check the server logs.";
  } finally {
    btn.disabled = false;
    btn.textContent = "Re-run alignment";
  }
}

function wireControls() {
  el("reps").addEventListener("input", (e) => {
    el("reps-value").textContent = e.target.value;
  });
  el("tol").addEventListener("input", (e) => {
    el("tol-value").textContent = e.target.value + "%";
  });
  el("reps").addEventListener("change", runAlignment);
  el("tol").addEventListener("change", runAlignment);
  el("run").addEventListener("click", runAlignment);
  el("color-by-tier").addEventListener("change", () => {
    if (lastResult) drawPoints(lastResult);
  });
}

async function main() {
  initMap();
  wireControls();
  await loadDataset();
  await runAlignment();
  await Promise.all([loadSuppression(), loadModel(), loadTargets()]);
}

main();
