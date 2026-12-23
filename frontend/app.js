/* ==========================================================================
   AquaSense AI — Interactive Dashboard & Prediction Logic
   Connects to FastAPI endpoints: /api/health, /api/overview, /api/predict
   ========================================================================== */

(() => {
  "use strict";

  const QUALITY_ORDER = ["Excellent", "Good", "Fair", "Marginal", "Poor"];
  const QUALITY_STYLE = {
    Excellent: { hex: "#10b981", badge: "bg-emerald-500/20 text-emerald-300 border border-emerald-400/40", bar: "bg-emerald-500", text: "text-emerald-300" },
    Good:      { hex: "#14b8a6", badge: "bg-teal-500/20 text-teal-300 border border-teal-400/40",         bar: "bg-teal-500",    text: "text-teal-300" },
    Fair:      { hex: "#f59e0b", badge: "bg-amber-500/20 text-amber-300 border border-amber-400/40",      bar: "bg-amber-500",   text: "text-amber-300" },
    Marginal:  { hex: "#f97316", badge: "bg-orange-500/20 text-orange-300 border border-orange-400/40",   bar: "bg-orange-500",  text: "text-orange-300" },
    Poor:      { hex: "#f43f5e", badge: "bg-rose-500/20 text-rose-300 border border-rose-400/40",         bar: "bg-rose-500",    text: "text-rose-300" },
  };

  const SECTION_TITLES = {
    overview: "Dataset Overview",
    predict:  "Live Water Quality Prediction",
    batch:    "Batch CSV Testing",
    models:   "Model Performance Comparison",
    roc:      "ROC Curves (One-vs-Rest)",
    matrix:   "Confusion Matrix Heatmap",
    features: "Feature Importance Analysis",
  };

  // Authentic sample presets extracted from Combined_dataset.csv (verified live)
  const PRESETS = {
    excellent: {
      country: "Canada",
      waterbody: "River",
      year: 1974,
      month: 1,
      orthophosphate: 0.0119,
      ammonia: 0.0592,
      bod: 1.3,
      do: 8.15,
      ph: 8.075,
      temperature: 9.885,
      nitrogen: 0.3439,
      nitrate: 11.7316,
    },
    fair: {
      country: "Canada",
      waterbody: "Lake",
      year: 1991,
      month: 1,
      orthophosphate: 0.1635,
      ammonia: 2.0265,
      bod: 6.9557,
      do: 9.824,
      ph: 7.79,
      temperature: 12.0,
      nitrogen: 2.6047,
      nitrate: 10.8732,
    },
    poor: {
      country: "England",
      waterbody: "Effluent",
      year: 2019,
      month: 1,
      orthophosphate: 0.144,
      ammonia: 52.4,
      bod: 14.1,
      do: 10.2,
      ph: 7.78,
      temperature: 12.9,
      nitrogen: 5.0,
      nitrate: 4.5,
    },
  };

  const API_BASE =
    (window.location.protocol === "http:" || window.location.protocol === "https:") &&
    window.location.port === "8000"
      ? window.location.origin
      : "http://127.0.0.1:8000";

  // App state
  let overviewData = null;
  let stationsRegistry = null;
  let groundTruthSamples = [];
  let activeGroundTruth = null;
  let lastBatchCsv = "";
  let lastBatchDist = null;
  let activeSection = "overview";
  let currentRocModel = "decision_tree";
  let currentCmModel = "decision_tree";
  let currentCmMode = "counts";
  const charts = {};
  const SAVED_SAMPLES_KEY = "aquasense_custom_samples_v1";

  // Shared Chart.js dark defaults
  Chart.defaults.font.family = "'Plus Jakarta Sans', sans-serif";
  Chart.defaults.color = "#94a3b8";
  Chart.defaults.borderColor = "rgba(148, 163, 184, 0.12)";

  // -------------------------------------------------------------------------
  // Helpers
  // -------------------------------------------------------------------------
  function fmtInt(n) {
    return Number(n).toLocaleString("en-US");
  }

  function destroyChart(key) {
    if (charts[key]) {
      charts[key].destroy();
      delete charts[key];
    }
  }

  function animateCountUps() {
    document.querySelectorAll("[data-countup]").forEach((el) => {
      const target = Number(el.dataset.countup);
      const duration = 900;
      const startTime = performance.now();
      const step = (now) => {
        const progress = Math.min(1, (now - startTime) / duration);
        const eased = 1 - Math.pow(1 - progress, 3);
        el.textContent = Math.round(target * eased).toLocaleString("en-US");
        if (progress < 1) requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    });
  }

  // -------------------------------------------------------------------------
  // Navigation & Mobile Drawer
  // -------------------------------------------------------------------------
  const sidebar = document.getElementById("sidebar");
  const backdrop = document.getElementById("sidebarBackdrop");
  const headerTitle = document.getElementById("headerSectionTitle");

  function closeMobileDrawer() {
    sidebar.classList.remove("open");
    backdrop.classList.add("hidden");
  }

  function switchSection(section) {
    if (!SECTION_TITLES[section]) return;
    activeSection = section;

    document.querySelectorAll(".view-section").forEach((el) => {
      el.classList.toggle("active", el.id === `section-${section}`);
    });
    document.querySelectorAll(".nav-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.section === section);
    });

    headerTitle.textContent = SECTION_TITLES[section];
    closeMobileDrawer();
    window.scrollTo({ top: 0, behavior: "smooth" });

    // Render/resize charts for the visible section so Chart.js measures dimensions accurately.
    requestAnimationFrame(() => renderActiveSectionCharts());
  }

  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchSection(btn.dataset.section));
  });
  document.querySelectorAll("[data-nav]").forEach((el) => {
    el.addEventListener("click", () => switchSection(el.dataset.nav));
  });

  document.getElementById("openSidebar")?.addEventListener("click", () => {
    sidebar.classList.add("open");
    backdrop.classList.remove("hidden");
  });
  document.getElementById("closeSidebar")?.addEventListener("click", closeMobileDrawer);
  backdrop?.addEventListener("click", closeMobileDrawer);

  // -------------------------------------------------------------------------
  // Module 1: Dataset Overview Charts & Legend
  // -------------------------------------------------------------------------
  function renderOverview() {
    if (!overviewData) return;
    const dist = overviewData.dataset.class_distribution;
    const orderMap = Object.fromEntries(dist.map((d) => [d.label, d]));
    const orderedDist = QUALITY_ORDER.map((label) => orderMap[label]).filter(Boolean);

    // Legend pills under doughnut
    const pillsEl = document.getElementById("classLegendPills");
    pillsEl.innerHTML = orderedDist
      .map(
        (d) => `
        <span class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-semibold bg-slate-950/70 border border-slate-800 text-slate-200">
          <span class="w-2.5 h-2.5 rounded-full" style="background:${d.color}"></span>
          ${d.label} <span class="font-mono-num text-slate-400">${d.pct}%</span>
        </span>`
      )
      .join("");

    // Exact count mini-cards under bar chart
    const countCards = document.getElementById("classCountCards");
    countCards.innerHTML = orderedDist
      .map(
        (d) => `
        <div class="p-2 rounded-xl bg-slate-950/65 border border-slate-800">
          <div class="text-[10px] font-bold uppercase tracking-wider" style="color:${d.color}">${d.label}</div>
          <div class="text-xs font-mono-num font-bold text-white mt-0.5">${fmtInt(d.count)}</div>
        </div>`
      )
      .join("");

    // Quality Guide list
    const guideEl = document.getElementById("qualityGuideList");
    guideEl.innerHTML = QUALITY_ORDER.map((label) => {
      const meta = overviewData.quality_meta[label];
      const style = QUALITY_STYLE[label];
      return `
        <div class="flex items-center justify-between gap-3 p-2.5 rounded-xl bg-slate-950/55 border border-slate-800/80">
          <div class="flex items-center gap-2.5 min-w-0">
            <span class="w-3 h-3 rounded-full shrink-0" style="background:${style.hex}"></span>
            <div class="min-w-0">
              <div class="text-xs font-bold text-white">${label}</div>
              <div class="text-[10.5px] text-slate-400 truncate">${meta.summary}</div>
            </div>
          </div>
          <span class="text-[10px] font-mono-num font-semibold px-2 py-0.5 rounded-md bg-slate-900 text-slate-300 border border-slate-700/70 shrink-0">
            ${meta.score_range.replace(" CCME WQI", "")}
          </span>
        </div>`;
    }).join("");

    // Doughnut Chart
    destroyChart("doughnut");
    charts.doughnut = new Chart(document.getElementById("classDoughnutChart"), {
      type: "doughnut",
      data: {
        labels: orderedDist.map((d) => d.label),
        datasets: [
          {
            data: orderedDist.map((d) => d.count),
            backgroundColor: orderedDist.map((d) => d.color),
            borderColor: "#0f172a",
            borderWidth: 3,
            hoverOffset: 10,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: "66%",
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: "rgba(2,6,23,0.95)",
            borderColor: "rgba(45,212,191,0.35)",
            borderWidth: 1,
            padding: 10,
            callbacks: {
              label: (ctx) => {
                const d = orderedDist[ctx.dataIndex];
                return ` ${d.label}: ${fmtInt(d.count)} (${d.pct}%)`;
              },
            },
          },
        },
      },
    });

    // Bar Chart
    destroyChart("classBar");
    charts.classBar = new Chart(document.getElementById("classBarChart"), {
      type: "bar",
      data: {
        labels: orderedDist.map((d) => d.label),
        datasets: [
          {
            label: "Samples",
            data: orderedDist.map((d) => d.count),
            backgroundColor: orderedDist.map((d) => `${d.color}cc`),
            borderColor: orderedDist.map((d) => d.color),
            borderWidth: 1.5,
            borderRadius: 10,
            borderSkipped: false,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: "rgba(2,6,23,0.95)",
            borderColor: "rgba(45,212,191,0.35)",
            borderWidth: 1,
            callbacks: {
              label: (ctx) => ` ${fmtInt(ctx.raw)} observations`,
            },
          },
        },
        scales: {
          y: {
            beginAtZero: true,
            grid: { color: "rgba(148,163,184,0.1)" },
            ticks: {
              callback: (v) => (v >= 1000000 ? `${(v / 1000000).toFixed(1)}M` : `${Math.round(v / 1000)}K`),
            },
          },
          x: {
            grid: { display: false },
          },
        },
      },
    });

    // Waterbody Coverage Horizontal Bar Chart
    const wb = overviewData.dataset.waterbody_distribution;
    destroyChart("waterbody");
    charts.waterbody = new Chart(document.getElementById("waterbodyChart"), {
      type: "bar",
      data: {
        labels: wb.map((w) => w.label),
        datasets: [
          {
            label: "Records",
            data: wb.map((w) => w.count),
            backgroundColor: [
              "rgba(16,185,129,0.8)",
              "rgba(6,182,212,0.75)",
              "rgba(20,184,166,0.72)",
              "rgba(56,189,248,0.68)",
              "rgba(99,102,241,0.65)",
              "rgba(148,163,184,0.55)",
              "rgba(100,116,139,0.5)",
            ],
            borderRadius: 7,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: "rgba(2,6,23,0.95)",
            borderColor: "rgba(45,212,191,0.35)",
            borderWidth: 1,
            callbacks: {
              label: (ctx) => ` ${fmtInt(ctx.raw)} samples`,
            },
          },
        },
        scales: {
          x: {
            grid: { color: "rgba(148,163,184,0.1)" },
            ticks: {
              callback: (v) => (v >= 1000000 ? `${(v / 1000000).toFixed(1)}M` : `${Math.round(v / 1000)}K`),
            },
          },
          y: { grid: { display: false } },
        },
      },
    });
  }

  // -------------------------------------------------------------------------
  // Module 2: Live Prediction Form & Presets
  // -------------------------------------------------------------------------
  function populateSelects(countries, waterbodies) {
    const cList = document.getElementById("countryOptions");
    const wSel = document.getElementById("f-waterbody");
    if (cList && Array.isArray(countries) && countries.length) {
      const merged = [...new Set([...countries, "Pakistan"])];
      cList.innerHTML = merged.map((c) => `<option value="${c}"></option>`).join("");
    }
    if (Array.isArray(waterbodies) && waterbodies.length) {
      const prev = wSel.value;
      wSel.innerHTML = waterbodies.map((w) => `<option value="${w}">${w}</option>`).join("");
      wSel.value = waterbodies.includes(prev) ? prev : waterbodies.includes("River") ? "River" : waterbodies[0];
    }
  }

  function applyPreset(key) {
    const p = PRESETS[key];
    if (!p) return;
    document.getElementById("f-country").value = p.country;
    document.getElementById("f-waterbody").value = p.waterbody;
    document.getElementById("f-year").value = p.year;
    document.getElementById("f-month").value = p.month;
    document.getElementById("f-orthophosphate").value = p.orthophosphate;
    document.getElementById("f-ammonia").value = p.ammonia;
    document.getElementById("f-bod").value = p.bod;
    document.getElementById("f-do").value = p.do;
    document.getElementById("f-ph").value = p.ph;
    document.getElementById("f-temperature").value = p.temperature;
    document.getElementById("f-nitrogen").value = p.nitrogen;
    document.getElementById("f-nitrate").value = p.nitrate;
    const msg = document.getElementById("predictStatusMsg");
    msg.textContent = `Loaded preset — running live prediction...`;
    msg.className = "text-xs text-teal-300";
    runPrediction();
  }

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeGroundTruth = null;
      applyPreset(btn.dataset.preset);
    });
  });

  function renderPredictionResult(res) {
    const pred = res.prediction;
    const style = QUALITY_STYLE[pred] || QUALITY_STYLE.Fair;
    const pct = Math.round((res.confidence || 0) * 1000) / 10;

    document.getElementById("resultEmpty").classList.add("hidden");
    document.getElementById("resultPanel").classList.remove("hidden");

    // Animate radial SVG gauge (circumference = 2 * pi * 74 = 464.96)
    const circumference = 464.96;
    const ring = document.getElementById("gaugeRing");
    ring.setAttribute("stroke", style.hex);
    ring.style.strokeDashoffset = String(circumference);
    requestAnimationFrame(() => {
      ring.style.strokeDashoffset = String(circumference * (1 - Math.max(0.02, res.confidence || 0)));
    });

    document.getElementById("gaugeConfidence").textContent = `${pct.toFixed(1)}%`;
    const badge = document.getElementById("resultBadge");
    badge.textContent = pred;
    badge.className = `mt-1.5 px-3 py-0.5 rounded-full text-xs font-bold ${style.badge}`;

    document.getElementById("resultScoreRange").textContent = res.quality_meta?.score_range || "CCME_WQI";
    document.getElementById("resultSummary").textContent = res.quality_meta?.summary || "";
    document.getElementById("resultAdvisory").textContent = res.quality_meta?.advisory || "";

    // Ground-Truth verification badge when loaded from Dataset Ground-Truth Explorer
    const gtBadge = document.getElementById("groundTruthBadge");
    if (gtBadge) {
      if (activeGroundTruth) {
        const matched = pred.toLowerCase() === activeGroundTruth.toLowerCase();
        gtBadge.classList.remove("hidden");
        if (matched) {
          gtBadge.className = "mt-2.5 px-3 py-1.5 rounded-xl text-[11px] font-bold text-center bg-emerald-500/20 text-emerald-300 border border-emerald-400/50 shadow-lg shadow-emerald-500/15";
          gtBadge.textContent = `✓ MATCHES ACTUAL DATASET LABEL (Ground Truth: ${activeGroundTruth})`;
        } else {
          gtBadge.className = "mt-2.5 px-3 py-1.5 rounded-xl text-[11px] font-bold text-center bg-amber-500/20 text-amber-300 border border-amber-400/45";
          gtBadge.textContent = `Ground Truth: ${activeGroundTruth} (Model predicted: ${pred})`;
        }
      } else {
        gtBadge.classList.add("hidden");
      }
    }

    // Probability bars in quality order
    const barsEl = document.getElementById("probabilityBars");
    barsEl.innerHTML = QUALITY_ORDER.map((label) => {
      const p = Number(res.probabilities?.[label] || 0) * 100;
      const st = QUALITY_STYLE[label];
      const highlight = label === pred ? "text-white font-bold" : "text-slate-300";
      return `
        <div>
          <div class="flex items-center justify-between text-xs mb-1">
            <span class="${highlight}">${label}</span>
            <span class="font-mono-num ${highlight}">${p.toFixed(1)}%</span>
          </div>
          <div class="h-2 rounded-full bg-slate-950 border border-slate-800 overflow-hidden">
            <div class="prob-bar-fill h-full rounded-full ${st.bar}" style="width: 0%" data-target-w="${Math.max(0, Math.min(100, p))}%"></div>
          </div>
        </div>`;
    }).join("");

    requestAnimationFrame(() => {
      barsEl.querySelectorAll("[data-target-w]").forEach((bar) => {
        bar.style.width = bar.dataset.targetW;
      });
    });

    // Explainable AI: Parameter Diagnostic Breakdown
    if (Array.isArray(res.diagnostics) && res.diagnostics.length) {
      renderDiagnostics(res.diagnostics);
    }
  }

  function renderDiagnostics(diagnostics) {
    const panel = document.getElementById("diagnosticsPanel");
    const grid = document.getElementById("diagnosticsGrid");
    const countsEl = document.getElementById("diagnosticsCounts");
    if (!panel || !grid) return;

    const counts = { optimal: 0, elevated: 0, critical: 0 };
    diagnostics.forEach((d) => {
      counts[d.status] = (counts[d.status] || 0) + 1;
    });

    countsEl.innerHTML = `
      <span class="px-2.5 py-1 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">Optimal: ${counts.optimal}</span>
      <span class="px-2.5 py-1 rounded-full bg-amber-500/15 text-amber-300 border border-amber-500/30">Elevated: ${counts.elevated}</span>
      <span class="px-2.5 py-1 rounded-full bg-rose-500/15 text-rose-300 border border-rose-500/30">Critical: ${counts.critical}</span>`;

    const statusBadge = {
      optimal:  "bg-emerald-500/20 text-emerald-300 border border-emerald-400/35",
      elevated: "bg-amber-500/20 text-amber-300 border border-amber-400/35",
      critical: "bg-rose-500/20 text-rose-300 border border-rose-400/35",
    };

    const topDrivers = new Set([
      "Orthophosphate (mg/l)",
      "Ammonia (mg/l)",
      "Biochemical Oxygen Demand (mg/l)",
      "Dissolved Oxygen (mg/l)",
    ]);

    grid.innerHTML = diagnostics
      .map((d) => {
        const isDriver = topDrivers.has(d.parameter);
        return `
          <div class="rounded-xl p-3.5 border diag-${d.status} space-y-2">
            <div class="flex items-start justify-between gap-2">
              <div class="min-w-0">
                <div class="flex items-center gap-1.5 flex-wrap">
                  <span class="text-xs font-bold text-white">${d.label}</span>
                  ${isDriver ? `<span class="text-[9.5px] font-bold uppercase px-1.5 py-0.5 rounded bg-teal-500/20 text-teal-300 border border-teal-400/30">Key Driver</span>` : ""}
                </div>
                <div class="text-[10px] font-mono-num text-slate-400 mt-0.5">Rank #${d.importance_rank} · ${d.importance_pct}</div>
              </div>
              <span class="text-[10px] font-bold uppercase px-2 py-0.5 rounded-full shrink-0 ${statusBadge[d.status]}">${d.status}</span>
            </div>
            <div class="flex items-baseline gap-1.5 font-mono-num">
              <span class="text-lg font-extrabold text-white">${d.value}</span>
              <span class="text-[11px] text-slate-400">${d.unit}</span>
            </div>
            <p class="text-[11px] text-slate-300 leading-snug">${d.note}</p>
            <p class="text-[10px] font-mono-num text-slate-500">${d.threshold_hint}</p>
          </div>`;
      })
      .join("");

    panel.classList.remove("hidden");
    if (window.lucide) lucide.createIcons();
  }

  // -------------------------------------------------------------------------
  // Live Government API Station Selector + Custom Saved Samples
  // -------------------------------------------------------------------------
  function findCountryEntry(countryName) {
    if (!stationsRegistry) return null;
    const clean = countryName.replace(/\s*\[LIVE\s+API\]\s*$/i, "").trim().toLowerCase();
    return (
      stationsRegistry.live_api_countries.find((c) => c.country.toLowerCase() === clean) ||
      stationsRegistry.verified_countries.find((c) => c.country.toLowerCase() === clean) ||
      null
    );
  }

  function updateStationDropdown(countryName) {
    const stSel = document.getElementById("stationSelect");
    if (!stSel) return;
    const entry = findCountryEntry(countryName);
    if (entry && entry.stations.length) {
      stSel.innerHTML = entry.stations
        .map((s) => `<option value="${s.id}">${s.name} (${s.waterbody_type})</option>`)
        .join("");
    } else {
      const clean = countryName.replace(/\s*\[LIVE\s+API\]\s*$/i, "").trim() || "Custom";
      stSel.innerHTML = `<option value="CUSTOM-BASELINE">${clean} Reference Baseline (Editable)</option>`;
    }
  }

  function populateStationControls(reg) {
    stationsRegistry = reg;
    const cSel = document.getElementById("stationCountrySelect");
    if (!cSel) return;

    const liveOpts = reg.live_api_countries
      .map((c) => `<option value="${c.country}">${c.display} — ${c.agency}</option>`)
      .join("");
    const verifiedOpts = reg.verified_countries
      .map((c) => `<option value="${c.country}">${c.country}${c.country === "Pakistan" ? " (5 Local Sites)" : ""}</option>`)
      .join("");
    const worldOpts = reg.world_countries
      .map((name) => `<option value="${name}">${name}</option>`)
      .join("");

    cSel.innerHTML = `
      <optgroup label="⚡ Live Government Sensor APIs (10 Countries)">${liveOpts}</optgroup>
      <optgroup label="📊 Verified National Monitoring Records">${verifiedOpts}</optgroup>
      <optgroup label="🌍 All Other World Countries">${worldOpts}</optgroup>`;

    // Also keep the form's editable Country datalist comprehensive
    const cList = document.getElementById("countryOptions");
    if (cList) {
      const allNames = [
        ...reg.live_api_countries.map((c) => c.country),
        ...reg.verified_countries.map((c) => c.country),
        ...reg.world_countries,
      ];
      cList.innerHTML = [...new Set(allNames)].map((n) => `<option value="${n}"></option>`).join("");
    }

    cSel.value = "USA";
    updateStationDropdown("USA");
    cSel.addEventListener("change", () => {
      updateStationDropdown(cSel.value);
      document.getElementById("f-country").value = cSel.value;
    });
  }

  async function fetchSelectedStation() {
    const cSel = document.getElementById("stationCountrySelect");
    const stSel = document.getElementById("stationSelect");
    const btn = document.getElementById("fetchStationBtn");
    const banner = document.getElementById("liveFeedBanner");
    if (!cSel || !stSel) return;

    const country = cSel.value;
    const stationId = stSel.value;
    const origHtml = btn.innerHTML;
    btn.disabled = true;
    btn.textContent = "Fetching (20s max)...";
    activeGroundTruth = null;

    try {
      const qs = new URLSearchParams({ country, station_id: stationId });
      const resp = await fetch(`${API_BASE}/api/fetch-station?${qs.toString()}`);
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Unable to fetch station data.");

      const p = data.parameters || {};
      document.getElementById("f-country").value = data.country || country;
      const wbSel = document.getElementById("f-waterbody");
      if (data.waterbody_type && [...wbSel.options].some((o) => o.value === data.waterbody_type)) {
        wbSel.value = data.waterbody_type;
      }
      document.getElementById("f-year").value = p.Year ?? 2020;
      document.getElementById("f-month").value = String(p.Month ?? 6);
      document.getElementById("f-orthophosphate").value = p["Orthophosphate (mg/l)"] ?? 0.03;
      document.getElementById("f-ammonia").value = p["Ammonia (mg/l)"] ?? 0.08;
      document.getElementById("f-bod").value = p["Biochemical Oxygen Demand (mg/l)"] ?? 2.0;
      document.getElementById("f-do").value = p["Dissolved Oxygen (mg/l)"] ?? 8.4;
      document.getElementById("f-ph").value = p["pH (ph units)"] ?? 7.5;
      document.getElementById("f-temperature").value = p["Temperature (cel)"] ?? 14.5;
      document.getElementById("f-nitrogen").value = p["Nitrogen (mg/l)"] ?? 0.9;
      document.getElementById("f-nitrate").value = p["Nitrate (mg/l)"] ?? 3.2;

      banner.classList.remove("hidden", "live-api-banner", "fallback-api-banner");
      if (data.mode === "LIVE_API") {
        banner.classList.add("live-api-banner");
        banner.innerHTML = `
          <div class="flex items-center gap-2 font-bold tracking-wide">
            <span class="pulse-dot text-emerald-400"></span>
            <span>LIVE FETCHED FROM ${data.agency.toUpperCase()} — ${data.fetched_at}</span>
          </div>
          <span class="text-[11px] opacity-90">${data.live_parameters.length} live sensor · ${data.baseline_filled.length} baseline-filled</span>`;
      } else {
        banner.classList.add("fallback-api-banner");
        banner.innerHTML = `
          <div class="flex items-center gap-2 font-semibold">
            <i data-lucide="database" class="w-3.5 h-3.5 text-amber-300"></i>
            <span>VERIFIED BASELINE — ${data.station_name} (${data.agency})</span>
          </div>
          <span class="text-[11px] opacity-85">${data.status_note}</span>`;
      }
      if (window.lucide) lucide.createIcons();
      await runPrediction();
    } catch (err) {
      banner.classList.remove("hidden", "live-api-banner");
      banner.classList.add("fallback-api-banner");
      banner.textContent = `Fetch error: ${err.message}`;
    } finally {
      btn.disabled = false;
      btn.innerHTML = origHtml;
      if (window.lucide) lucide.createIcons();
    }
  }

  document.getElementById("fetchStationBtn")?.addEventListener("click", fetchSelectedStation);

  // -------------------------------------------------------------------------
  // Interactive Dataset Ground-Truth Explorer (Cascading Filters)
  // -------------------------------------------------------------------------
  function refreshGtDropdowns() {
    const cVal = document.getElementById("gtCountryFilter")?.value || "All";
    const wVal = document.getElementById("gtWaterbodyFilter")?.value || "All";
    const yVal = document.getElementById("gtYearFilter")?.value || "All";
    const sSel = document.getElementById("gtSampleSelect");
    if (!sSel) return;

    const filtered = groundTruthSamples.filter((r) => {
      if (cVal !== "All" && r.Country !== cVal) return false;
      if (wVal !== "All" && r["Waterbody Type"] !== wVal) return false;
      if (yVal !== "All" && String(r.Year) !== yVal) return false;
      return true;
    });

    if (!filtered.length) {
      sSel.innerHTML = `<option value="">No records match filters (${groundTruthSamples.length} total)</option>`;
      return;
    }

    sSel.innerHTML =
      `<option value="">Select record (${filtered.length} match${filtered.length === 1 ? "" : "es"})…</option>` +
      filtered
        .map(
          (r) =>
            `<option value="${r.id}">[${r.Year}] ${r.station} — ${r.ground_truth}</option>`
        )
        .join("");
  }

  function populateGroundTruthExplorer(gtData) {
    if (!gtData || !Array.isArray(gtData.samples)) return;
    groundTruthSamples = gtData.samples;

    const cSel = document.getElementById("gtCountryFilter");
    const wSel = document.getElementById("gtWaterbodyFilter");
    const ySel = document.getElementById("gtYearFilter");
    const sSel = document.getElementById("gtSampleSelect");
    if (!cSel || !wSel || !ySel || !sSel) return;

    cSel.innerHTML = (gtData.countries || ["All"])
      .map((c) => `<option value="${c}">${c === "All" ? "All Countries" : c}</option>`)
      .join("");
    wSel.innerHTML = (gtData.waterbody_types || ["All"])
      .map((w) => `<option value="${w}">${w === "All" ? "All Types" : w}</option>`)
      .join("");
    ySel.innerHTML =
      `<option value="All">All Years (2000–2020)</option>` +
      (gtData.years || []).map((y) => `<option value="${y}">${y}</option>`).join("");

    [cSel, wSel, ySel].forEach((el) => el.addEventListener("change", refreshGtDropdowns));
    sSel.addEventListener("change", () => {
      const rec = groundTruthSamples.find((r) => r.id === sSel.value);
      if (!rec) return;
      activeGroundTruth = rec.ground_truth;
      document.getElementById("customPlaceInput").value = rec.station;
      document.getElementById("f-country").value = rec.model_country || rec.Country;
      const wbSel = document.getElementById("f-waterbody");
      if ([...wbSel.options].some((o) => o.value === rec["Waterbody Type"])) {
        wbSel.value = rec["Waterbody Type"];
      }
      document.getElementById("f-year").value = rec.Year;
      document.getElementById("f-month").value = String(rec.Month);
      document.getElementById("f-orthophosphate").value = rec["Orthophosphate (mg/l)"];
      document.getElementById("f-ammonia").value = rec["Ammonia (mg/l)"];
      document.getElementById("f-bod").value = rec["Biochemical Oxygen Demand (mg/l)"];
      document.getElementById("f-do").value = rec["Dissolved Oxygen (mg/l)"];
      document.getElementById("f-ph").value = rec["pH (ph units)"];
      document.getElementById("f-temperature").value = rec["Temperature (cel)"];
      document.getElementById("f-nitrogen").value = rec["Nitrogen (mg/l)"];
      document.getElementById("f-nitrate").value = rec["Nitrate (mg/l)"];
      runPrediction();
    });

    refreshGtDropdowns();
  }

  // Saved Custom Samples (localStorage)
  function readSavedSamples() {
    try {
      const parsed = JSON.parse(localStorage.getItem(SAVED_SAMPLES_KEY) || "[]");
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  function writeSavedSamples(list) {
    try {
      localStorage.setItem(SAVED_SAMPLES_KEY, JSON.stringify(list));
    } catch {}
  }

  function renderSavedSamples() {
    const bar = document.getElementById("savedSamplesBar");
    const listEl = document.getElementById("savedSamplesList");
    if (!bar || !listEl) return;
    const samples = readSavedSamples();
    if (!samples.length) {
      bar.classList.add("hidden");
      return;
    }
    bar.classList.remove("hidden");
    listEl.innerHTML = samples
      .map(
        (s, i) => `
        <div class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-slate-950/80 border border-slate-700 text-xs">
          <button type="button" class="text-cyan-300 hover:text-white font-medium cursor-pointer" data-load-saved="${i}">
            ${s.label} <span class="text-slate-500">(${s.country})</span>
          </button>
          <button type="button" class="text-slate-500 hover:text-rose-400 cursor-pointer ml-1" data-del-saved="${i}" title="Remove saved sample">×</button>
        </div>`
      )
      .join("");

    listEl.querySelectorAll("[data-load-saved]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const s = readSavedSamples()[Number(btn.dataset.loadSaved)];
        if (!s) return;
        document.getElementById("customPlaceInput").value = s.label;
        document.getElementById("f-country").value = s.country;
        document.getElementById("f-waterbody").value = s.waterbody;
        document.getElementById("f-year").value = s.year;
        document.getElementById("f-month").value = s.month;
        document.getElementById("f-orthophosphate").value = s.orthophosphate;
        document.getElementById("f-ammonia").value = s.ammonia;
        document.getElementById("f-bod").value = s.bod;
        document.getElementById("f-do").value = s.do;
        document.getElementById("f-ph").value = s.ph;
        document.getElementById("f-temperature").value = s.temperature;
        document.getElementById("f-nitrogen").value = s.nitrogen;
        document.getElementById("f-nitrate").value = s.nitrate;
        runPrediction();
      });
    });

    listEl.querySelectorAll("[data-del-saved]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const arr = readSavedSamples();
        arr.splice(Number(btn.dataset.delSaved), 1);
        writeSavedSamples(arr);
        renderSavedSamples();
      });
    });
  }

  document.getElementById("saveCustomSampleBtn")?.addEventListener("click", () => {
    const form = document.getElementById("predictionForm");
    const label = (document.getElementById("customPlaceInput").value || "").trim();
    const statusMsg = document.getElementById("predictStatusMsg");
    if (!label) {
      statusMsg.textContent = "Enter a Custom Place / Station Name before saving.";
      statusMsg.className = "text-xs text-amber-300";
      document.getElementById("customPlaceInput").focus();
      return;
    }
    if (!form.reportValidity()) return;

    const sample = {
      label,
      country: document.getElementById("f-country").value.trim(),
      waterbody: document.getElementById("f-waterbody").value,
      year: Number(document.getElementById("f-year").value),
      month: Number(document.getElementById("f-month").value),
      orthophosphate: Number(document.getElementById("f-orthophosphate").value),
      ammonia: Number(document.getElementById("f-ammonia").value),
      bod: Number(document.getElementById("f-bod").value),
      do: Number(document.getElementById("f-do").value),
      ph: Number(document.getElementById("f-ph").value),
      temperature: Number(document.getElementById("f-temperature").value),
      nitrogen: Number(document.getElementById("f-nitrogen").value),
      nitrate: Number(document.getElementById("f-nitrate").value),
    };
    const arr = readSavedSamples().filter((item) => item.label.toLowerCase() !== label.toLowerCase());
    arr.unshift(sample);
    writeSavedSamples(arr.slice(0, 12));
    renderSavedSamples();
    statusMsg.textContent = `Saved custom sample "${label}" to browser storage.`;
    statusMsg.className = "text-xs text-cyan-300";
  });

  // -------------------------------------------------------------------------
  // Batch CSV Evaluation Panel
  // -------------------------------------------------------------------------
  function renderBatchDistributionChart(dist) {
    if (!dist) return;
    destroyChart("batchDist");
    charts.batchDist = new Chart(document.getElementById("batchDistChart"), {
      type: "bar",
      data: {
        labels: QUALITY_ORDER,
        datasets: [
          {
            label: "Samples",
            data: QUALITY_ORDER.map((c) => dist[c] || 0),
            backgroundColor: QUALITY_ORDER.map((c) => `${QUALITY_STYLE[c].hex}cc`),
            borderColor: QUALITY_ORDER.map((c) => QUALITY_STYLE[c].hex),
            borderWidth: 1.5,
            borderRadius: 8,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          y: { beginAtZero: true, ticks: { precision: 0 }, grid: { color: "rgba(148,163,184,0.1)" } },
          x: { grid: { display: false } },
        },
      },
    });
  }

  async function runBatchCsvText(csvText, sourceLabel) {
    const status = document.getElementById("batchStatusMsg");
    const wrap = document.getElementById("batchResultsWrap");
    status.classList.remove("hidden");
    status.className = "text-xs rounded-xl px-4 py-2.5 bg-cyan-500/15 border border-cyan-400/35 text-cyan-200";
    status.textContent = `Running batch inference on "${sourceLabel}"...`;

    try {
      const resp = await fetch(`${API_BASE}/api/predict-batch`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ csv_text: csvText }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Batch prediction failed.");

      lastBatchCsv = data.output_csv || "";
      lastBatchDist = data.class_distribution;

      const topClass = QUALITY_ORDER.reduce(
        (best, cls) => ((data.class_distribution[cls] || 0) > (data.class_distribution[best] || 0) ? cls : best),
        "Excellent"
      );
      const accDisplay = data.accuracy_pct !== null ? `${data.accuracy_pct.toFixed(1)}%` : "N/A";
      const mismatchCount =
        typeof data.mismatched_count === "number"
          ? data.mismatched_count
          : data.labeled_count - data.correct_count;
      const accSub =
        data.labeled_count > 0
          ? `${data.correct_count} / ${data.labeled_count} Matched · ${mismatchCount} Mismatched`
          : "No ground-truth column";

      document.getElementById("batchKpiCards").innerHTML = `
        <div class="glass-card rounded-2xl p-4">
          <div class="text-[10.5px] uppercase tracking-wider text-slate-400">Total Rows</div>
          <div class="text-2xl font-extrabold font-mono-num text-white mt-1">${fmtInt(data.total_rows)}</div>
          <div class="text-[10.5px] text-slate-400 mt-0.5">${fmtInt(data.processed)} processed · ${data.failed} skipped</div>
        </div>
        <div class="glass-card rounded-2xl p-4 border-emerald-500/30">
          <div class="text-[10.5px] uppercase tracking-wider text-emerald-300">Live Validation Accuracy</div>
          <div class="text-2xl font-extrabold font-mono-num text-emerald-300 mt-1">${accDisplay}</div>
          <div class="text-[10.5px] text-slate-400 mt-0.5">vs. true CCME_WQI labels</div>
        </div>
        <div class="glass-card rounded-2xl p-4 border-cyan-500/25">
          <div class="text-[10.5px] uppercase tracking-wider text-cyan-300">Matched vs. Mismatched</div>
          <div class="text-xl sm:text-2xl font-extrabold font-mono-num text-cyan-300 mt-1">${data.labeled_count > 0 ? `${data.correct_count} / ${data.labeled_count}` : "—"}</div>
          <div class="text-[10.5px] text-slate-400 mt-0.5">${accSub}</div>
        </div>
        <div class="glass-card rounded-2xl p-4">
          <div class="text-[10.5px] uppercase tracking-wider text-slate-400">Top Predicted Class</div>
          <div class="text-2xl font-extrabold mt-1 ${(QUALITY_STYLE[topClass] || {}).text || "text-white"}">${topClass}</div>
          <div class="text-[10.5px] text-slate-400 mt-0.5">${data.class_distribution[topClass] || 0} samples</div>
        </div>`;

      document.getElementById("batchTableBody").innerHTML = data.results
        .map((r) => {
          const st = QUALITY_STYLE[r.prediction] || QUALITY_STYLE.Fair;
          const actualCell = r.actual
            ? `<span class="${r.match ? "text-emerald-300" : "text-rose-300"} font-semibold">${r.actual} ${r.match ? "✓" : "✗"}</span>`
            : `<span class="text-slate-500">—</span>`;
          return `
            <tr class="hover:bg-slate-800/35">
              <td class="py-2.5 px-2 font-mono-num text-slate-500">${r.row}</td>
              <td class="py-2.5 px-2 font-semibold text-slate-200">${r.station}</td>
              <td class="py-2.5 px-2 text-slate-300">${r.country}</td>
              <td class="py-2.5 px-2 font-mono-num text-slate-400">${r.orthophosphate} / ${r.ammonia}</td>
              <td class="py-2.5 px-2"><span class="px-2 py-0.5 rounded-full text-[10.5px] font-bold ${st.badge}">${r.prediction}</span></td>
              <td class="py-2.5 px-2 font-mono-num text-slate-200">${(r.confidence * 100).toFixed(1)}%</td>
              <td class="py-2.5 px-2 text-right">${actualCell}</td>
            </tr>`;
        })
        .join("");

      wrap.classList.remove("hidden");
      renderBatchDistributionChart(lastBatchDist);
      status.className = "text-xs rounded-xl px-4 py-2.5 bg-emerald-500/15 border border-emerald-400/35 text-emerald-200";
      status.textContent = `Completed batch evaluation for ${data.processed} sample(s) from "${sourceLabel}".`;
    } catch (err) {
      status.className = "text-xs rounded-xl px-4 py-2.5 bg-rose-500/15 border border-rose-400/35 text-rose-200";
      status.textContent = `Error: ${err.message}`;
    }
  }

  document.getElementById("batchFileInput")?.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    await runBatchCsvText(text, file.name);
  });

  const dropzone = document.getElementById("batchDropzone");
  if (dropzone) {
    ["dragenter", "dragover"].forEach((evt) =>
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.add("border-teal-400");
      })
    );
    ["dragleave", "drop"].forEach((evt) =>
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.remove("border-teal-400");
      })
    );
    dropzone.addEventListener("drop", async (e) => {
      const file = e.dataTransfer?.files?.[0];
      if (!file) return;
      const text = await file.text();
      await runBatchCsvText(text, file.name);
    });
  }

  document.getElementById("runSampleBatchBtn")?.addEventListener("click", async () => {
    try {
      const resp = await fetch(`${API_BASE}/api/batch-template`);
      const text = await resp.text();
      await runBatchCsvText(text, "aquasense_validation_50_rows.csv");
    } catch (err) {
      const status = document.getElementById("batchStatusMsg");
      status.classList.remove("hidden");
      status.textContent = `Failed to load sample CSV: ${err.message}`;
    }
  });

  document.getElementById("downloadBatchCsvBtn")?.addEventListener("click", () => {
    if (!lastBatchCsv) return;
    const blob = new Blob([lastBatchCsv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "aquasense_batch_predictions.csv";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  });

  async function runPrediction() {
    const form = document.getElementById("predictionForm");
    if (!form.reportValidity()) return;

    const btn = document.getElementById("predictSubmitBtn");
    const statusMsg = document.getElementById("predictStatusMsg");
    const payload = {
      Country: document.getElementById("f-country").value,
      "Waterbody Type": document.getElementById("f-waterbody").value,
      "Ammonia (mg/l)": Number(document.getElementById("f-ammonia").value),
      "Biochemical Oxygen Demand (mg/l)": Number(document.getElementById("f-bod").value),
      "Dissolved Oxygen (mg/l)": Number(document.getElementById("f-do").value),
      "Orthophosphate (mg/l)": Number(document.getElementById("f-orthophosphate").value),
      "pH (ph units)": Number(document.getElementById("f-ph").value),
      "Temperature (cel)": Number(document.getElementById("f-temperature").value),
      "Nitrogen (mg/l)": Number(document.getElementById("f-nitrogen").value),
      "Nitrate (mg/l)": Number(document.getElementById("f-nitrate").value),
      Year: Number(document.getElementById("f-year").value),
      Month: Number(document.getElementById("f-month").value),
    };

    btn.disabled = true;
    statusMsg.textContent = "Classifying sample with Area-Validated Decision Tree...";
    statusMsg.className = "text-xs text-cyan-300";

    try {
      const resp = await fetch(`${API_BASE}/api/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok) {
        const detail = typeof data.detail === "string" ? data.detail : "Validation error — check your inputs.";
        throw new Error(detail);
      }
      renderPredictionResult(data);
      statusMsg.textContent = `Predicted: ${data.prediction} (${(data.confidence * 100).toFixed(1)}% confidence)`;
      statusMsg.className = `text-xs font-semibold ${(QUALITY_STYLE[data.prediction] || {}).text || "text-emerald-300"}`;
    } catch (err) {
      statusMsg.textContent = `Error: ${err.message}`;
      statusMsg.className = "text-xs text-rose-400";
    } finally {
      btn.disabled = false;
    }
  }

  document.getElementById("predictionForm").addEventListener("submit", (e) => {
    e.preventDefault();
    runPrediction();
  });

  document.getElementById("resetFormBtn").addEventListener("click", () => {
    setTimeout(() => {
      activeGroundTruth = null;
      document.getElementById("resultEmpty").classList.remove("hidden");
      document.getElementById("resultPanel").classList.add("hidden");
      document.getElementById("groundTruthBadge")?.classList.add("hidden");
      document.getElementById("diagnosticsPanel")?.classList.add("hidden");
      document.getElementById("liveFeedBanner")?.classList.add("hidden");
      const msg = document.getElementById("predictStatusMsg");
      msg.textContent = "Inputs cleared — ready for classification";
      msg.className = "text-xs text-slate-400";
    }, 0);
  });

  // -------------------------------------------------------------------------
  // Module 3: Model Performance Comparison
  // -------------------------------------------------------------------------
  function renderModels() {
    if (!overviewData) return;
    const rows = overviewData.model_comparison;

    // Populate styled table
    const tbody = document.getElementById("modelTableBody");
    tbody.innerHTML = rows
      .map(
        (m) => `
        <tr class="${m.is_best ? "bg-emerald-500/5" : "hover:bg-slate-800/35"} transition">
          <td class="py-3.5 px-3">
            <div class="flex items-center gap-2.5">
              <div class="font-bold text-white">${m.algorithm}</div>
              ${m.is_best ? `<span class="px-2 py-0.5 rounded-full text-[10px] font-bold uppercase tracking-wider best-badge">Best Model</span>` : ""}
            </div>
            <div class="text-[11px] text-slate-400">${m.family} · ${m.note}</div>
          </td>
          <td class="py-3.5 px-3 font-mono-num">
            <div class="font-bold ${m.is_best ? "text-emerald-300" : "text-slate-200"}">${m.accuracy.toFixed(2)}%</div>
            <div class="w-24 h-1.5 rounded-full bg-slate-950 mt-1 overflow-hidden">
              <div class="h-full rounded-full ${m.is_best ? "bg-emerald-400" : "bg-teal-500/70"}" style="width:${m.accuracy}%"></div>
            </div>
          </td>
          <td class="py-3.5 px-3 font-mono-num text-slate-300">${m.macro_precision.toFixed(2)}%</td>
          <td class="py-3.5 px-3 font-mono-num text-slate-300">${m.macro_recall.toFixed(2)}%</td>
          <td class="py-3.5 px-3 font-mono-num font-semibold ${m.is_best ? "text-teal-300" : "text-slate-200"}">${m.macro_f1.toFixed(2)}%</td>
          <td class="py-3.5 px-3 font-mono-num text-slate-300">${m.weighted_f1.toFixed(2)}%</td>
          <td class="py-3.5 px-3 text-right">
            ${
              m.is_best
                ? `<span class="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11px] font-semibold bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">Deployed Live</span>`
                : `<span class="inline-flex items-center px-2.5 py-1 rounded-full text-[11px] font-medium bg-slate-800/80 text-slate-400 border border-slate-700/70">Evaluated</span>`
            }
          </td>
        </tr>`
      )
      .join("");

    // Grouped Bar Chart
    destroyChart("modelComp");
    charts.modelComp = new Chart(document.getElementById("modelComparisonChart"), {
      type: "bar",
      data: {
        labels: rows.map((r) => r.algorithm),
        datasets: [
          {
            label: "Accuracy (%)",
            data: rows.map((r) => r.accuracy),
            backgroundColor: "rgba(16, 185, 129, 0.85)",
            borderRadius: 6,
          },
          {
            label: "Macro F1 (%)",
            data: rows.map((r) => r.macro_f1),
            backgroundColor: "rgba(20, 184, 166, 0.8)",
            borderRadius: 6,
          },
          {
            label: "Weighted F1 (%)",
            data: rows.map((r) => r.weighted_f1),
            backgroundColor: "rgba(6, 182, 212, 0.72)",
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: "top", labels: { boxWidth: 12, padding: 16, color: "#cbd5e1" } },
          tooltip: {
            backgroundColor: "rgba(2,6,23,0.95)",
            borderColor: "rgba(45,212,191,0.35)",
            borderWidth: 1,
            callbacks: {
              label: (ctx) => ` ${ctx.dataset.label}: ${ctx.raw.toFixed(2)}%`,
            },
          },
        },
        scales: {
          y: {
            min: 70,
            max: 102,
            grid: { color: "rgba(148,163,184,0.1)" },
            ticks: { callback: (v) => `${v}%` },
          },
          x: { grid: { display: false } },
        },
      },
    });
  }

  // -------------------------------------------------------------------------
  // Module 4: Multi-Class ROC Curves
  // -------------------------------------------------------------------------
  function renderRoc() {
    if (!overviewData) return;
    const curves = overviewData.roc_curves[currentRocModel] || [];

    // AUC Cards
    const aucEl = document.getElementById("rocAucCards");
    aucEl.innerHTML = curves
      .map((c) => {
        const st = QUALITY_STYLE[c.label];
        return `
          <div class="flex items-center justify-between p-3 rounded-xl bg-slate-950/65 border border-slate-800">
            <div class="flex items-center gap-2.5">
              <span class="w-3 h-3 rounded-full" style="background:${c.color}"></span>
              <div>
                <div class="text-xs font-bold text-white">${c.label}</div>
                <div class="text-[10px] font-mono-num text-slate-400">TPR ${(c.tpr * 100).toFixed(2)}% · FPR ${(c.fpr * 100).toFixed(3)}%</div>
              </div>
            </div>
            <span class="font-mono-num text-xs font-bold px-2.5 py-1 rounded-lg ${st.badge}">
              AUC ${c.auc.toFixed(4)}
            </span>
          </div>`;
      })
      .join("");

    const datasets = curves.map((c) => ({
      label: `${c.label} (AUC = ${c.auc.toFixed(4)})`,
      data: c.points,
      borderColor: c.color,
      backgroundColor: `${c.color}18`,
      borderWidth: 2.5,
      pointRadius: [0, 5, 0, 0, 0],
      pointHoverRadius: 6,
      pointBackgroundColor: c.color,
      tension: 0.25,
      fill: false,
    }));

    datasets.push({
      label: "Random Classifier (AUC = 0.5000)",
      data: [
        { x: 0, y: 0 },
        { x: 1, y: 1 },
      ],
      borderColor: "rgba(148,163,184,0.45)",
      borderWidth: 1.5,
      borderDash: [6, 6],
      pointRadius: 0,
      fill: false,
    });

    destroyChart("roc");
    charts.roc = new Chart(document.getElementById("rocChart"), {
      type: "line",
      data: { datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "nearest", intersect: false },
        plugins: {
          legend: { position: "bottom", labels: { boxWidth: 12, padding: 14, color: "#cbd5e1", font: { size: 11 } } },
          tooltip: {
            backgroundColor: "rgba(2,6,23,0.95)",
            borderColor: "rgba(45,212,191,0.35)",
            borderWidth: 1,
            callbacks: {
              label: (ctx) => ` ${ctx.dataset.label} | FPR: ${ctx.parsed.x.toFixed(4)}, TPR: ${ctx.parsed.y.toFixed(4)}`,
            },
          },
        },
        scales: {
          x: {
            type: "linear",
            min: 0,
            max: 1,
            title: { display: true, text: "False Positive Rate (1 − Specificity)", color: "#cbd5e1" },
            grid: { color: "rgba(148,163,184,0.1)" },
          },
          y: {
            type: "linear",
            min: 0,
            max: 1.02,
            title: { display: true, text: "True Positive Rate (Sensitivity / Recall)", color: "#cbd5e1" },
            grid: { color: "rgba(148,163,184,0.1)" },
          },
        },
      },
    });
  }

  document.querySelectorAll("[data-roc-model]").forEach((btn) => {
    btn.addEventListener("click", () => {
      currentRocModel = btn.dataset.rocModel;
      document.querySelectorAll("[data-roc-model]").forEach((b) => b.classList.toggle("active", b === btn));
      renderRoc();
    });
  });

  // -------------------------------------------------------------------------
  // Module 5: Interactive Confusion Matrix Heatmap
  // -------------------------------------------------------------------------
  const cmTooltip = document.getElementById("cmTooltip");

  function renderConfusionMatrix() {
    if (!overviewData) return;
    const labels = overviewData.confusion_matrices.labels;
    const info = overviewData.confusion_matrices[currentCmModel];
    const matrix = info.matrix;

    document.getElementById("cmTitle").innerHTML = `<i data-lucide="grid-3x3" class="w-5 h-5 text-teal-400"></i> ${info.title} — Confusion Matrix`;
    document.getElementById("cmSubtitle").textContent = info.subtitle;
    if (window.lucide) lucide.createIcons();

    const correct = matrix.reduce((sum, row, i) => sum + row[i], 0);
    const errors = info.total - correct;

    document.getElementById("cmSummaryBar").innerHTML = `
      <div class="p-3 rounded-xl bg-slate-950/70 border border-slate-800 text-center">
        <div class="text-[10px] uppercase tracking-wider text-slate-400">Test Records</div>
        <div class="text-lg font-extrabold font-mono-num text-white mt-0.5">${fmtInt(info.total)}</div>
      </div>
      <div class="p-3 rounded-xl bg-emerald-950/35 border border-emerald-500/30 text-center">
        <div class="text-[10px] uppercase tracking-wider text-emerald-300">Correctly Classified</div>
        <div class="text-lg font-extrabold font-mono-num text-emerald-300 mt-0.5">${fmtInt(correct)}</div>
      </div>
      <div class="p-3 rounded-xl bg-rose-950/30 border border-rose-500/25 text-center">
        <div class="text-[10px] uppercase tracking-wider text-rose-300">Misclassified</div>
        <div class="text-lg font-extrabold font-mono-num text-rose-300 mt-0.5">${fmtInt(errors)}</div>
      </div>
      <div class="p-3 rounded-xl bg-slate-950/70 border border-teal-500/30 text-center">
        <div class="text-[10px] uppercase tracking-wider text-teal-300">Accuracy / Macro F1</div>
        <div class="text-lg font-extrabold font-mono-num text-teal-300 mt-0.5">${info.accuracy.toFixed(2)}% / ${info.macro_f1.toFixed(2)}%</div>
      </div>`;

    // Build heatmap cells
    const grid = document.getElementById("confusionMatrixGrid");
    const maxDiag = Math.max(...matrix.map((row, i) => row[i]));
    const maxOff = Math.max(1, ...matrix.flatMap((row, r) => row.filter((_, c) => r !== c)));

    let html = `<div class="flex items-end justify-end pr-2 pb-1 text-[10px] font-bold uppercase tracking-wider text-slate-500">True ↓</div>`;
    labels.forEach((col) => {
      html += `<div class="text-center text-xs font-bold py-1.5" style="color:${QUALITY_STYLE[col].hex}">${col}</div>`;
    });

    matrix.forEach((row, r) => {
      const rowTotal = row.reduce((a, b) => a + b, 0);
      html += `<div class="flex items-center justify-end pr-2.5 text-xs font-bold" style="color:${QUALITY_STYLE[labels[r]].hex}">${labels[r]}</div>`;
      row.forEach((val, c) => {
        const isDiag = r === c;
        const rowPct = rowTotal ? (val / rowTotal) * 100 : 0;
        let bg, border, textCls;

        if (isDiag) {
          const intensity = 0.25 + 0.6 * Math.sqrt(val / maxDiag);
          bg = `rgba(16, 185, 129, ${intensity.toFixed(2)})`;
          border = `rgba(52, 211, 153, ${Math.min(0.85, intensity + 0.15).toFixed(2)})`;
          textCls = "text-white font-bold";
        } else if (val === 0) {
          bg = "rgba(15, 23, 42, 0.45)";
          border = "rgba(148, 163, 184, 0.08)";
          textCls = "text-slate-600";
        } else {
          const intensity = 0.16 + 0.58 * Math.sqrt(val / maxOff);
          bg = `rgba(244, 63, 94, ${intensity.toFixed(2)})`;
          border = `rgba(251, 113, 133, ${Math.min(0.8, intensity + 0.12).toFixed(2)})`;
          textCls = "text-rose-100 font-semibold";
        }

        const displayVal = currentCmMode === "counts" ? fmtInt(val) : `${rowPct.toFixed(val === 0 ? 0 : 2)}%`;
        const subVal = currentCmMode === "counts" ? `${rowPct.toFixed(val === 0 ? 0 : 1)}%` : fmtInt(val);

        html += `
          <div
            class="cm-cell"
            style="background:${bg}; border-color:${border}"
            data-true="${labels[r]}"
            data-pred="${labels[c]}"
            data-count="${val}"
            data-pct="${rowPct.toFixed(3)}"
            data-diag="${isDiag}"
          >
            <div class="font-mono-num text-sm ${textCls}">${displayVal}</div>
            <div class="font-mono-num text-[10px] ${val === 0 ? "text-slate-700" : "text-slate-200/80"} mt-0.5">${subVal}</div>
          </div>`;
      });
    });

    grid.innerHTML = html;

    // Bind floating tooltip handlers
    grid.querySelectorAll(".cm-cell").forEach((cell) => {
      cell.addEventListener("mouseenter", () => {
        const isDiag = cell.dataset.diag === "true";
        const tag = isDiag
          ? `<span class="text-emerald-400 font-bold">Correct</span>`
          : `<span class="text-rose-400 font-bold">Misclassified</span>`;
        cmTooltip.innerHTML = `
          <div class="flex items-center justify-between gap-4 mb-1">${tag}<span class="font-mono-num text-slate-400">${cell.dataset.pct}% of row</span></div>
          <div class="text-slate-300">True: <strong class="text-white">${cell.dataset.true}</strong></div>
          <div class="text-slate-300">Predicted: <strong class="text-white">${cell.dataset.pred}</strong></div>
          <div class="text-slate-300">Count: <strong class="font-mono-num text-teal-300">${fmtInt(cell.dataset.count)}</strong></div>`;
        cmTooltip.classList.add("visible");
      });
      cell.addEventListener("mousemove", (e) => {
        cmTooltip.style.left = `${e.clientX}px`;
        cmTooltip.style.top = `${e.clientY}px`;
      });
      cell.addEventListener("mouseleave", () => cmTooltip.classList.remove("visible"));
    });
  }

  document.querySelectorAll("[data-cm-model]").forEach((btn) => {
    btn.addEventListener("click", () => {
      currentCmModel = btn.dataset.cmModel;
      document.querySelectorAll("[data-cm-model]").forEach((b) => b.classList.toggle("active", b === btn));
      renderConfusionMatrix();
    });
  });

  document.querySelectorAll("[data-cm-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      currentCmMode = btn.dataset.cmMode;
      document.querySelectorAll("[data-cm-mode]").forEach((b) => b.classList.toggle("active", b === btn));
      renderConfusionMatrix();
    });
  });

  // -------------------------------------------------------------------------
  // Module 6: Feature Importance (Side-by-Side)
  // -------------------------------------------------------------------------
  function renderFeatures() {
    if (!overviewData) return;
    const builtin = overviewData.feature_importance.builtin;
    const perm = overviewData.feature_importance.permutation;

    const palette = [
      "#10b981",
      "#14b8a6",
      "#06b6d4",
      "#38bdf8",
      "#818cf8",
      "#a78bfa",
      "#94a3b8",
      "#64748b",
    ];

    destroyChart("builtinFeat");
    charts.builtinFeat = new Chart(document.getElementById("builtinFeatureChart"), {
      type: "bar",
      data: {
        labels: builtin.map((f) => f.feature),
        datasets: [
          {
            label: "Importance (%)",
            data: builtin.map((f) => f.value),
            backgroundColor: palette.map((c) => `${c}cc`),
            borderColor: palette,
            borderWidth: 1.5,
            borderRadius: 7,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: "rgba(2,6,23,0.95)",
            borderColor: "rgba(45,212,191,0.35)",
            borderWidth: 1,
            callbacks: { label: (ctx) => ` ${ctx.raw.toFixed(2)}% of total splits` },
          },
        },
        scales: {
          x: {
            beginAtZero: true,
            max: 75,
            grid: { color: "rgba(148,163,184,0.1)" },
            ticks: { callback: (v) => `${v}%` },
          },
          y: { grid: { display: false } },
        },
      },
    });

    destroyChart("permFeat");
    charts.permFeat = new Chart(document.getElementById("permFeatureChart"), {
      type: "bar",
      data: {
        labels: perm.map((f) => f.feature),
        datasets: [
          {
            label: "Macro F1 Drop",
            data: perm.map((f) => f.value),
            backgroundColor: palette.map((c) => `${c}cc`),
            borderColor: palette,
            borderWidth: 1.5,
            borderRadius: 7,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: "rgba(2,6,23,0.95)",
            borderColor: "rgba(45,212,191,0.35)",
            borderWidth: 1,
            callbacks: {
              label: (ctx) => {
                const item = perm[ctx.dataIndex];
                return ` Δ Macro F1: ${item.value.toFixed(5)} (±${item.std.toFixed(5)})`;
              },
            },
          },
        },
        scales: {
          x: {
            beginAtZero: true,
            max: 0.78,
            grid: { color: "rgba(148,163,184,0.1)" },
          },
          y: { grid: { display: false } },
        },
      },
    });
  }

  function renderActiveSectionCharts() {
    if (!overviewData) return;
    if (activeSection === "overview") renderOverview();
    else if (activeSection === "batch" && lastBatchDist) renderBatchDistributionChart(lastBatchDist);
    else if (activeSection === "models") renderModels();
    else if (activeSection === "roc") renderRoc();
    else if (activeSection === "matrix") renderConfusionMatrix();
    else if (activeSection === "features") renderFeatures();
  }

  // -------------------------------------------------------------------------
  // Bootstrap: Load /api/health and /api/overview
  // -------------------------------------------------------------------------
  async function init() {
    if (window.lucide) lucide.createIcons();
    animateCountUps();

    const sidebarBadge = document.getElementById("sidebarApiBadge");
    const heroDot = document.getElementById("heroApiDot");

    try {
      const [healthRes, overviewRes, stationsRes, gtRes] = await Promise.all([
        fetch(`${API_BASE}/api/health`),
        fetch(`${API_BASE}/api/overview`),
        fetch(`${API_BASE}/api/stations`),
        fetch(`${API_BASE}/api/ground-truth-samples`),
      ]);
      if (!healthRes.ok || !overviewRes.ok) throw new Error("API returned non-OK status");

      const health = await healthRes.json();
      overviewData = await overviewRes.json();
      const stationsData = stationsRes.ok ? await stationsRes.json() : null;
      const gtData = gtRes.ok ? await gtRes.json() : null;

      sidebarBadge.innerHTML = `<span class="pulse-dot text-emerald-400"></span> Online`;
      sidebarBadge.className = "inline-flex items-center gap-1.5 text-[11px] font-semibold text-emerald-300";
      heroDot.className = "pulse-dot text-emerald-400";

      document.getElementById("heroModelBadge").textContent = overviewData.model.short_name;
      document.getElementById("heroAccBadge").textContent = `${(health.validation_accuracy * 100).toFixed(2)}%`;
      const metaEl = document.getElementById("sidebarEngineMeta");
      if (metaEl && health.sklearn_version) {
        metaEl.innerHTML = `FastAPI · scikit-learn ${health.sklearn_version}<br />10 Live APIs · <span class="text-slate-300">CCME_WQI</span>`;
      }

      populateSelects(health.countries, health.waterbody_types);
      if (stationsData) populateStationControls(stationsData);
      if (gtData) populateGroundTruthExplorer(gtData);
      renderSavedSamples();
      renderOverview();
      // Pre-render confusion matrix data structure silently
      renderModels();
      renderConfusionMatrix();
      renderRoc();
      renderFeatures();
    } catch (err) {
      sidebarBadge.innerHTML = `<span class="pulse-dot text-rose-400"></span> Offline`;
      sidebarBadge.className = "inline-flex items-center gap-1.5 text-[11px] font-semibold text-rose-300";
      heroDot.className = "pulse-dot text-rose-400";
      const msg = document.getElementById("predictStatusMsg");
      msg.textContent = "Backend unreachable — start the server with 'python run.py'.";
      msg.className = "text-xs text-rose-400";
    }
  }

  init();
})();
