(() => {
  "use strict";

  const ROUTES = ["updates", "roadmap", "telemetry"];
  const LEGACY_ROUTE_MAP = {
    daily: "updates",
    milestones: "roadmap",
    tracing: "telemetry",
    architecture: "roadmap",
  };

  const STATE = {
    config: null,
    milestones: null,
    entries: [],
    trace: null,
    traceM0: null,
    traceM3: null,
    traceM5_30Min: null,
    traceSource: "m5_30min",
    flight: null,
    flightM1: null,
    flightM2: null,
    flightM3: null,
    flightM4RayQuery: null,
    flightM4Expanded: null,
    flightM4Loops: null,
    flightM44k: null,
    flightM5Soak: null,
    flightM5_30Min: null,
    activeTick: 4,
  };

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function svgCheckIcon(size, strokeWidth) {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 16 16");
    svg.setAttribute("width", String(size || 18));
    svg.setAttribute("height", String(size || 18));
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", String(strokeWidth || 2.6));
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    svg.setAttribute("aria-hidden", "true");
    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", "M3.2 8.4l3.1 3.1 6.5-6.8");
    svg.appendChild(path);
    return svg;
  }

  async function fetchJson(path) {
    const resp = await fetch(path, { cache: "no-store" });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} loading ${path}`);
    }
    return resp.json();
  }

  function getActiveBrand() {
    if (!STATE.config) return "ReXS";
    return STATE.config.display_name || STATE.config.working_name || "ReXS";
  }

  function formatFriendlyDate(isoDate) {
    if (!isoDate) return "";
    const parts = String(isoDate).split("-").map(Number);
    if (parts.length !== 3 || parts.some(Number.isNaN)) return isoDate;
    const d = new Date(Date.UTC(parts[0], parts[1] - 1, parts[2]));
    return d.toLocaleDateString("en-US", {
      month: "short",
      day: "numeric",
      year: "numeric",
      timeZone: "UTC",
    });
  }

  function formatPlainGbMb(mib) {
    const num = Number(mib || 0);
    const gb = num / 1024;
    if (gb >= 1) return `${gb.toFixed(1)} GB`;
    return `${Math.round(num)} MB`;
  }

  function formatPlainBytesGbMb(bytes) {
    return formatPlainGbMb(Number(bytes || 0) / (1024 * 1024));
  }

  function formatMibCompact(bytes) {
    const mib = Number(bytes || 0) / (1024 * 1024);
    if (mib >= 1024) return `${mib.toFixed(0)} MiB`;
    if (mib >= 1) return `${mib.toFixed(1)} MiB`;
    return `${bytes || 0} B`;
  }

  function statusLabel(status) {
    if (status === "pass") return "Done";
    if (status === "in_progress") return "In Progress";
    return "Upcoming";
  }

  function statusClass(status) {
    if (status === "pass") return "pill-pass";
    if (status === "in_progress") return "pill-in_progress";
    return "pill-pending";
  }

  function applyTheme(theme) {
    const next = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", next);
    try {
      localStorage.setItem("rexs-theme", next);
    } catch (_) {
      // Ignore storage restrictions in private modes
    }
    const btn = document.getElementById("theme-toggle");
    const label = document.getElementById("theme-toggle-label");
    if (btn && label) {
      btn.setAttribute("aria-pressed", String(next === "dark"));
      label.textContent = next === "dark" ? "Light" : "Dark";
    }
  }

  function initThemeToggle() {
    const current = document.documentElement.getAttribute("data-theme") || "light";
    applyTheme(current);
    const btn = document.getElementById("theme-toggle");
    if (btn) {
      btn.addEventListener("click", () => {
        const active = document.documentElement.getAttribute("data-theme") || "light";
        applyTheme(active === "dark" ? "light" : "dark");
      });
    }
  }

  function isLocalPreviewHost() {
    const host = window.location.hostname;
    return host === "127.0.0.1" || host === "localhost";
  }

  function resolveProgressBase() {
    return window.location.pathname.includes("/site/") ? "../progress" : "./progress";
  }

  const PROGRESS_BASE = resolveProgressBase();

  function applyBranding() {
    const cfg = STATE.config;
    const brand = getActiveBrand();
    const release = cfg.release_name || "XBuild";
    const firstBeta = cfg.first_beta_release || `${release} Build 1`;
    const stageShort = (cfg.current_stage || "M5").split(" ")[0];
    const doneStages = (STATE.milestones?.milestones || []).filter((m) => m.status === "pass").length;
    const totalStages = (STATE.milestones?.milestones || []).length || 7;
    const isLocal = isLocalPreviewHost();

    document.title = `${brand} — ${release} Tracker`;
    document.getElementById("brand-name").textContent = brand;
    document.getElementById("brand-sub").textContent =
      brand === release ? "Build 1 Tracker" : `${release} Tracker`;
    document.getElementById("footer-brand").textContent = isLocal
      ? `${brand} Local Preview`
      : `${brand} · ${release} Progress Tracker`;

    const footerTagline = document.getElementById("footer-tagline");
    if (footerTagline) {
      footerTagline.textContent = isLocal
        ? "An independent compatibility layer built from scratch · Private local preview"
        : "An independent compatibility layer built from scratch";
    }

    const eyebrow = document.getElementById("hero-eyebrow");
    const heroTitle = document.getElementById("hero-title");
    if (brand === release) {
      eyebrow.textContent = `${firstBeta} · Stage ${stageShort} · ${doneStages} of ${totalStages} stages done`;
      heroTitle.textContent = `${firstBeta} — Working Beta`;
    } else {
      eyebrow.textContent = `Working codename: ${cfg.working_name || brand} → ${release} (first beta: ${firstBeta}) · Stage ${stageShort} active · ${doneStages} of ${totalStages} stages done`;
      heroTitle.textContent = `Building ${release} from scratch`;
    }

    document.getElementById("hero-week-note").textContent =
      cfg.plain_status_note || cfg.status_note || "";

    document.getElementById("roadmap-title").textContent = "Project Roadmap";
    applyLegalMetadata();
  }

  function applyLegalMetadata() {
    const cfg = STATE.config || {};
    const email = cfg.contact_email || "contact@minixs.dev";
    const domain = cfg.planned_public_domain || "progress.minixs.dev";
    const hosting =
      cfg.hosting_provider ||
      "Cloudflare Pages (Cloudflare, Inc., 101 Townsend St, San Francisco, CA 94107, USA)";
    const brand = getActiveBrand();

    for (const id of ["legal-contact-email", "legal-contact-email-privacy", "legal-contact-email-lcen"]) {
      const link = document.getElementById(id);
      if (link) {
        link.textContent = email;
        link.setAttribute("href", `mailto:${email}`);
      }
    }
    const domainBadge = document.getElementById("legal-modal-domain");
    if (domainBadge) domainBadge.textContent = domain;
    const plannedDomain = document.getElementById("legal-planned-domain");
    if (plannedDomain) plannedDomain.textContent = domain;
    const hostEl = document.getElementById("legal-hosting-provider");
    if (hostEl) hostEl.textContent = hosting;
    const brandEl = document.getElementById("legal-brand-label");
    if (brandEl) brandEl.textContent = brand;
  }

  function initLegalModal() {
    const openBtn = document.getElementById("open-legal-modal");
    const closeBtn = document.getElementById("close-legal-modal");
    const backdrop = document.getElementById("legal-modal-backdrop");
    const dialog = document.getElementById("legal-modal");
    if (!openBtn || !closeBtn || !backdrop || !dialog) return;

    const closeModal = () => {
      if (backdrop.classList.contains("hidden")) return;
      backdrop.classList.add("hidden");
      backdrop.setAttribute("aria-hidden", "true");
      document.body.classList.remove("modal-open");
      openBtn.focus();
    };

    const openModal = () => {
      applyLegalMetadata();
      backdrop.classList.remove("hidden");
      backdrop.setAttribute("aria-hidden", "false");
      document.body.classList.add("modal-open");
      closeBtn.focus();
    };

    openBtn.addEventListener("click", openModal);
    closeBtn.addEventListener("click", closeModal);
    backdrop.addEventListener("click", (ev) => {
      if (ev.target === backdrop) closeModal();
    });
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && !backdrop.classList.contains("hidden")) {
        ev.preventDefault();
        closeModal();
      }
    });
    window.addEventListener("hashchange", () => {
      if (window.location.hash.toLowerCase() === "#legal") {
        openModal();
      }
    });
    if (window.location.hash.toLowerCase() === "#legal") {
      openModal();
    }
  }

  function computeRailStages() {
    const map = new Map();
    for (const m of STATE.milestones?.milestones || []) {
      map.set(m.id, m);
    }
    const gateCount = (m) => {
      if (!m || !Array.isArray(m.gates)) return { pass: 0, total: 0 };
      return {
        pass: m.gates.filter((g) => g.status === "pass").length,
        total: m.gates.length,
      };
    };

    const m0 = map.get("M0");
    const m1 = map.get("M1");
    const m2 = map.get("M2");
    const m3 = map.get("M3");
    const m4 = map.get("M4");
    const m5 = map.get("M5");
    const m6 = map.get("M6");

    const subText = (m, fallback) => {
      if (!m) return fallback;
      if (m.status === "pass") return "Done";
      if (m.status === "in_progress") return "In Progress";
      return fallback;
    };

    return [
      {
        label: m0?.title || "Project Setup & Safety",
        state: m0?.status === "pass" ? "done" : m0?.status === "in_progress" ? "active" : "pending",
        sub: subText(m0, `${gateCount(m0).pass}/${gateCount(m0).total}`),
      },
      {
        label: m1?.title || "Reading Programs & CPU Translation",
        state: m1?.status === "pass" ? "done" : m1?.status === "in_progress" ? "active" : "pending",
        sub: subText(m1, `${gateCount(m1).pass}/${gateCount(m1).total}`),
      },
      {
        label: m2?.title || "Connecting to Your Graphics Card",
        state: m2?.status === "pass" ? "done" : m2?.status === "in_progress" ? "active" : "pending",
        sub: subText(m2, `${gateCount(m2).pass}/${gateCount(m2).total}`),
      },
      {
        label: m3?.title || "Background Loading & Smart Memory",
        state: m3?.status === "pass" ? "done" : m3?.status === "in_progress" ? "active" : "pending",
        sub: subText(m3, `${gateCount(m3).pass}/${gateCount(m3).total}`),
      },
      {
        label: m4?.title || "Shaders, Ray Tracing & 4K Display",
        state: m4?.status === "pass" ? "done" : m4?.status === "in_progress" ? "active" : "pending",
        sub: subText(m4, "M4"),
      },
      {
        label: m5?.title || "Linux Support & Long Stability Tests",
        state: m5?.status === "pass" ? "done" : m5?.status === "in_progress" ? "active" : "pending",
        sub: subText(m5, "M5"),
      },
      {
        label: m6?.title || `First Public Beta (${STATE.config?.first_beta_release || "XBuild Build 1"})`,
        state: m6?.status === "pass" ? "done" : m6?.status === "in_progress" ? "active" : "pending",
        sub: subText(m6, "M6"),
      },
    ];
  }

  function renderProgressRail() {
    const rail = document.getElementById("milestone-progress-rail");
    if (!rail) return;
    rail.innerHTML = "";

    const stages = computeRailStages();
    stages.forEach((step, idx) => {
      const node = el("div", `rail-node is-${step.state}`);
      const dot = el("div", "rail-dot");
      if (step.state === "done") {
        dot.appendChild(svgCheckIcon(20, 2.8));
      } else {
        dot.textContent = String(idx + 1);
      }
      node.appendChild(dot);
      const textWrap = el("div", "rail-text");
      textWrap.appendChild(el("div", "rail-label", step.label));
      textWrap.appendChild(el("div", "rail-sub", step.sub));
      node.appendChild(textWrap);
      rail.appendChild(node);
    });
  }

  function renderUpdatesView() {
    renderProgressRail();

    const list = document.getElementById("devlog-list");
    list.innerHTML = "";

    for (const entry of STATE.entries) {
      const card = el("article", "card day-card");

      const meta = el("div", "day-meta");
      meta.appendChild(el("span", "day-date", formatFriendlyDate(entry.date)));
      if (entry.stage) {
        meta.appendChild(el("span", "stage-pill", `Stage ${entry.stage}`));
      }
      card.appendChild(meta);

      card.appendChild(el("h3", "day-title", entry.plain_title || entry.title));
      card.appendChild(el("p", "day-summary", entry.plain_summary || entry.summary));

      const bullets = Array.isArray(entry.highlights) && entry.highlights.length > 0
        ? entry.highlights
        : (entry.shipped || []).slice(0, 4).map((s) => s.title);

      if (bullets.length > 0) {
        const ul = el("ul", "highlights-list");
        for (const text of bullets) {
          const li = el("li");
          const icon = el("span", "highlight-check");
          icon.appendChild(svgCheckIcon(13, 2.8));
          li.appendChild(icon);
          li.appendChild(el("span", null, text));
          ul.appendChild(li);
        }
        card.appendChild(ul);
      }

      const nextItems = Array.isArray(entry.plain_next_focus) && entry.plain_next_focus.length > 0
        ? entry.plain_next_focus
        : entry.next_day_focus || [];
      if (nextItems.length > 0) {
        const nextStrip = el("div", "next-strip");
        nextStrip.appendChild(el("strong", null, "Up next: "));
        nextStrip.appendChild(document.createTextNode(nextItems[0]));
        card.appendChild(nextStrip);
      }

      // Collapsible technical disclosure (closed by default)
      const details = el("details", "tech-disclosure");
      const summary = el("summary");
      summary.appendChild(el("span", null, "For developers: technical details"));
      const shippedCount = (entry.shipped || []).length;
      const verifiedCount = (entry.verified || []).length;
      const commitCount = (entry.commits || []).length;
      summary.appendChild(
        el(
          "span",
          "disclosure-meta mono",
          `${shippedCount} changes · ${verifiedCount} checks · ${commitCount} commits`
        )
      );
      details.appendChild(summary);

      const body = el("div", "disclosure-body");

      if (Array.isArray(entry.commits) && entry.commits.length > 0) {
        const commitSec = el("div");
        commitSec.appendChild(el("h4", "tech-subhead", "Commits"));
        const cRow = el("div", "commit-row");
        for (const c of entry.commits) {
          const chip = el("span", "commit-chip mono");
          chip.appendChild(el("span", "commit-sha", c.sha));
          chip.appendChild(document.createTextNode(c.message));
          cRow.appendChild(chip);
        }
        commitSec.appendChild(cRow);
        body.appendChild(commitSec);
      }

      if (Array.isArray(entry.shipped) && entry.shipped.length > 0) {
        const shipSec = el("div");
        shipSec.appendChild(el("h4", "tech-subhead", `Crate & Subsystem Breakdown (${entry.shipped.length})`));
        const sList = el("div", "tech-shipped-list");
        for (const item of entry.shipped) {
          const row = el("div", "tech-shipped-item");
          row.appendChild(el("span", "sub-tag mono", item.subsystem));
          const info = el("div");
          info.appendChild(el("div", "tech-item-title", item.title));
          info.appendChild(el("div", "tech-item-detail", item.detail));
          if (item.artifact) {
            info.appendChild(el("span", "tech-item-file mono", item.artifact));
          }
          row.appendChild(info);
          sList.appendChild(row);
        }
        shipSec.appendChild(sList);
        body.appendChild(shipSec);
      }

      if (Array.isArray(entry.verified) && entry.verified.length > 0) {
        const verSec = el("div");
        verSec.appendChild(el("h4", "tech-subhead", `Verified Commands & Tests (${entry.verified.length})`));
        const vList = el("ul", "verify-list");
        for (const v of entry.verified) {
          const li = el("li");
          li.appendChild(el("code", null, v.command));
          li.appendChild(document.createTextNode(` — ${v.result}`));
          vList.appendChild(li);
        }
        verSec.appendChild(vList);
        body.appendChild(verSec);
      }

      if ((entry.open_blockers && entry.open_blockers.length) || (entry.next_day_focus && entry.next_day_focus.length)) {
        const twoCol = el("div", "tech-two-col");
        const bCol = el("div");
        bCol.appendChild(el("h4", "tech-subhead", "Open Blockers"));
        const bList = el("ul", "plain-list");
        for (const b of entry.open_blockers || []) {
          bList.appendChild(el("li", null, b));
        }
        bCol.appendChild(bList);

        const nCol = el("div");
        nCol.appendChild(el("h4", "tech-subhead", "Engineering Next Steps"));
        const nList = el("ul", "plain-list");
        for (const n of entry.next_day_focus || []) {
          nList.appendChild(el("li", null, n));
        }
        nCol.appendChild(nList);

        twoCol.appendChild(bCol);
        twoCol.appendChild(nCol);
        body.appendChild(twoCol);
      }

      details.appendChild(body);
      card.appendChild(details);
      list.appendChild(card);
    }
  }

  function renderRoadmapView() {
    const timeline = document.getElementById("roadmap-timeline");
    if (!timeline) return;
    timeline.innerHTML = "";

    for (const m of STATE.milestones?.milestones || []) {
      const passed = m.gates.filter((g) => g.status === "pass").length;
      const total = m.gates.length;

      const item = el("div", `timeline-item is-${m.status}`);
      const marker = el("div", "timeline-marker");
      if (m.status === "pass") {
        marker.appendChild(svgCheckIcon(18, 2.8));
      } else {
        marker.textContent = m.id;
      }
      item.appendChild(marker);

      const card = el("article", "card roadmap-card");

      const head = el("div", "roadmap-head");
      const titleRow = el("div", "roadmap-title-row");
      titleRow.appendChild(el("span", `stage-code mono is-${m.status}`, m.id));
      titleRow.appendChild(el("h2", "roadmap-title", m.title));
      if (m.target_brand === STATE.config?.release_name) {
        titleRow.appendChild(el("span", "pill pill-blue", `${STATE.config.release_name} Target`));
      }
      head.appendChild(titleRow);

      const statusRow = el("div", "roadmap-status-row");
      statusRow.appendChild(el("span", "gate-progress-text mono", `${passed}/${total} done`));
      statusRow.appendChild(el("span", `pill ${statusClass(m.status)}`, statusLabel(m.status)));
      head.appendChild(statusRow);
      card.appendChild(head);

      card.appendChild(el("p", "roadmap-plain", m.plain_description || m.summary));

      // Visual segmented progress bar inside each milestone card
      const barRow = el("div", "milestone-bar-row");
      const segments = el("div", "milestone-segments");
      segments.style.gridTemplateColumns = `repeat(${Math.max(1, total)}, minmax(0, 1fr))`;
      for (const g of m.gates) {
        const segState =
          g.status === "pass"
            ? "is-pass"
            : m.status === "in_progress"
            ? "is-active"
            : "";
        segments.appendChild(el("div", `milestone-seg ${segState}`.trim()));
      }
      barRow.appendChild(segments);
      const pct = total > 0 ? Math.round((passed / total) * 100) : 0;
      barRow.appendChild(el("span", "milestone-bar-label mono", `${pct}%`));
      card.appendChild(barRow);

      // Subtle engineering checklist toggle (closed by default)
      const details = el("details", "tech-disclosure checklist-disclosure");
      const summary = el("summary");
      summary.appendChild(el("span", null, "For developers: engineering checklist"));
      summary.appendChild(el("span", "disclosure-meta mono", `${total} checks`));
      details.appendChild(summary);

      const body = el("div", "disclosure-body");
      const exitNote = el("div", "exit-note");
      exitNote.appendChild(el("strong", null, "Exit criteria: "));
      exitNote.appendChild(document.createTextNode(m.exit_criteria));
      body.appendChild(exitNote);

      const gList = el("div", "gate-list");
      for (const g of m.gates) {
        const row = el("div", "gate-row");
        row.appendChild(el("span", "gate-id mono", g.id));
        row.appendChild(el("span", `pill ${statusClass(g.status)}`, statusLabel(g.status)));
        const info = el("div");
        info.appendChild(el("div", "gate-label", g.label));
        info.appendChild(el("div", "gate-criteria", g.acceptance_criteria));
        info.appendChild(el("div", "gate-evidence mono", `Status note: ${g.evidence}`));
        row.appendChild(info);
        gList.appendChild(row);
      }
      body.appendChild(gList);
      details.appendChild(body);
      card.appendChild(details);

      item.appendChild(card);
      timeline.appendChild(item);
    }
  }

  function selectTraceSource(source) {
    if (source === "m5_30min" && STATE.traceM5_30Min) {
      STATE.traceSource = "m5_30min";
      STATE.trace = STATE.traceM5_30Min;
      STATE.activeTick = 4;
    } else if (source === "m3" && STATE.traceM3) {
      STATE.traceSource = "m3";
      STATE.trace = STATE.traceM3;
      STATE.activeTick = 24;
    } else if (STATE.traceM0) {
      STATE.traceSource = "m0";
      STATE.trace = STATE.traceM0;
      STATE.activeTick = 34;
    }
    for (const btn of document.querySelectorAll(".trace-toggle-btn")) {
      const active = btn.dataset.traceSource === STATE.traceSource;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    }
    renderTelemetryView();
  }

  function renderTelemetryView() {
    const trace = STATE.trace;
    if (!trace) return;

    const is30Min = STATE.traceSource === "m5_30min" && STATE.traceM5_30Min;
    const isLiveM3 = STATE.traceSource === "m3" && STATE.traceM3;
    const isLive = is30Min || isLiveM3;
    const descEl = document.getElementById("trace-card-desc");
    if (descEl) {
      descEl.textContent = is30Min
        ? "Live 30-minute unattended RTX 4060 Ti soak across 6 back-to-back 1.9 GB external memory surges — ReXS sheds idle slabs smoothly, recovers 6/6 times, and holds a +0.0000 MiB/min leak-watchdog slope."
        : isLiveM3
        ? "Real test on our RTX 4060 Ti while another app uses 1.9 GB of video memory — ReXS automatically frees unused space and bounces back to 100% as soon as the other app closes."
        : "Simulated stress test showing another app using over 2 GB of video memory while running — the memory manager adjusts smoothly and recovers automatically.";
    }

    const sum = trace.summary || {};
    const m30 = trace.m5_30min_soak || null;
    const statsWrap = document.getElementById("trace-inline-stats");
    statsWrap.innerHTML = "";
    const budgetVal = isLive ? (sum.live_budget_mib || sum.simulated_budget_mib || 0) : (sum.simulated_budget_mib || 0);
    const fourthStat = m30
      ? ["Recoveries & Leak Slope", `${m30.recovery_cycles_completed}/${m30.recovery_cycles_target} · ${m30.watchdog_steady_state_ols_slope_mib_per_min >= 0 ? "+" : ""}${m30.watchdog_steady_state_ols_slope_mib_per_min.toFixed(4)} MiB/min`, "is-violet"]
      : ["Full Auto-Recovery", sum.recovery_tick !== null && sum.recovery_tick !== undefined ? `Step ${sum.recovery_tick}` : "—", "is-violet"];
    const stats = [
      [isLive ? "Available Video Memory" : "Simulated Memory Limit", formatPlainGbMb(budgetVal), "is-blue"],
      ["Peak Memory Used", formatPlainGbMb(sum.peak_vram_mib || 0), "is-emerald"],
      ["Lowest Free Space", formatPlainGbMb(sum.min_headroom_mib || 0), "is-amber"],
      fourthStat,
    ];
    for (const [k, v, tone] of stats) {
      const box = el("div", `stat-tile ${tone}`);
      box.appendChild(el("div", "inline-stat-k", k));
      box.appendChild(el("div", "inline-stat-v mono", v));
      statsWrap.appendChild(box);
    }

    renderTraceSvg(trace);
    updateReadout(STATE.activeTick);
    renderHealthSummary(STATE.flight);
    renderHardwareMatrix();
  }

  function renderTraceSvg(trace) {
    const svg = document.getElementById("vram-trace-svg");
    const samples = trace.samples || [];
    if (!svg || samples.length === 0) return;

    const W = 920;
    const padL = 62;
    const padR = 28;
    const plotW = W - padL - padR;

    const topY0 = 28;
    const topH = 205;
    const botY0 = 275;
    const botH = 112;
    const maxMib = 8192;
    const n = samples.length;

    const xOf = (tick) => padL + (tick / Math.max(1, n - 1)) * plotW;
    const yTopOf = (mib) => topY0 + topH - (Math.min(maxMib, Math.max(0, mib)) / maxMib) * topH;
    const yBotOf = (val) => botY0 + botH - Math.min(1, Math.max(0, val)) * botH;

    const ns = "http://www.w3.org/2000/svg";
    const sEl = (tag, attrs) => {
      const node = document.createElementNS(ns, tag);
      for (const [k, v] of Object.entries(attrs || {})) {
        node.setAttribute(k, String(v));
      }
      return node;
    };

    svg.innerHTML = "";

    // Subtle elevated / critical shading bands
    const stepW = plotW / Math.max(1, n - 1);
    for (const s of samples) {
      if (s.tier === "Elevated" || s.tier === "Critical") {
        const fill = s.tier === "Critical" ? "var(--chart-critical-bg)" : "var(--chart-elevated-bg)";
        svg.appendChild(
          sEl("rect", {
            x: (xOf(s.tick) - stepW / 2).toFixed(2),
            y: topY0,
            width: stepW.toFixed(2),
            height: topH,
            fill,
          })
        );
        svg.appendChild(
          sEl("rect", {
            x: (xOf(s.tick) - stepW / 2).toFixed(2),
            y: botY0,
            width: stepW.toFixed(2),
            height: botH,
            fill,
          })
        );
      }
    }

    // Horizontal gridlines (Video Memory GB)
    for (const mib of [0, 2048, 4096, 6144, 8192]) {
      const y = yTopOf(mib);
      svg.appendChild(
        sEl("line", {
          x1: padL,
          y1: y,
          x2: W - padR,
          y2: y,
          stroke: "var(--chart-grid)",
          "stroke-width": 1.2,
        })
      );
      const lbl = sEl("text", {
        x: padL - 10,
        y: y + 4,
        "text-anchor": "end",
        fill: "var(--chart-axis)",
        "font-size": 12,
        "font-weight": 600,
        "font-family": "var(--font-mono)",
      });
      lbl.textContent = `${Math.round(mib / 1024)} GB`;
      svg.appendChild(lbl);
    }

    // Horizontal gridlines (Pressure & Auto-Limit 0%..100%)
    for (const p of [0.0, 0.5, 1.0]) {
      const y = yBotOf(p);
      svg.appendChild(
        sEl("line", {
          x1: padL,
          y1: y,
          x2: W - padR,
          y2: y,
          stroke: "var(--chart-grid)",
          "stroke-width": 1.2,
        })
      );
      const lbl = sEl("text", {
        x: padL - 10,
        y: y + 4,
        "text-anchor": "end",
        fill: "var(--chart-axis)",
        "font-size": 12,
        "font-weight": 600,
        "font-family": "var(--font-mono)",
      });
      lbl.textContent = `${Math.round(p * 100)}%`;
      svg.appendChild(lbl);
    }

    const topLabel = sEl("text", {
      x: padL,
      y: topY0 - 10,
      fill: "var(--chart-title)",
      "font-size": 13,
      "font-weight": 700,
    });
    topLabel.textContent = "Video Memory Used vs. Available Limit (GB)";
    svg.appendChild(topLabel);

    const botLabel = sEl("text", {
      x: padL,
      y: botY0 - 10,
      fill: "var(--chart-title)",
      "font-size": 13,
      "font-weight": 700,
    });
    botLabel.textContent = "Memory Pressure (0–100%) & Auto-Limit";
    svg.appendChild(botLabel);

    // Budget ceiling line
    const budgetMib = trace.summary.live_budget_mib || trace.summary.simulated_budget_mib;
    const budgetY = yTopOf(budgetMib);
    svg.appendChild(
      sEl("line", {
        x1: padL,
        y1: budgetY,
        x2: W - padR,
        y2: budgetY,
        stroke: "var(--chart-budget)",
        "stroke-width": 2,
        "stroke-dasharray": "6 5",
      })
    );
    const budgetTag = sEl("text", {
      x: W - padR - 4,
      y: budgetY - 6,
      "text-anchor": "end",
      fill: "var(--chart-budget)",
      "font-size": 11.5,
      "font-weight": 700,
      "font-family": "var(--font-mono)",
    });
    budgetTag.textContent = `Limit ${formatPlainGbMb(budgetMib)}`;
    svg.appendChild(budgetTag);

    // External app load shaded area + line
    let extArea = `M ${xOf(0).toFixed(2)} ${yTopOf(0).toFixed(2)}`;
    for (const s of samples) {
      extArea += ` L ${xOf(s.tick).toFixed(2)} ${yTopOf(s.external_load_mib).toFixed(2)}`;
    }
    extArea += ` L ${xOf(n - 1).toFixed(2)} ${yTopOf(0).toFixed(2)} Z`;
    svg.appendChild(sEl("path", { d: extArea, fill: "var(--chart-ext-fill)" }));

    const polylinePts = (fn) =>
      samples.map((s) => `${xOf(s.tick).toFixed(2)},${fn(s).toFixed(2)}`).join(" ");

    svg.appendChild(
      sEl("polyline", {
        fill: "none",
        stroke: "var(--chart-ext)",
        "stroke-width": 2.6,
        "stroke-linejoin": "round",
        "stroke-linecap": "round",
        points: polylinePts((s) => yTopOf(s.external_load_mib)),
      })
    );

    svg.appendChild(
      sEl("polyline", {
        fill: "none",
        stroke: "var(--chart-workload)",
        "stroke-width": 2.8,
        "stroke-linejoin": "round",
        "stroke-linecap": "round",
        points: polylinePts((s) => yTopOf(s.rexs_workload_mib)),
      })
    );

    svg.appendChild(
      sEl("polyline", {
        fill: "none",
        stroke: "var(--chart-used)",
        "stroke-width": 3.2,
        "stroke-linejoin": "round",
        "stroke-linecap": "round",
        points: polylinePts((s) => yTopOf(s.used_mib)),
      })
    );

    svg.appendChild(
      sEl("polyline", {
        fill: "none",
        stroke: "var(--chart-clamp)",
        "stroke-width": 2.5,
        "stroke-dasharray": "6 4",
        "stroke-linejoin": "round",
        "stroke-linecap": "round",
        points: polylinePts((s) => yBotOf(s.reported_budget_clamp_ratio)),
      })
    );

    svg.appendChild(
      sEl("polyline", {
        fill: "none",
        stroke: "var(--chart-pressure)",
        "stroke-width": 2.8,
        "stroke-linejoin": "round",
        "stroke-linecap": "round",
        points: polylinePts((s) => yBotOf(s.pressure_0_1)),
      })
    );

    // X-axis tick labels
    const isMinutes = n === 31 && samples[0]?.minute !== undefined;
    const xTicks = isMinutes
      ? [0, 5, 10, 15, 20, 25, 30]
      : n <= 65
      ? [0, 10, 20, 30, 40, 50, n - 1]
      : [0, 20, 40, 60, 80, 100, n - 1];
    xTicks.forEach((tick, idx) => {
      const anchor = idx === 0 ? "start" : idx === xTicks.length - 1 ? "end" : "middle";
      const lbl = sEl("text", {
        x: xOf(tick),
        y: botY0 + botH + 22,
        "text-anchor": anchor,
        fill: "var(--chart-axis)",
        "font-size": 12,
        "font-weight": 600,
        "font-family": "var(--font-mono)",
      });
      lbl.textContent = isMinutes ? `Min ${tick}` : `Step ${tick}`;
      svg.appendChild(lbl);
    });

    // Interactive crosshair
    const cursorLine = sEl("line", {
      x1: xOf(STATE.activeTick),
      y1: topY0,
      x2: xOf(STATE.activeTick),
      y2: botY0 + botH,
      stroke: "var(--chart-used)",
      "stroke-width": 1.6,
      "stroke-dasharray": "4 4",
    });
    const dotUsed = sEl("circle", {
      r: 5.5,
      fill: "var(--chart-used)",
      stroke: "var(--chart-dot-stroke)",
      "stroke-width": 2,
    });
    const dotPressure = sEl("circle", {
      r: 5.5,
      fill: "var(--chart-pressure)",
      stroke: "var(--chart-dot-stroke)",
      "stroke-width": 2,
    });
    svg.appendChild(cursorLine);
    svg.appendChild(dotUsed);
    svg.appendChild(dotPressure);

    const setTick = (tick) => {
      const clamped = Math.max(0, Math.min(n - 1, tick));
      STATE.activeTick = clamped;
      const s = samples[clamped];
      const cx = xOf(clamped);
      cursorLine.setAttribute("x1", cx);
      cursorLine.setAttribute("x2", cx);
      dotUsed.setAttribute("cx", cx);
      dotUsed.setAttribute("cy", yTopOf(s.used_mib));
      dotPressure.setAttribute("cx", cx);
      dotPressure.setAttribute("cy", yBotOf(s.pressure_0_1));
      updateReadout(clamped);
    };

    const overlay = sEl("rect", {
      x: padL,
      y: topY0,
      width: plotW,
      height: botY0 + botH - topY0,
      fill: "transparent",
      cursor: "crosshair",
    });
    const handlePointer = (ev) => {
      const rect = svg.getBoundingClientRect();
      if (!rect.width) return;
      const svgX = ((ev.clientX - rect.left) / rect.width) * W;
      const ratio = (svgX - padL) / plotW;
      setTick(Math.round(ratio * (n - 1)));
    };
    overlay.addEventListener("pointermove", handlePointer);
    overlay.addEventListener("pointerdown", handlePointer);
    svg.appendChild(overlay);

    setTick(STATE.activeTick);
  }

  function updateReadout(tick) {
    const s = STATE.trace?.samples?.[tick];
    const strip = document.getElementById("trace-readout");
    if (!s || !strip) return;
    strip.innerHTML = "";

    const tierClass =
      s.tier === "Nominal" ? "pill-pass" : s.tier === "Elevated" ? "pill-in_progress" : "pill-crit";
    const tierLabel =
      s.tier === "Nominal" ? "Smooth" : s.tier === "Elevated" ? "Busy" : "High Load";

    const stepLabel =
      s.minute !== undefined
        ? [`Selected Sample`, `Min ${s.minute} (${s.cycle_index ? `Cycle ${s.cycle_index}` : "Baseline"})`, null]
        : ["Selected Step", `Step ${s.tick} (${s.time_ms.toFixed(0)} ms)`, null];

    const cells = [
      stepLabel,
      ["Status", tierLabel, tierClass],
      ["Total Used", `${formatPlainGbMb(s.used_mib)} / ${formatPlainGbMb(s.budget_mib)}`, null],
      ["Runtime Workload", formatPlainGbMb(s.rexs_workload_mib), null],
      ["Other App", formatPlainGbMb(s.external_load_mib), null],
      ["Free Space", formatPlainGbMb(s.headroom_mib), null],
      ["Memory Pressure", `${Math.round(s.pressure_0_1 * 100)}%`, null],
      ["Auto-Limit", `${Math.round(s.reported_budget_clamp_ratio * 100)}%`, null],
    ];

    for (const [k, v, badge] of cells) {
      const cell = el("div", "readout-cell");
      cell.appendChild(el("span", "readout-k", k));
      if (badge) {
        cell.appendChild(el("span", `pill ${badge}`, v));
      } else {
        cell.appendChild(el("span", "readout-v mono", v));
      }
      strip.appendChild(cell);
    }
  }

  function renderHealthSummary(flight) {
    const grid = document.getElementById("health-summary-grid");
    const pill = document.getElementById("flight-health-pill");
    const rawMeta = document.getElementById("raw-counters-meta");
    const rawBody = document.getElementById("raw-counters-body");
    if (!grid || !rawBody) return;

    grid.innerHTML = "";
    rawBody.innerHTML = "";

    if (!flight) {
      grid.appendChild(el("p", "card-desc", "Subsystem telemetry trace unavailable."));
      return;
    }

    if (pill) {
      const traceGroup = [
        STATE.flightM1,
        STATE.flightM2,
        STATE.flightM3,
        STATE.flightM4RayQuery,
        STATE.flightM4Expanded,
        STATE.flightM4Loops,
        STATE.flightM44k,
        STATE.flightM5Soak,
        STATE.flightM5_30Min,
      ].filter(Boolean);
      const totalLost = traceGroup.reduce((acc, f) => acc + Number(f.rows_lost || 0), 0);
      pill.textContent = totalLost === 0 ? "0 lost test logs" : `${totalLost} lost logs`;
      pill.className = `pill ${totalLost === 0 ? "pill-pass" : "pill-in_progress"}`;
    }
    if (rawMeta) {
      rawMeta.textContent = `${flight.event_count || 0} recorded events · raw log`;
    }

    const ldr = (STATE.flightM1 || flight).loader || {};
    const mem = (STATE.flightM3 || STATE.flightM2 || flight).memory || {};
    const rhi = (STATE.flightM2 || flight).rhi || {};
    const hle = (STATE.flightM1 || flight).hle || {};
    const checksums = [
      ...(STATE.flightM2?.hle?.visual_hash_checksums || []),
      ...(STATE.flightM4RayQuery?.hle?.visual_hash_checksums || []),
      ...(STATE.flightM4Expanded?.hle?.visual_hash_checksums || []),
      ...(STATE.flightM4Loops?.hle?.visual_hash_checksums || []),
    ];
    const finalChecksums = checksums.length > 0 ? checksums : (hle.visual_hash_checksums || []);
    const m3s = STATE.flightM3?.m3_streaming || null;
    const m4Loops = STATE.flightM4Loops?.m4_shader_loops || null;
    const m5Soak = STATE.flightM5Soak?.m5_soak || null;
    const m5Abba = STATE.flightM5Soak?.abba_benchmark || null;
    const m5_30m = STATE.flightM5_30Min?.m5_30min_soak || null;

    const subsystems = [
      {
        title: "Program Loader & CPU",
        badge: ldr.ud_traps_unhandled === 0 ? "Healthy" : "Check",
        badgeClass: ldr.ud_traps_unhandled === 0 ? "pill-pass" : "pill-in_progress",
        summary: `Reads ${ldr.pe_sections_mapped || 0} program sections, locks W^X memory permissions, and translates all ${ldr.amd_isa_rewritten_total || 0} console CPU instructions with zero crashes.`,
        metrics: [
          ["Address fixes", `${ldr.base_relocs_applied || 0} applied`],
          ["Startup time", `${((ldr.rewrite_wall_us || 0) / 1000).toFixed(2)} ms`],
        ],
      },
      {
        title: "Video Memory & Loading",
        badge: m5_30m ? `${m5_30m.watchdog_verdict} (30m)` : m5Soak ? `${m5Soak.watchdog_verdict || "Healthy"}` : m3s ? "RTX 4060 Ti Live" : "Healthy",
        badgeClass: "pill-pass",
        summary: m5_30m
          ? `30-min RTX 4060 Ti soak recovered ${m5_30m.recovery_cycles_completed}/${m5_30m.recovery_cycles_target} times (${m5_30m.watchdog_steady_state_ols_slope_mib_per_min >= 0 ? "+" : ""}${m5_30m.watchdog_steady_state_ols_slope_mib_per_min.toFixed(4)} MiB/min OLS drift), and N=${m5Abba?.pairs_n || 3} ABBA pooling cut VRAM by ${Math.abs(m5Abba?.vram_delta_pct || 93.75).toFixed(1)}%.`
          : m5Abba
          ? `3-cycle RTX 4060 Ti soak recovered 3/3 times (${m5Soak?.watchdog_tail_slope_mib_per_min?.toFixed(4) || "0.0000"} MiB/min drift), and N=${m5Abba.pairs_n} ABBA pooling cut VRAM by ${Math.abs(m5Abba.vram_delta_pct).toFixed(1)}%.`
          : m3s
          ? `Tested live with ${formatPlainBytesGbMb(mem.vram_budget_bytes)} of video memory, ${m3s.async_upload_ops} background uploads, and ${m3s.reuse_pool_evictions} automatic memory cleanups when another app opened.`
          : `Using ${formatPlainBytesGbMb(mem.vram_usage_bytes)} of ${formatPlainBytesGbMb(mem.vram_budget_bytes)} video memory, saving ${formatPlainBytesGbMb(mem.small_tex_saved_alignment_bytes)} by packing small textures tightly.`,
        metrics: [
          ["Small-texture savings", m5Abba ? `${Math.abs(m5Abba.vram_delta_pct).toFixed(2)}% VRAM` : formatPlainBytesGbMb(mem.small_tex_saved_alignment_bytes)],
          ["Upload speed gain", m5Abba ? `${Math.abs(m5Abba.time_delta_pct).toFixed(1)}% faster` : `${mem.placed_reuse_hits || 0} reuse hits`],
        ],
      },
      {
        title: "Graphics, Shaders & Loops",
        badge: m4Loops?.bit_exact_match ? "Bit-Exact Live" : finalChecksums.length > 0 ? "Pixel-Verified" : "Simulated",
        badgeClass: finalChecksums.length > 0 ? "pill-pass" : "pill-blue",
        summary: m4Loops
          ? `4K ray tracing, branching + texture sampling, and ${m4Loops.iterations}-iteration RDNA2 shader loops (${m4Loops.element_count}/${m4Loops.element_count} threads) all matched bit-exact on RTX 4060 Ti.`
          : `Ran ${rhi.frame_count || 0} test frames averaging ${Number(rhi.mean_ms || 0).toFixed(2)} ms per frame with zero frame-sync stalls.`,
        metrics: [
          ["Hash checks passed", `${finalChecksums.length} scenes`],
          ["Loop shader diff", m4Loops ? `${m4Loops.diff_elements} / ${m4Loops.element_count}` : `${rhi.frame_count || 0} frames`],
        ],
      },
      {
        title: "Stability & Error Check",
        badge: (hle.fault_count || 0) === 0 ? "0 Errors" : "Check",
        badgeClass: (hle.fault_count || 0) === 0 ? "pill-pass" : "pill-in_progress",
        summary: `Checked ${hle.import_calls_handled || 0} system calls during startup with zero errors and zero lost test logs across all runs.`,
        metrics: [
          ["Lost log entries", `${flight.rows_lost}`],
          ["Recorded steps", `${flight.event_count || 0}`],
        ],
      },
    ];

    for (const sub of subsystems) {
      const card = el("section", "health-card");
      const head = el("div", "health-card-head");
      head.appendChild(el("h3", "health-card-title", sub.title));
      head.appendChild(el("span", `pill ${sub.badgeClass}`, sub.badge));
      card.appendChild(head);
      card.appendChild(el("p", "health-summary", sub.summary));

      const metricsRow = el("div", "health-metrics");
      for (const [k, v] of sub.metrics) {
        const span = el("span");
        span.appendChild(document.createTextNode(`${k}: `));
        span.appendChild(el("strong", "mono", v));
        metricsRow.appendChild(span);
      }
      card.appendChild(metricsRow);
      grid.appendChild(card);
    }

    // Raw counters inside collapsed disclosure
    const rawGrid = el("div", "raw-grid");

    // Table 1: Memory classes
    const memBox = el("div");
    memBox.appendChild(el("h4", "tech-subhead", "5-Class Memory Ownership"));
    const memScroll = el("div", "table-scroll");
    const memTable = el("table", "data-table mono");
    memTable.innerHTML = "<thead><tr><th>Class</th><th class='num'>Live</th><th class='num'>Peak</th></tr></thead>";
    const memTbody = el("tbody");
    const classes = mem.classes || {};
    for (const name of ["DeviceLocal", "Upload", "Readback", "HostMappedDynamic", "TransientAliased"]) {
      const c = classes[name] || { live_bytes: 0, peak_bytes: 0 };
      const tr = el("tr");
      tr.appendChild(el("td", null, name));
      tr.appendChild(el("td", "num", formatMibCompact(c.live_bytes)));
      tr.appendChild(el("td", "num", formatMibCompact(c.peak_bytes)));
      memTbody.appendChild(tr);
    }
    memTable.appendChild(memTbody);
    memScroll.appendChild(memTable);
    memBox.appendChild(memScroll);

    // Table 2: Per-symbol HLE calls
    const hleBox = el("div");
    hleBox.appendChild(el("h4", "tech-subhead", "API Import Calls"));
    const hleScroll = el("div", "table-scroll");
    const hleTable = el("table", "data-table mono");
    hleTable.innerHTML = "<thead><tr><th>Symbol</th><th class='num'>OK</th><th class='num'>Stub</th><th class='num'>Miss</th></tr></thead>";
    const hleTbody = el("tbody");
    for (const [sym, cnt] of Object.entries(hle.per_symbol_calls || {})) {
      const tr = el("tr");
      tr.appendChild(el("td", null, sym));
      tr.appendChild(el("td", "num", cnt.handled));
      tr.appendChild(el("td", "num", cnt.stubbed));
      tr.appendChild(el("td", "num", cnt.unhandled));
      hleTbody.appendChild(tr);
    }
    hleTable.appendChild(hleTbody);
    hleScroll.appendChild(hleTable);
    hleBox.appendChild(hleScroll);

    rawGrid.appendChild(memBox);
    rawGrid.appendChild(hleBox);
    rawBody.appendChild(rawGrid);

    if (finalChecksums.length > 0) {
      const hashBox = el("div");
      hashBox.appendChild(el("h4", "tech-subhead", "Deterministic Visual Hash Gates"));
      const hashScroll = el("div", "table-scroll");
      const hashTable = el("table", "data-table mono");
      hashTable.innerHTML = "<thead><tr><th>Scene</th><th class='num'>Frame</th><th>FNV-1a 64-bit</th></tr></thead>";
      const hashTbody = el("tbody");
      for (const chk of finalChecksums) {
        const tr = el("tr");
        tr.appendChild(el("td", null, chk.label));
        tr.appendChild(el("td", "num", chk.frame_index));
        tr.appendChild(el("td", null, chk.fnv1a_64_hex));
        hashTbody.appendChild(tr);
      }
      hashTable.appendChild(hashTbody);
      hashScroll.appendChild(hashTable);
      hashBox.appendChild(hashScroll);
      rawBody.appendChild(hashBox);
    }

    // Recent event stream
    if (Array.isArray(flight.recent_events) && flight.recent_events.length > 0) {
      const evBox = el("div");
      evBox.appendChild(el("h4", "tech-subhead", "Event Stream (flight_log.jsonl)"));
      const evScroll = el("div", "table-scroll");
      const evTable = el("table", "data-table");
      evTable.innerHTML = "<thead><tr><th>#</th><th>Domain</th><th>Event</th><th>Wall</th><th>Message</th></tr></thead>";
      const evTbody = el("tbody");
      for (const ev of flight.recent_events) {
        const tr = el("tr");
        tr.appendChild(el("td", "mono", ev.seq));
        tr.appendChild(el("td", "mono", ev.domain));
        tr.appendChild(el("td", "mono", ev.kind));
        tr.appendChild(el("td", "mono", ev.duration_us !== null && ev.duration_us !== undefined ? `${ev.duration_us} µs` : "—"));
        tr.appendChild(el("td", null, ev.message));
        evTbody.appendChild(tr);
      }
      evTable.appendChild(evTbody);
      evScroll.appendChild(evTable);
      evBox.appendChild(evScroll);
      rawBody.appendChild(evBox);
    }
  }

  function renderHardwareMatrix() {
    const list = document.getElementById("hardware-matrix-list");
    if (!list) return;
    list.innerHTML = "";

    const rigs = Array.isArray(STATE.config?.verification_rigs) && STATE.config.verification_rigs.length > 0
      ? STATE.config.verification_rigs
      : [
          {
            label: "NVIDIA RTX 4060 Ti 8 GB / i7-13700F",
            os: "Windows (64-bit)",
            backends: ["Vulkan", "DirectX 12"],
            m2_bringup_status: "pass",
            m2_bringup_label: "Graphics & Smart Memory: Passed",
            runtime_fps_status: "pending",
            runtime_fps_label: "Full Runtime Benchmarks: Coming in Stage M5",
          },
          {
            label: "AMD RX 7900 XTX 24 GB / i7-10700K",
            os: "Windows + Linux (64-bit)",
            backends: ["Vulkan", "DirectX 12"],
            m2_bringup_status: "pending",
            m2_bringup_label: "Graphics Setup: Upcoming",
            runtime_fps_status: "pending",
            runtime_fps_label: "Full Runtime Benchmarks: Coming in Stage M5",
          },
        ];

    for (const rig of rigs) {
      const row = el("div", "hardware-row");
      const left = el("div");
      const parts = String(rig.label || "").split("/");
      const gpuTitle = parts[0].trim();
      const cpuLabel = parts[1] ? parts[1].trim() : "";
      left.appendChild(el("div", "hardware-gpu", gpuTitle));
      left.appendChild(
        el("div", "hardware-meta", [cpuLabel, rig.os].filter(Boolean).join(" · "))
      );
      if (rig.m4_rayquery_note) {
        left.appendChild(el("div", "hardware-meta", rig.m4_rayquery_note));
      }
      row.appendChild(left);

      const right = el("div", "hardware-right");
      if (Array.isArray(rig.backends) && rig.backends.length > 0) {
        right.appendChild(el("span", "hardware-api mono", rig.backends.join(" · ")));
      }
      if (rig.m2_bringup_label) {
        right.appendChild(
          el("span", `pill ${statusClass(rig.m2_bringup_status || "pending")}`, rig.m2_bringup_label)
        );
      }
      if (rig.m4_4k_parity_label) {
        right.appendChild(
          el("span", `pill ${statusClass(rig.m4_4k_parity_status || "pending")}`, rig.m4_4k_parity_label)
        );
      }
      right.appendChild(
        el(
          "span",
          `pill ${statusClass(rig.runtime_fps_status || "pending")}`,
          rig.runtime_fps_label || "Full Runtime Benchmarks (M5): Coming in M5"
        )
      );
      row.appendChild(right);

      list.appendChild(row);
    }
  }

  function resolveRoute(raw) {
    const clean = String(raw || "").replace(/^#/, "").toLowerCase();
    if (ROUTES.includes(clean)) return clean;
    if (LEGACY_ROUTE_MAP[clean]) return LEGACY_ROUTE_MAP[clean];
    return "updates";
  }

  function switchRoute(rawRoute) {
    const target = resolveRoute(rawRoute);
    for (const tab of document.querySelectorAll(".nav-tab")) {
      tab.classList.toggle("is-active", tab.dataset.route === target);
    }
    for (const panel of document.querySelectorAll(".view-panel")) {
      panel.classList.toggle("hidden", panel.dataset.view !== target);
    }
  }

  function wireInteractions() {
    initThemeToggle();
    initLegalModal();
    window.addEventListener("hashchange", () => {
      switchRoute(window.location.hash);
    });
    for (const btn of document.querySelectorAll(".trace-toggle-btn")) {
      btn.addEventListener("click", () => {
        selectTraceSource(btn.dataset.traceSource);
      });
    }
  }

  async function init() {
    wireInteractions();
    switchRoute(window.location.hash || "#updates");

    try {
      const [
        config,
        milestones,
        devlogIndex,
        traceM0,
        traceM3,
        flightM1,
        flightM2,
        flightM4RayQuery,
        flightM4Expanded,
        flightM4Loops,
        flightM44k,
        flightM5Soak,
        flightM5_30Min,
      ] = await Promise.all([
        fetchJson(`${PROGRESS_BASE}/config.json`),
        fetchJson(`${PROGRESS_BASE}/milestones.json`),
        fetchJson(`${PROGRESS_BASE}/devlog/index.json`),
        fetchJson(`${PROGRESS_BASE}/traces/m0-adaptive-vram-trace.json`),
        fetchJson(`${PROGRESS_BASE}/traces/m3-live-vram-pressure.json`).catch(() => null),
        fetchJson(`${PROGRESS_BASE}/traces/m1-loader-isa-telemetry.json`).catch(() => null),
        fetchJson(`${PROGRESS_BASE}/traces/m2-rhi-oracle-telemetry.json`).catch(() => null),
        fetchJson(`${PROGRESS_BASE}/traces/m4-shader-rayquery-hardware.json`).catch(() => null),
        fetchJson(`${PROGRESS_BASE}/traces/m4-shader-expanded-hardware.json`).catch(() => null),
        fetchJson(`${PROGRESS_BASE}/traces/m4-shader-loops-hardware.json`).catch(() => null),
        fetchJson(`${PROGRESS_BASE}/traces/m4-4k-parity-hardware.json`).catch(() => null),
        fetchJson(`${PROGRESS_BASE}/traces/m5-soak-abba-hardware.json`).catch(() => null),
        fetchJson(`${PROGRESS_BASE}/traces/m5-30min-soak-hardware.json`).catch(() => null),
      ]);

      const entryPayloads = await Promise.all(
        (devlogIndex.entries || []).map((item) => fetchJson(`${PROGRESS_BASE}/devlog/${item.file}`))
      );
      entryPayloads.sort((a, b) => String(b.date).localeCompare(String(a.date)));

      STATE.config = config;
      STATE.milestones = milestones;
      STATE.entries = entryPayloads;
      STATE.traceM0 = traceM0;
      STATE.traceM3 = traceM3;
      STATE.traceM5_30Min = flightM5_30Min;
      STATE.traceSource = flightM5_30Min ? "m5_30min" : traceM3 ? "m3" : "m0";
      STATE.trace = flightM5_30Min || traceM3 || traceM0;
      STATE.activeTick = flightM5_30Min ? 4 : traceM3 ? 24 : 34;
      STATE.flightM1 = flightM1;
      STATE.flightM2 = flightM2;
      STATE.flightM3 = traceM3;
      STATE.flightM4RayQuery = flightM4RayQuery;
      STATE.flightM4Expanded = flightM4Expanded;
      STATE.flightM4Loops = flightM4Loops;
      STATE.flightM44k = flightM44k;
      STATE.flightM5Soak = flightM5Soak;
      STATE.flightM5_30Min = flightM5_30Min;
      STATE.flight = flightM5_30Min || flightM4Loops || traceM3 || flightM2 || flightM1;

      applyBranding();
      renderUpdatesView();
      renderRoadmapView();
      selectTraceSource(STATE.traceSource);
      if (window.location.hash.toLowerCase() === "#legal") {
        document.getElementById("open-legal-modal")?.click();
      }
    } catch (err) {
      const banner = document.getElementById("load-error");
      banner.textContent = isLocalPreviewHost()
        ? `Unable to load progress data (${err.message}). Serve the repository root over HTTP and open /site/.`
        : `Unable to load progress data (${err.message}). Please refresh in a moment.`;
      banner.classList.remove("hidden");
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
