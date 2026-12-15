(() => {
  "use strict";

  const ROUTES = ["daily", "milestones", "tracing", "architecture"];
  const STATE = {
    config: null,
    milestones: null,
    entries: [],
    trace: null,
    flight: null,
    subsystemFilter: "All",
    activeTick: 34,
  };

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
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

  function applyBranding() {
    const cfg = STATE.config;
    const brand = getActiveBrand();
    document.title = `${brand} — Clean-Room Progress & Telemetry Tracker`;
    document.getElementById("brand-name").textContent = brand;
    document.getElementById("brand-bridge").textContent =
      brand === cfg.release_name
        ? `${cfg.release_name} (${cfg.beta_milestone} beta)`
        : `working name → ${cfg.release_name} @ ${cfg.beta_milestone}`;
    document.getElementById("stage-tag").textContent = cfg.current_stage;
    document.getElementById("visibility-tag").textContent = cfg.repo_visibility;
    document.getElementById("strip-stage").textContent = cfg.current_stage;
    document.getElementById("strip-note").textContent = cfg.status_note;
    document.getElementById("milestones-title").textContent = `Milestone Ledger (M0 → ${cfg.beta_milestone} / ${cfg.release_name})`;
    document.getElementById("footer-brand").textContent = `${brand} Local Preview`;

    const copy = document.getElementById("arch-brand-copy");
    copy.textContent = `Active display name is currently "${brand}". ${cfg.brand_transition_rule}`;
    const previewCfg = {
      display_name: cfg.display_name,
      working_name: cfg.working_name,
      release_name: cfg.release_name,
      beta_milestone: cfg.beta_milestone,
      current_stage: cfg.current_stage,
      repo_visibility: cfg.repo_visibility,
    };
    document.getElementById("arch-config-preview").textContent = JSON.stringify(previewCfg, null, 2);

    if (Array.isArray(cfg.verification_rigs) && cfg.verification_rigs.length >= 2) {
      document.getElementById("rig-col-1").textContent = cfg.verification_rigs[0].label;
      document.getElementById("rig-col-2").textContent = cfg.verification_rigs[1].label;
    }
  }

  function countMilestoneGates() {
    let pass = 0;
    let active = 0;
    let pending = 0;
    for (const m of STATE.milestones.milestones) {
      for (const g of m.gates) {
        if (g.status === "pass") pass += 1;
        else if (g.status === "in_progress") active += 1;
        else pending += 1;
      }
    }
    return { pass, active, pending };
  }

  function renderDailyView() {
    const counts = countMilestoneGates();
    document.getElementById("strip-gates").textContent =
      `${counts.pass} pass · ${counts.active} active · ${counts.pending} pending`;
    document.getElementById("strip-date").textContent =
      STATE.entries.length > 0 ? STATE.entries[0].date : "None";

    const list = document.getElementById("devlog-list");
    list.innerHTML = "";

    for (const entry of STATE.entries) {
      const card = el("article", "day-card");

      const header = el("div", "day-header");
      const metaRow = el("div", "day-meta-row");
      metaRow.appendChild(el("span", "day-date mono", entry.date));
      metaRow.appendChild(el("span", "meta-tag mono", entry.stage));
      metaRow.appendChild(el("span", "meta-tag mono", getActiveBrand()));
      header.appendChild(metaRow);
      header.appendChild(el("h2", "day-title", entry.title));
      header.appendChild(el("p", "day-summary", entry.summary));
      card.appendChild(header);

      const filteredShipped = (entry.shipped || []).filter(
        (item) => STATE.subsystemFilter === "All" || item.subsystem === STATE.subsystemFilter
      );

      const shippedSec = el("div", "day-section");
      shippedSec.appendChild(
        el(
          "h3",
          "subhead",
          STATE.subsystemFilter === "All"
            ? `Shipped (${filteredShipped.length})`
            : `Shipped — ${STATE.subsystemFilter} (${filteredShipped.length})`
        )
      );
      if (filteredShipped.length === 0) {
        shippedSec.appendChild(el("p", "panel-desc", "No shipped items match this subsystem filter for this date."));
      } else {
        const sList = el("div", "shipped-list");
        for (const item of filteredShipped) {
          const row = el("div", "shipped-item");
          row.appendChild(el("span", "sub-badge mono", item.subsystem));
          const body = el("div");
          body.appendChild(el("div", "shipped-title", item.title));
          body.appendChild(el("div", "shipped-detail", item.detail));
          row.appendChild(body);
          row.appendChild(el("span", "shipped-artifact mono", item.artifact || ""));
          sList.appendChild(row);
        }
        shippedSec.appendChild(sList);
      }
      card.appendChild(shippedSec);

      const verifiedSec = el("div", "day-section");
      verifiedSec.appendChild(el("h3", "subhead", "Verified Commands & Tests"));
      const vList = el("ul", "verify-list");
      for (const v of entry.verified || []) {
        const li = el("li");
        const cmd = el("code", null, v.command);
        li.appendChild(cmd);
        li.appendChild(document.createTextNode(` — ${v.result}`));
        vList.appendChild(li);
      }
      verifiedSec.appendChild(vList);

      if (Array.isArray(entry.commits) && entry.commits.length > 0) {
        const cRow = el("div", "commit-row");
        for (const c of entry.commits) {
          const chip = el("span", "commit-chip mono");
          chip.appendChild(el("span", "commit-sha", c.sha));
          chip.appendChild(document.createTextNode(c.message));
          cRow.appendChild(chip);
        }
        verifiedSec.appendChild(cRow);
      }
      card.appendChild(verifiedSec);

      const twoCol = el("div", "day-two-col");
      const blockersCol = el("div", "day-col");
      blockersCol.appendChild(el("h3", "subhead", "Open Blockers"));
      const bList = el("ul", "plain-list");
      for (const b of entry.open_blockers || []) {
        bList.appendChild(el("li", null, b));
      }
      blockersCol.appendChild(bList);

      const nextCol = el("div", "day-col");
      nextCol.appendChild(el("h3", "subhead", "Next-Day Focus"));
      const nList = el("ul", "plain-list");
      for (const n of entry.next_day_focus || []) {
        nList.appendChild(el("li", null, n));
      }
      nextCol.appendChild(nList);

      twoCol.appendChild(blockersCol);
      twoCol.appendChild(nextCol);
      card.appendChild(twoCol);

      list.appendChild(card);
    }
  }

  function statusText(status) {
    if (status === "pass") return "PASS";
    if (status === "in_progress") return "IN PROGRESS";
    return "PENDING";
  }

  function renderMilestonesView() {
    const rail = document.getElementById("milestone-rail");
    const cards = document.getElementById("milestone-cards");
    rail.innerHTML = "";
    cards.innerHTML = "";

    for (const m of STATE.milestones.milestones) {
      const passed = m.gates.filter((g) => g.status === "pass").length;
      const total = m.gates.length;

      const stepBtn = el("button", `rail-step is-${m.status}`);
      stepBtn.type = "button";
      const top = el("div", "rail-top");
      top.appendChild(el("span", "rail-id mono", m.id));
      top.appendChild(el("span", "rail-count mono", `${passed}/${total}`));
      stepBtn.appendChild(top);
      stepBtn.appendChild(
        el("div", "rail-title", m.id === STATE.config.beta_milestone ? `${m.title}` : m.title)
      );
      stepBtn.addEventListener("click", () => {
        const target = document.getElementById(`milestone-${m.id}`);
        if (target) {
          target.open = true;
          target.scrollIntoView({ behavior: "smooth", block: "nearest" });
        }
      });
      rail.appendChild(stepBtn);

      const details = el("details", "milestone-card");
      details.id = `milestone-${m.id}`;
      if (m.id === "M0" || m.id === "M1") {
        details.open = true;
      }

      const summary = el("summary", "milestone-summary");
      const titleWrap = el("div", "milestone-title-wrap");
      titleWrap.appendChild(el("span", "mono", m.id));
      titleWrap.appendChild(el("strong", null, m.title));
      if (m.target_brand === STATE.config.release_name) {
        titleWrap.appendChild(el("span", "meta-tag mono", `Target: ${STATE.config.release_name}`));
      }
      summary.appendChild(titleWrap);

      const rightWrap = el("div", "milestone-title-wrap");
      rightWrap.appendChild(el("span", "mono rail-count", `${passed}/${total} gates`));
      rightWrap.appendChild(el("span", `status-tag status-${m.status} mono`, statusText(m.status)));
      summary.appendChild(rightWrap);
      details.appendChild(summary);

      const body = el("div", "milestone-body");
      const exitBox = el("div", "milestone-exit");
      exitBox.appendChild(el("strong", null, "Exit Criteria: "));
      exitBox.appendChild(document.createTextNode(m.exit_criteria));
      body.appendChild(exitBox);

      const gList = el("div", "gate-list");
      for (const g of m.gates) {
        const row = el("div", "gate-row");
        row.appendChild(el("span", "gate-id mono", g.id));
        row.appendChild(el("span", `status-tag status-${g.status} mono`, statusText(g.status)));
        const info = el("div");
        info.appendChild(el("div", "gate-label", g.label));
        info.appendChild(el("div", "gate-criteria", g.acceptance_criteria));
        info.appendChild(el("div", "gate-evidence mono", `Evidence: ${g.evidence}`));
        row.appendChild(info);
        gList.appendChild(row);
      }
      body.appendChild(gList);
      details.appendChild(body);
      cards.appendChild(details);
    }
  }

  function renderTracingView() {
    const trace = STATE.trace;
    if (!trace) return;

    document.getElementById("trace-source-tag").textContent = trace.source_label;
    document.getElementById("trace-disclaimer-text").textContent = trace.disclaimer;

    const sum = trace.summary;
    const summaryGrid = document.getElementById("trace-summary-grid");
    summaryGrid.innerHTML = "";
    const cards = [
      ["Simulated Budget", `${sum.simulated_budget_mib.toFixed(0)} MiB`],
      ["Peak Used VRAM", `${sum.peak_vram_mib.toFixed(1)} MiB`],
      ["Peak External Load", `${sum.peak_external_load_mib.toFixed(1)} MiB`],
      ["Min Headroom", `${sum.min_headroom_mib.toFixed(1)} MiB`],
      ["Peak Pressure", `${sum.peak_pressure_0_1.toFixed(3)}`],
      ["Recovery Tick", sum.recovery_tick !== null ? `Tick ${sum.recovery_tick}` : "—"],
    ];
    for (const [k, v] of cards) {
      const box = el("div", "metric-box");
      box.appendChild(el("div", "metric-k", k));
      box.appendChild(el("div", "metric-v mono", v));
      summaryGrid.appendChild(box);
    }

    renderTraceSvg(trace);
    updateReadout(STATE.activeTick);
    renderFlightRecorderMonitor(STATE.flight);
    renderVerificationMatrix(trace);
  }

  function formatBytesMib(bytes) {
    const mib = Number(bytes || 0) / (1024 * 1024);
    if (mib >= 1024) {
      return `${mib.toFixed(0)} MiB`;
    }
    if (mib >= 1) {
      return `${mib.toFixed(1)} MiB`;
    }
    return `${bytes} B`;
  }

  function renderFlightKvCard(title, badgeText, badgeClass, rows, extraTableNode) {
    const card = el("section", "flight-card");
    const head = el("div", "flight-card-head");
    head.appendChild(el("h3", "flight-card-title", title));
    head.appendChild(el("span", `status-tag ${badgeClass} mono`, badgeText));
    card.appendChild(head);

    const list = el("div", "flight-kv-list");
    for (const [k, v] of rows) {
      const row = el("div", "flight-kv-row");
      row.appendChild(el("span", "flight-kv-k", k));
      row.appendChild(el("span", "flight-kv-v mono", v));
      list.appendChild(row);
    }
    card.appendChild(list);

    if (extraTableNode) {
      card.appendChild(extraTableNode);
    }
    return card;
  }

  function renderFlightRecorderMonitor(flight) {
    const provStrip = document.getElementById("flight-provenance-meta");
    const grid = document.getElementById("flight-domain-grid");
    const eventsBody = document.getElementById("flight-events-body");
    if (!provStrip || !grid || !eventsBody) return;

    grid.innerHTML = "";
    eventsBody.innerHTML = "";

    if (!flight) {
      provStrip.textContent = "M1 telemetry trace unavailable";
      return;
    }

    const prov = flight.provenance || {};
    const cpu = prov.cpu_features || {};
    provStrip.innerHTML = "";
    provStrip.appendChild(
      el(
        "span",
        `status-tag ${flight.rows_lost === 0 ? "status-pass" : "tier-Critical"} mono`,
        `rows_lost: ${flight.rows_lost}`
      )
    );
    provStrip.appendChild(el("span", "meta-tag mono", `${flight.source} · ${flight.event_count} events`));
    provStrip.appendChild(
      el("span", "meta-tag mono", `${prov.target_os || "?"}/${prov.target_arch || "?"}`)
    );
    provStrip.appendChild(
      el(
        "span",
        "meta-tag mono",
        `sse4a=${Boolean(cpu.sse4a)} clzero=${Boolean(cpu.clzero)} monitorx=${Boolean(cpu.monitorx)}`
      )
    );

    const ldr = flight.loader || {};
    const loaderRows = [
      ["PE32+ Sections Mapped", `${ldr.pe_sections_mapped || 0}`],
      [
        "Base Relocations (DIR64 / HIGHLOW / ABS)",
        `${ldr.base_relocs_applied || 0} (${ldr.base_relocs_dir64 || 0} / ${ldr.base_relocs_highlow || 0} / ${ldr.base_relocs_absolute || 0})`,
      ],
      [
        "Static TLS (Template + ZeroFill / CBs)",
        `${ldr.static_tls_template_bytes || 0} B + ${ldr.static_tls_zero_fill_bytes || 0} B (${ldr.static_tls_callbacks_count || 0} CBs)`,
      ],
      [".pdata Functions Scanned", `${ldr.pdata_runtime_functions_scanned || 0}`],
      [
        "AMD-ISA Rewritten (clzero / extrq / insertq / monx / mwx)",
        `${ldr.amd_isa_rewritten_total || 0}/${ldr.amd_isa_detected_total || 0} (${ldr.clzero_rewritten || 0}/${ldr.extrq_rewritten || 0}/${ldr.insertq_rewritten || 0}/${ldr.monitorx_rewritten || 0}/${ldr.mwaitx_rewritten || 0})`,
      ],
      ["Unhandled #UD Traps", `${ldr.ud_traps_unhandled || 0}`],
      ["Scan / Rewrite Wall Time", `${ldr.scan_wall_us || 0} us / ${ldr.rewrite_wall_us || 0} us`],
    ];
    grid.appendChild(
      renderFlightKvCard(
        "a. Loader & CPU (.reloc / TLS / .pdata ISA)",
        ldr.ud_traps_unhandled === 0 ? "0 #UD TRAPS" : "FAULT",
        ldr.ud_traps_unhandled === 0 ? "status-pass" : "tier-Critical",
        loaderRows
      )
    );

    const mem = flight.memory || {};
    const classes = mem.classes || {};
    const memRows = [
      [
        "Async DMA (Upload RAM->VRAM / Readback)",
        `${formatBytesMib(mem.dma_upload_bytes || 0)} / ${formatBytesMib(mem.dma_readback_bytes || 0)} (cap hits: ${mem.readback_cap_hits || 0})`,
      ],
      [
        "4 KiB Small-Tex Pool Hits / Saved",
        `${mem.small_tex_pool_hits || 0} hits (${formatBytesMib(mem.small_tex_saved_alignment_bytes || 0)} saved)`,
      ],
      [
        "Placed Resource Reuse (Hits / Misses)",
        `${mem.placed_reuse_hits || 0} / ${mem.placed_reuse_misses || 0}`,
      ],
      [
        "Live VRAM Used / Budget (Headroom)",
        `${formatBytesMib(mem.vram_usage_bytes || 0)} / ${formatBytesMib(mem.vram_budget_bytes || 0)} (${formatBytesMib(mem.vram_headroom_bytes || 0)})`,
      ],
    ];

    const classTable = el("table", "flight-subtable mono");
    const cHead = el("thead");
    const cTr = el("tr");
    for (const [label, cls] of [
      ["MemoryClass", null],
      ["Live", "num"],
      ["Peak", "num"],
    ]) {
      cTr.appendChild(el("th", cls, label));
    }
    cHead.appendChild(cTr);
    classTable.appendChild(cHead);
    const cBody = el("tbody");
    for (const name of ["DeviceLocal", "Upload", "Readback", "HostMappedDynamic", "TransientAliased"]) {
      const c = classes[name] || { live_bytes: 0, peak_bytes: 0 };
      const tr = el("tr");
      tr.appendChild(el("td", null, name));
      tr.appendChild(el("td", "num", formatBytesMib(c.live_bytes)));
      tr.appendChild(el("td", "num", formatBytesMib(c.peak_bytes)));
      cBody.appendChild(tr);
    }
    classTable.appendChild(cBody);

    grid.appendChild(
      renderFlightKvCard(
        "b. Memory & DMA (5-Class Ownership)",
        `Clamp ${Number(mem.reported_budget_clamp_ratio ?? 1).toFixed(2)}`,
        "status-pass",
        memRows,
        classTable
      )
    );

    const rhi = flight.rhi || {};
    const rhiRows = [
      ["Synthetic Steps Recorded", `${rhi.frame_count || 0}`],
      [
        "Step Latency (mean / p50 / p95 / p99)",
        `${Number(rhi.mean_ms || 0).toFixed(2)} / ${Number(rhi.p50_ms || 0).toFixed(2)} / ${Number(rhi.p95_ms || 0).toFixed(2)} / ${Number(rhi.p99_ms || 0).toFixed(2)} ms`,
      ],
      [
        "Synthetic Step Rate (mean / 1% / 0.1%)",
        `${Number(rhi.fps_mean || 0).toFixed(1)} / ${Number(rhi.fps_1pct_low || 0).toFixed(1)} / ${Number(rhi.fps_0_1pct_low || 0).toFixed(1)}`,
      ],
      [
        "CPU vs GPU Time",
        `${((rhi.cpu_time_us || 0) / 1000).toFixed(1)} ms / ${((rhi.gpu_time_us || 0) / 1000).toFixed(1)} ms`,
      ],
      [
        "Submissions / Fence Stalls",
        `${rhi.command_submissions || 0} / ${rhi.fence_wait_stalls || 0}`,
      ],
      [
        "PSO Compiles (Cache Hits / Misses)",
        `${rhi.pso_shader_compiles || 0} (${rhi.pso_cache_hits || 0} / ${rhi.pso_cache_misses || 0})`,
      ],
      ["Swapchain Resizes", `${rhi.swapchain_resizes || 0}`],
    ];
    grid.appendChild(
      renderFlightKvCard(
        "c. RHI & Frame Pacing (Synthetic Step)",
        "SYNTHETIC",
        "status-in_progress",
        rhiRows
      )
    );

    const hle = flight.hle || {};
    const checks = Array.isArray(hle.visual_hash_checksums) ? hle.visual_hash_checksums : [];
    const hashLabel =
      checks.length > 0 ? `${checks[0].label}: ${checks[0].fnv1a_64_hex}` : "None";
    const hleRows = [
      [
        "Import Calls (Handled / Stubbed / Unhandled)",
        `${hle.import_calls_handled || 0} / ${hle.import_calls_stubbed || 0} / ${hle.import_calls_unhandled || 0}`,
      ],
      ["Errors / Faults", `${hle.error_count || 0} / ${hle.fault_count || 0}`],
      ["Visual Hash Checkpoint", hashLabel],
    ];

    const symTable = el("table", "flight-subtable mono");
    const sHead = el("thead");
    const sTr = el("tr");
    for (const [label, cls] of [
      ["Import Symbol", null],
      ["OK", "num"],
      ["Stub", "num"],
      ["Miss", "num"],
    ]) {
      sTr.appendChild(el("th", cls, label));
    }
    sHead.appendChild(sTr);
    symTable.appendChild(sHead);
    const sBody = el("tbody");
    for (const [sym, cnt] of Object.entries(hle.per_symbol_calls || {})) {
      const tr = el("tr");
      tr.appendChild(el("td", null, sym));
      tr.appendChild(el("td", "num", cnt.handled));
      tr.appendChild(el("td", "num", cnt.stubbed));
      tr.appendChild(el("td", "num", cnt.unhandled));
      sBody.appendChild(tr);
    }
    symTable.appendChild(sBody);

    grid.appendChild(
      renderFlightKvCard(
        "d. HLE & Runtime Health",
        (hle.fault_count || 0) === 0 ? "HEALTHY" : "FAULT",
        (hle.fault_count || 0) === 0 ? "status-pass" : "tier-Critical",
        hleRows,
        symTable
      )
    );

    for (const ev of flight.recent_events || []) {
      const tr = el("tr");
      tr.appendChild(el("td", "mono", `#${ev.seq}`));
      tr.appendChild(el("td", "mono", ev.domain));
      tr.appendChild(el("td", "mono", ev.kind));
      tr.appendChild(
        el("td", "mono", ev.duration_us !== null && ev.duration_us !== undefined ? `${ev.duration_us} us` : "—")
      );
      tr.appendChild(el("td", null, ev.message));
      eventsBody.appendChild(tr);
    }
  }

  function renderTraceSvg(trace) {
    const svg = document.getElementById("vram-trace-svg");
    const samples = trace.samples;
    const W = 960;
    const padL = 62;
    const padR = 18;
    const plotW = W - padL - padR;

    const topY0 = 26;
    const topH = 200;
    const botY0 = 268;
    const botH = 102;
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

    // Band shading for Elevated / Critical ticks
    const stepW = plotW / Math.max(1, n - 1);
    for (const s of samples) {
      if (s.tier === "Elevated" || s.tier === "Critical") {
        const fill = s.tier === "Critical" ? "rgba(248,81,73,0.10)" : "rgba(210,153,34,0.08)";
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

    // Horizontal gridlines (Top MiB)
    for (const mib of [0, 2048, 4096, 6144, 8192]) {
      const y = yTopOf(mib);
      svg.appendChild(
        sEl("line", {
          x1: padL,
          y1: y,
          x2: W - padR,
          y2: y,
          stroke: "#1c2129",
          "stroke-width": 1,
        })
      );
      const lbl = sEl("text", {
        x: padL - 8,
        y: y + 4,
        "text-anchor": "end",
        fill: "#6e7681",
        "font-size": 10,
        "font-family": "var(--font-mono)",
      });
      lbl.textContent = `${mib}`;
      svg.appendChild(lbl);
    }

    // Horizontal gridlines (Bottom 0..1)
    for (const p of [0.0, 0.5, 1.0]) {
      const y = yBotOf(p);
      svg.appendChild(
        sEl("line", {
          x1: padL,
          y1: y,
          x2: W - padR,
          y2: y,
          stroke: "#1c2129",
          "stroke-width": 1,
        })
      );
      const lbl = sEl("text", {
        x: padL - 8,
        y: y + 4,
        "text-anchor": "end",
        fill: "#6e7681",
        "font-size": 10,
        "font-family": "var(--font-mono)",
      });
      lbl.textContent = p.toFixed(1);
      svg.appendChild(lbl);
    }

    // Axis titles (positioned cleanly above each plot area so curves never collide)
    const topLabel = sEl("text", {
      x: padL,
      y: topY0 - 10,
      fill: "#9ba3af",
      "font-size": 10.5,
      "font-family": "var(--font-mono)",
    });
    topLabel.textContent = "VRAM Usage & Budget (MiB)";
    svg.appendChild(topLabel);

    const botLabel = sEl("text", {
      x: padL,
      y: botY0 - 10,
      fill: "#9ba3af",
      "font-size": 10.5,
      "font-family": "var(--font-mono)",
    });
    botLabel.textContent = "Adaptive Pressure (0–1) & Budget Clamp Ratio";
    svg.appendChild(botLabel);

    // Budget line (7680 MiB)
    const budgetY = yTopOf(trace.summary.simulated_budget_mib);
    svg.appendChild(
      sEl("line", {
        x1: padL,
        y1: budgetY,
        x2: W - padR,
        y2: budgetY,
        stroke: "#6e7681",
        "stroke-width": 1.25,
        "stroke-dasharray": "5 4",
      })
    );

    // External Load Area + Line
    let extArea = `M ${xOf(0).toFixed(2)} ${yTopOf(0).toFixed(2)}`;
    for (const s of samples) {
      extArea += ` L ${xOf(s.tick).toFixed(2)} ${yTopOf(s.external_load_mib).toFixed(2)}`;
    }
    extArea += ` L ${xOf(n - 1).toFixed(2)} ${yTopOf(0).toFixed(2)} Z`;
    svg.appendChild(
      sEl("path", {
        d: extArea,
        fill: "rgba(210, 153, 34, 0.16)",
      })
    );

    const polylinePts = (fn) =>
      samples.map((s) => `${xOf(s.tick).toFixed(2)},${fn(s).toFixed(2)}`).join(" ");

    svg.appendChild(
      sEl("polyline", {
        fill: "none",
        stroke: "#d29922",
        "stroke-width": 1.5,
        points: polylinePts((s) => yTopOf(s.external_load_mib)),
      })
    );

    svg.appendChild(
      sEl("polyline", {
        fill: "none",
        stroke: "#3fb950",
        "stroke-width": 1.75,
        points: polylinePts((s) => yTopOf(s.rexs_workload_mib)),
      })
    );

    svg.appendChild(
      sEl("polyline", {
        fill: "none",
        stroke: "#58a6ff",
        "stroke-width": 2.1,
        points: polylinePts((s) => yTopOf(s.used_mib)),
      })
    );

    // Bottom curves
    svg.appendChild(
      sEl("polyline", {
        fill: "none",
        stroke: "#a371f7",
        "stroke-width": 1.6,
        "stroke-dasharray": "4 3",
        points: polylinePts((s) => yBotOf(s.reported_budget_clamp_ratio)),
      })
    );

    svg.appendChild(
      sEl("polyline", {
        fill: "none",
        stroke: "#f85149",
        "stroke-width": 2,
        points: polylinePts((s) => yBotOf(s.pressure_0_1)),
      })
    );

    // X-axis tick labels
    for (const tick of [0, 20, 40, 60, 80, 100, 119]) {
      const x = xOf(tick);
      const lbl = sEl("text", {
        x,
        y: botY0 + botH + 18,
        "text-anchor": "middle",
        fill: "#6e7681",
        "font-size": 10,
        "font-family": "var(--font-mono)",
      });
      lbl.textContent = `T${tick}`;
      svg.appendChild(lbl);
    }

    // Interactive crosshair + markers
    const cursorLine = sEl("line", {
      id: "svg-cursor-line",
      x1: xOf(STATE.activeTick),
      y1: topY0,
      x2: xOf(STATE.activeTick),
      y2: botY0 + botH,
      stroke: "#58a6ff",
      "stroke-width": 1,
      "stroke-dasharray": "2 2",
    });
    const dotUsed = sEl("circle", {
      id: "svg-dot-used",
      r: 3.5,
      fill: "#58a6ff",
      stroke: "#0b0d10",
      "stroke-width": 1.2,
    });
    const dotPressure = sEl("circle", {
      id: "svg-dot-pressure",
      r: 3.5,
      fill: "#f85149",
      stroke: "#0b0d10",
      "stroke-width": 1.2,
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
    const s = STATE.trace.samples[tick];
    if (!s) return;
    const strip = document.getElementById("trace-readout");
    strip.innerHTML = "";

    const items = [
      ["Tick", `#${s.tick} (${s.time_ms.toFixed(1)} ms)`, null],
      ["Band", s.tier, `tier-${s.tier}`],
      ["Used / Budget", `${s.used_mib.toFixed(1)} / ${s.budget_mib.toFixed(0)} MiB`, null],
      ["Workload", `${s.rexs_workload_mib.toFixed(1)} MiB`, null],
      ["External Load", `${s.external_load_mib.toFixed(1)} MiB`, null],
      ["Headroom", `${s.headroom_mib.toFixed(1)} MiB`, null],
      ["Pressure", s.pressure_0_1.toFixed(3), null],
      ["Clamp Ratio", s.reported_budget_clamp_ratio.toFixed(3), null],
    ];

    for (const [k, v, badgeClass] of items) {
      const cell = el("div", "readout-cell");
      cell.appendChild(el("span", "readout-k", k));
      if (badgeClass) {
        cell.appendChild(el("span", `status-tag ${badgeClass}`, v));
      } else {
        cell.appendChild(el("span", "readout-v", v));
      }
      strip.appendChild(cell);
    }
  }

  function renderVerificationMatrix(trace) {
    const sum = trace.summary;
    const tbody = document.getElementById("verification-matrix-body");
    tbody.innerHTML = "";

    const rows = [
      ["Mean FPS", "fps", "Not applicable (non-render)", "Not yet measured", "Not yet measured"],
      ["1% Low FPS", "fps", "Not applicable (non-render)", "Not yet measured", "Not yet measured"],
      ["0.1% Low FPS", "fps", "Not applicable (non-render)", "Not yet measured", "Not yet measured"],
      [
        "p95 Frametime",
        "ms",
        `${sum.synthetic_step_p95_ms.toFixed(3)} ms (synthetic step)`,
        "Not yet measured",
        "Not yet measured",
      ],
      [
        "p99 Frametime",
        "ms",
        `${sum.synthetic_step_p99_ms.toFixed(3)} ms (synthetic step)`,
        "Not yet measured",
        "Not yet measured",
      ],
      [
        "Peak VRAM",
        "MiB",
        `${sum.peak_vram_mib.toFixed(1)} MiB (7680 MiB sim)`,
        "Not yet measured",
        "Not yet measured",
      ],
      [
        "Adaptive Pressure Peak",
        "pressure_0_1",
        `${sum.peak_pressure_0_1.toFixed(3)} (recovered @ T${sum.recovery_tick})`,
        "Not yet measured",
        "Not yet measured",
      ],
      ["Clean-Room Hash Gate", "status", "PASS (xtask policy)", "Not yet measured", "Not yet measured"],
    ];

    for (const [metric, unit, synth, rig1, rig2] of rows) {
      const tr = el("tr");
      tr.appendChild(el("td", null, metric));
      tr.appendChild(el("td", "mono", unit));
      tr.appendChild(el("td", "mono", synth));
      tr.appendChild(
        el("td", rig1 === "Not yet measured" ? "val-unmeasured" : "mono", rig1)
      );
      tr.appendChild(
        el("td", rig2 === "Not yet measured" ? "val-unmeasured" : "mono", rig2)
      );
      tbody.appendChild(tr);
    }
  }

  function switchRoute(route) {
    const target = ROUTES.includes(route) ? route : "daily";
    for (const tab of document.querySelectorAll(".nav-tab")) {
      tab.classList.toggle("is-active", tab.dataset.route === target);
    }
    for (const panel of document.querySelectorAll(".view-panel")) {
      panel.classList.toggle("hidden", panel.dataset.view !== target);
    }
  }

  function wireInteractions() {
    window.addEventListener("hashchange", () => {
      switchRoute(window.location.hash.replace(/^#/, ""));
    });

    for (const btn of document.querySelectorAll("#subsystem-filters .filter-btn")) {
      btn.addEventListener("click", () => {
        STATE.subsystemFilter = btn.dataset.sub || "All";
        for (const b of document.querySelectorAll("#subsystem-filters .filter-btn")) {
          b.classList.toggle("is-active", b === btn);
        }
        renderDailyView();
      });
    }

    document.getElementById("btn-expand-all").addEventListener("click", () => {
      for (const d of document.querySelectorAll("#milestone-cards details")) {
        d.open = true;
      }
    });
    document.getElementById("btn-collapse-all").addEventListener("click", () => {
      for (const d of document.querySelectorAll("#milestone-cards details")) {
        d.open = false;
      }
    });
  }

  async function init() {
    wireInteractions();
    const initialRoute = window.location.hash.replace(/^#/, "") || "daily";
    switchRoute(initialRoute);

    try {
      const [config, milestones, devlogIndex, trace, flight] = await Promise.all([
        fetchJson("../progress/config.json"),
        fetchJson("../progress/milestones.json"),
        fetchJson("../progress/devlog/index.json"),
        fetchJson("../progress/traces/m0-adaptive-vram-trace.json"),
        fetchJson("../progress/traces/m1-loader-isa-telemetry.json").catch(() => null),
      ]);

      const entryPayloads = await Promise.all(
        (devlogIndex.entries || []).map((item) => fetchJson(`../progress/devlog/${item.file}`))
      );
      entryPayloads.sort((a, b) => String(b.date).localeCompare(String(a.date)));

      STATE.config = config;
      STATE.milestones = milestones;
      STATE.entries = entryPayloads;
      STATE.trace = trace;
      STATE.flight = flight;

      applyBranding();
      renderDailyView();
      renderMilestonesView();
      renderTracingView();
    } catch (err) {
      const banner = document.getElementById("load-error");
      banner.textContent = `Unable to load progress JSON (${err.message}). Serve D:\\ReXS via HTTP (e.g. python -m http.server) and open /site/.`;
      banner.classList.remove("hidden");
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
