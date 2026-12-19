(function () {
  var root = document.documentElement;
  var themeToggle = document.getElementById('theme-toggle');
  var themeLabel = themeToggle ? themeToggle.querySelector('.theme-label') : null;

  function applyTheme(theme) {
    var normalized = theme === 'dark' ? 'dark' : 'light';
    root.setAttribute('data-theme', normalized);
    try {
      localStorage.setItem('al-theme', normalized);
    } catch (e) {
      // Ignore storage failures in restricted contexts.
    }
    if (themeToggle) {
      var isDark = normalized === 'dark';
      themeToggle.setAttribute('aria-pressed', String(isDark));
      if (themeLabel) {
        themeLabel.textContent = isDark ? 'Light' : 'Dark';
      }
    }
  }

  applyTheme(root.getAttribute('data-theme') || 'light');

  if (themeToggle) {
    themeToggle.addEventListener('click', function () {
      var next = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
      applyTheme(next);
    });
  }

  // Mobile Menu Drawer
  var mobileBtn = document.getElementById('mobile-menu-btn');
  var mobileDrawer = document.getElementById('mobile-drawer');
  if (mobileBtn && mobileDrawer) {
    mobileBtn.addEventListener('click', function () {
      var isOpen = !mobileDrawer.hasAttribute('hidden');
      if (isOpen) {
        mobileDrawer.setAttribute('hidden', '');
        mobileBtn.setAttribute('aria-expanded', 'false');
      } else {
        mobileDrawer.removeAttribute('hidden');
        mobileBtn.setAttribute('aria-expanded', 'true');
      }
    });

    mobileDrawer.querySelectorAll('a').forEach(function (link) {
      link.addEventListener('click', function () {
        mobileDrawer.setAttribute('hidden', '');
        mobileBtn.setAttribute('aria-expanded', 'false');
      });
    });
  }

  // Showcase View Switchers (Entry #242 Standard & Heavy, Entry #160 Heavy Median & 80% VRAM, v0.3.0 4K)
  var views = {
    'v04-std-242': {
      src: './assets/layerbench-4k.png',
      alt: 'LayerBench v0.4.1 Standard 4K scene rendered inside AnotherLayer on RTX 4060 Ti (SSIM 0.9996)',
      heroCaption: 'Standard 4K RT OFF scene inside AnotherLayer on RTX 4060 Ti (Entry #242, 682.1 vs 396.8 FPS native D3D12, +72%).',
      benchCaption: 'Pre-Build 4 RTX 4060 Ti Standard RT OFF run (Entry #242, 102/102 checks, SSIM 0.9996). 4K reaches 682.1 FPS vs 396.8 FPS native D3D12 (+72%).'
    },
    'v04-heavy-242': {
      src: './assets/layerbench-v04-heavy.jpg',
      alt: 'LayerBench v0.4.1 Heavy Citadel scene with 2.28M triangles, 32 point lights, ray-traced shadows and reflections, SSAO, SSR, volumetric fog, and TAA',
      heroCaption: 'Heavy Citadel 3D stress scene inside AnotherLayer (2.28M triangles, 32 point lights, ray-traced shadows, reflections, and fog).',
      benchCaption: 'Pre-Build 4 RTX 4060 Ti Heavy RT ON single-run capture (Entry #242, 102/102 checks, SSIM 0.9996). 1440p hits 98.3 vs 94.1 FPS; 4K sits at 56.4 vs 68.8 FPS (82% of native D3D12).'
    },
    'v04-heavy': {
      src: './assets/layerbench-v04-heavy.jpg',
      alt: 'LayerBench v0.4.1 Heavy Citadel scene with 2.28M triangles, 32 point lights, ray-traced shadows and reflections, SSAO, SSR, volumetric fog, and TAA',
      heroCaption: 'Heavy Citadel 3D stress scene inside AnotherLayer (2.28M triangles, 32 point lights, ray-traced shadows, reflections, and fog).',
      benchCaption: 'Historical Entry #160 3-run warm median on RTX 4060 Ti (VRAM target off). Kept alongside the newer single-run Entry #242 capture for transparency.'
    },
    'v04-vram80': {
      src: './assets/layerbench-v04-hud.jpg',
      alt: 'LayerBench v0.4.1 Adaptive Stress Lab HUD running inside AnotherLayer during an 80 percent VRAM streaming test',
      heroCaption: 'Adaptive Stress Lab inside AnotherLayer during an 80% VRAM memory-load test with live timing and headroom readouts.',
      benchCaption: 'Adaptive Stress Lab HUD inside AnotherLayer while streaming to 80% video memory (5,769.7 / 6,803.3 MiB). Still beats native DirectX 12 at 720p, 1080p, and 4K.'
    },
    'v04-hud': {
      src: './assets/layerbench-v04-hud.jpg',
      alt: 'LayerBench v0.4.1 Adaptive Stress Lab HUD running inside AnotherLayer with Heavy Citadel preset and telemetry',
      heroCaption: 'Adaptive Stress Lab inside AnotherLayer during a heavy memory-surge test. Live telemetry tracks frame timing and memory headroom.',
      benchCaption: 'Adaptive Stress Lab HUD inside AnotherLayer during a memory-surge test.'
    },
    hud: {
      src: './assets/layerbench-hud.png',
      alt: 'LayerBench v0.3.0 Stress Lab running at 1080p with ray-traced shadows and reflections',
      heroCaption: 'Earlier Stress Lab baseline at 1080p with ray tracing, memory surge testing, and live frame telemetry.',
      benchCaption: 'Earlier v0.3.0 Stress Lab baseline (Entry #41) showing how far performance has climbed since our first public alpha.'
    },
    '4k': {
      src: './assets/layerbench-4k.png',
      alt: 'LayerBench v0.3.0 4K 3840x2160 scene render with soft shadows and ray-traced lighting',
      heroCaption: 'Earlier 4K baseline scene running inside AnotherLayer with soft shadows and ray-traced lighting.',
      benchCaption: 'Earlier v0.3.0 4K baseline render (Entry #41). The 4K row on the right is highlighted for quick comparison.'
    }
  };

  var v03Rows = [
    {
      res: '720p',
      dims: '1280 x 720',
      highlight: false,
      tracks: [
        { tag: 'RT OFF', cls: 'bar-cobalt', pct: 77.7, val: '2,215.3 FPS' },
        { tag: 'RT ON', cls: 'bar-emerald', pct: 64.4, val: '1,835.5 FPS' }
      ],
      meta: 'Native DX12: 2,849.7 RT OFF (77.7%), 2,371.5 RT ON (77.4%)'
    },
    {
      res: '1080p',
      dims: '1920 x 1080',
      highlight: false,
      tracks: [
        { tag: 'RT OFF', cls: 'bar-cobalt', pct: 43.1, val: '1,228.9 FPS' },
        { tag: 'RT ON', cls: 'bar-emerald', pct: 35.5, val: '1,011.8 FPS' }
      ],
      meta: 'Native DX12: 1,449.1 RT OFF (84.8%), 1,170.4 RT ON (86.5%)'
    },
    {
      res: '1440p',
      dims: '2560 x 1440',
      highlight: false,
      tracks: [
        { tag: 'RT OFF', cls: 'bar-cobalt', pct: 25.9, val: '739.4 FPS' },
        { tag: 'RT ON', cls: 'bar-emerald', pct: 22.3, val: '634.2 FPS' }
      ],
      meta: 'Native DX12: 863.4 RT OFF (85.6%), 685.2 RT ON (92.6%)'
    },
    {
      res: '4K',
      dims: '3840 x 2160',
      highlight: false,
      tracks: [
        { tag: 'RT OFF', cls: 'bar-cobalt', pct: 12.3, val: '351.6 FPS' },
        { tag: 'RT ON', cls: 'bar-emerald', pct: 10.4, val: '297.0 FPS' }
      ],
      meta: 'Native DX12: 394.5 RT OFF (89.1%), 314.5 RT ON (94.4%)'
    }
  ];

  var v034kRows = v03Rows.map(function (row) {
    return {
      res: row.res,
      dims: row.dims,
      highlight: row.res === '4K',
      tracks: row.tracks,
      meta: row.meta
    };
  });

  var benchCharts = {
    'v04-std-242': {
      title: 'RTX 4060 Ti Standard RT OFF (Entry #242)',
      badge: '+72% at 4K \u00B7 102/102 PASS',
      badgeClass: 'bench-badge bench-badge-emerald',
      sub: 'Latest Pre-Build 4 hardware verification (Entry #242) with LayerBench v0.4.1 Standard preset (RT OFF). Switch to Heavy (#242) for honest ray-traced numbers.',
      legend: [
        { cls: 'swatch-cobalt', label: 'AnotherLayer (Vulkan 1.4)' },
        { cls: 'swatch-slate', label: 'Native Windows DX12' }
      ],
      note: '4K 1% low: 666.4 FPS (vs 390.7 native) | 4K GPU time: 1.12 ms (vs 2.33 ms native). Source: Entry #242 Pre-Build 4 trace (SSIM 0.9996).',
      rows: [
        {
          res: '720p',
          dims: '1280 x 720',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 100.0, val: '2,595.0 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 98.0, val: '2,543.6 FPS' }
          ],
          delta: '102%',
          deltaNeutral: false,
          meta: 'vs Native DX12'
        },
        {
          res: '1080p',
          dims: '1920 x 1080',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 71.4, val: '1,853.1 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 56.4, val: '1,464.0 FPS' }
          ],
          delta: '127%',
          deltaNeutral: false,
          meta: 'vs Native DX12'
        },
        {
          res: '1440p',
          dims: '2560 x 1440',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 48.0, val: '1,246.6 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 32.7, val: '849.5 FPS' }
          ],
          delta: '147%',
          deltaNeutral: false,
          meta: 'vs Native DX12'
        },
        {
          res: '4K',
          dims: '3840 x 2160',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 26.3, val: '682.1 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 15.3, val: '396.8 FPS' }
          ],
          delta: '172%',
          deltaNeutral: false,
          meta: '1% low 666.4 FPS \u00B7 1.12 ms GPU'
        }
      ]
    },
    'v04-heavy-242': {
      title: 'RTX 4060 Ti Heavy RT ON (Entry #242)',
      badge: 'Honest Single-Run \u00B7 82% at 4K',
      badgeClass: 'bench-badge bench-badge-neutral',
      sub: 'Latest Pre-Build 4 single-run capture (Entry #242) with full ray tracing ON. 1440p is ahead of native DX12; 720p, 1080p, and 4K trail native on this capture.',
      legend: [
        { cls: 'swatch-cobalt', label: 'AnotherLayer (Vulkan 1.4)' },
        { cls: 'swatch-slate', label: 'Native Windows DX12' }
      ],
      note: '4K 1% low: 49.6 FPS (vs 67.3 native) | 4K GPU time: 16.81 ms (vs 13.75 ms native). Source: Entry #242 Pre-Build 4 trace (102/102 PASS, SSIM 0.9996).',
      rows: [
        {
          res: '720p',
          dims: '1280 x 720',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 55.3, val: '143.5 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 100.0, val: '259.3 FPS' }
          ],
          delta: '55%',
          deltaNeutral: true,
          meta: 'vs Native DX12'
        },
        {
          res: '1080p',
          dims: '1920 x 1080',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 30.6, val: '79.3 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 55.5, val: '144.0 FPS' }
          ],
          delta: '55%',
          deltaNeutral: true,
          meta: 'vs Native DX12'
        },
        {
          res: '1440p',
          dims: '2560 x 1440',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 37.9, val: '98.3 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 36.3, val: '94.1 FPS' }
          ],
          delta: '104%',
          deltaNeutral: false,
          meta: 'vs Native DX12'
        },
        {
          res: '4K',
          dims: '3840 x 2160',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 21.8, val: '56.4 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 26.5, val: '68.8 FPS' }
          ],
          delta: '82%',
          deltaNeutral: true,
          meta: '1% low 49.6 FPS \u00B7 16.81 ms GPU'
        }
      ]
    },
    'v04-heavy': {
      title: 'RTX 4060 Ti Heavy Warm Median (Entry #160)',
      badge: 'Historical 3-Run Median \u00B7 #160/#169',
      badgeClass: 'bench-badge bench-badge-neutral',
      sub: 'Historical median of 3 warm runs with VRAM target off (Entry #160). See Heavy (#242) for the latest single-run capture where 4K is 56.4 vs 68.8 FPS.',
      legend: [
        { cls: 'swatch-cobalt', label: 'AnotherLayer (Vulkan 1.4)' },
        { cls: 'swatch-slate', label: 'Native Windows DX12' }
      ],
      note: '4K 1% low: 67.7 FPS (vs 64.7 native) | 4K GPU time: 12.38 ms (vs 13.91 ms native). Source: Historical Entry #160 trace (re-verified in Entry #169).',
      rows: [
        {
          res: '720p',
          dims: '1280 x 720',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 100.0, val: '363.0 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 89.3, val: '324.1 FPS' }
          ],
          delta: '112%',
          deltaNeutral: false,
          meta: 'vs Native DX12'
        },
        {
          res: '1080p',
          dims: '1920 x 1080',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 62.1, val: '225.4 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 55.1, val: '200.2 FPS' }
          ],
          delta: '113%',
          deltaNeutral: false,
          meta: 'vs Native DX12'
        },
        {
          res: '1440p',
          dims: '2560 x 1440',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 38.5, val: '139.8 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 35.0, val: '126.9 FPS' }
          ],
          delta: '110%',
          deltaNeutral: false,
          meta: 'vs Native DX12'
        },
        {
          res: '4K',
          dims: '3840 x 2160',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 20.6, val: '74.7 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 18.6, val: '67.5 FPS' }
          ],
          delta: '111%',
          deltaNeutral: false,
          meta: '1% low 67.7 FPS \u00B7 12.38 ms GPU'
        }
      ]
    },
    'v04-vram80': {
      title: 'RTX 4060 Ti at 80% VRAM Load (v0.4.1)',
      badge: 'Beats Native DX12 Under Load',
      badgeClass: 'bench-badge bench-badge-emerald',
      sub: 'Heavy Citadel streaming to 80% video memory (5,769.7 / 6,803.3 MiB). Median of 4 runs from Entry #160.',
      legend: [
        { cls: 'swatch-cobalt', label: 'AnotherLayer (Vulkan 1.4)' },
        { cls: 'swatch-slate', label: 'Native Windows DX12' }
      ],
      note: '4K 1% low: 48.1 FPS (vs 49.6 native) | 4K GPU time: 13.90 ms (vs 14.35 ms native). Note: 1 of 4 runs included a 4.7s screenshot capture; Entry #169 measured 68.1-68.4 FPS (64.4-65.1 FPS 1% low) at 4K.',
      rows: [
        {
          res: '720p',
          dims: '1280 x 720',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 100.0, val: '207.7 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 97.3, val: '202.0 FPS' }
          ],
          delta: '103%',
          deltaNeutral: false,
          meta: 'vs Native DX12'
        },
        {
          res: '1080p',
          dims: '1920 x 1080',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 60.4, val: '125.4 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 54.1, val: '112.4 FPS' }
          ],
          delta: '112%',
          deltaNeutral: false,
          meta: 'vs Native DX12'
        },
        {
          res: '1440p',
          dims: '2560 x 1440',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 46.1, val: '95.8 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 51.5, val: '107.0 FPS' }
          ],
          delta: '90%',
          deltaNeutral: true,
          meta: 'vs Native DX12'
        },
        {
          res: '4K',
          dims: '3840 x 2160',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 31.8, val: '66.1 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 31.6, val: '65.7 FPS' }
          ],
          delta: '101%',
          deltaNeutral: false,
          meta: '1% low 48.1 FPS \u00B7 13.90 ms GPU'
        }
      ]
    },
    hud: {
      title: 'RTX 4060 Ti Scaling (v0.3.0 Baseline)',
      badge: 'Earlier Baseline \u00B7 Entry #41',
      badgeClass: 'bench-badge bench-badge-neutral',
      sub: 'Lighter v0.3.0 multi-resolution baseline run comparing RT OFF and RT ON throughput (77%-94% of Native DX12).',
      legend: [
        { cls: 'swatch-cobalt', label: 'AnotherLayer RT OFF' },
        { cls: 'swatch-emerald', label: 'AnotherLayer RT ON' }
      ],
      note: 'Historical Build 1 / v0.3.0 comparison kept for transparency alongside the newer v0.4.1 Heavy Citadel runs.',
      rows: v03Rows
    },
    '4k': {
      title: 'RTX 4060 Ti 4K Scaling (v0.3.0 Baseline)',
      badge: 'Earlier Baseline \u00B7 Entry #41',
      badgeClass: 'bench-badge bench-badge-neutral',
      sub: 'Same v0.3.0 baseline run with the 4K (3840 x 2160) row highlighted (89.1% RT OFF / 94.4% RT ON of Native DX12).',
      legend: [
        { cls: 'swatch-cobalt', label: 'AnotherLayer RT OFF' },
        { cls: 'swatch-emerald', label: 'AnotherLayer RT ON' }
      ],
      note: 'Historical Build 1 / v0.3.0 4K comparison kept for transparency alongside the newer v0.4.1 Heavy Citadel runs.',
      rows: v034kRows
    }
  };

  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }

  function renderBenchChart(viewKey) {
    var chart = benchCharts[viewKey];
    if (!chart) return;

    var titleEl = document.getElementById('bench-chart-title');
    var badgeEl = document.getElementById('bench-chart-badge');
    var subEl = document.getElementById('bench-chart-sub');
    var legendEl = document.getElementById('bench-chart-legend');
    var barsEl = document.getElementById('bench-chart-bars');
    var noteEl = document.getElementById('bench-chart-note');

    if (titleEl) titleEl.textContent = chart.title;
    if (badgeEl) {
      badgeEl.className = chart.badgeClass;
      badgeEl.textContent = chart.badge;
    }
    if (subEl) subEl.textContent = chart.sub;
    if (noteEl) noteEl.textContent = chart.note;

    if (legendEl) {
      legendEl.textContent = '';
      chart.legend.forEach(function (item) {
        var wrap = el('span', 'bench-legend-item');
        wrap.appendChild(el('span', 'legend-swatch ' + item.cls));
        wrap.appendChild(document.createTextNode(item.label));
        legendEl.appendChild(wrap);
      });
    }

    if (barsEl) {
      barsEl.textContent = '';
      chart.rows.forEach(function (row) {
        var rowEl = el('div', 'fps-row' + (row.highlight ? ' is-highlighted' : ''));
        rowEl.setAttribute('role', 'row');

        var resEl = el('div', 'fps-res');
        resEl.setAttribute('role', 'rowheader');
        resEl.appendChild(el('strong', '', row.res));
        resEl.appendChild(el('span', '', row.dims));
        rowEl.appendChild(resEl);

        var tracksEl = el('div', 'fps-tracks');
        row.tracks.forEach(function (t) {
          var trackEl = el('div', 'fps-track');
          trackEl.appendChild(el('span', 'fps-tag', t.tag));
          var bgEl = el('div', 'bar-bg');
          var fillEl = el('div', 'bar-fill ' + t.cls);
          fillEl.style.setProperty('--w', t.pct + '%');
          bgEl.appendChild(fillEl);
          trackEl.appendChild(bgEl);
          trackEl.appendChild(el('strong', 'fps-val', t.val));
          tracksEl.appendChild(trackEl);
        });

        var metaEl = el('div', 'fps-meta', row.meta);
        if (row.delta) {
          metaEl.appendChild(el('span', 'fps-pct' + (row.deltaNeutral ? ' fps-pct-neutral' : ''), row.delta + ' of native'));
        }
        tracksEl.appendChild(metaEl);

        rowEl.appendChild(tracksEl);
        barsEl.appendChild(rowEl);
      });
    }
  }

  function setShowcaseView(target, viewKey) {
    var data = views[viewKey];
    if (!data) return;

    var img = document.getElementById(target + '-showcase-img');
    var caption = document.getElementById(target + '-showcase-caption');
    if (img) {
      img.src = data.src;
      img.alt = data.alt;
    }
    if (caption) {
      caption.textContent = target === 'hero' ? data.heroCaption : data.benchCaption;
    }

    document.querySelectorAll('[data-showcase-target="' + target + '"]').forEach(function (btn) {
      var active = btn.getAttribute('data-view') === viewKey;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-selected', String(active));
    });

    if (target === 'bench') {
      renderBenchChart(viewKey);
    }
  }

  document.querySelectorAll('[data-showcase-target]').forEach(function (btn) {
    btn.addEventListener('click', function () {
      var target = btn.getAttribute('data-showcase-target');
      var viewKey = btn.getAttribute('data-view');
      setShowcaseView(target, viewKey);
    });
  });

  // Honor optional ?bench=<view> query parameter for shareable tabs and previews.
  try {
    var params = new URLSearchParams(window.location.search);
    var requestedBench = params.get('bench');
    if (requestedBench && benchCharts[requestedBench]) {
      setShowcaseView('bench', requestedBench);
    } else {
      renderBenchChart('v04-std-242');
    }
  } catch (e) {
    renderBenchChart('v04-std-242');
  }

  // Copy CLI Commands
  document.querySelectorAll('.copy-btn').forEach(function (btn) {
    btn.addEventListener('click', function () {
      var text = btn.getAttribute('data-copy') || '';
      if (!text || !navigator.clipboard) return;
      navigator.clipboard.writeText(text).then(function () {
        var prev = btn.textContent;
        btn.textContent = 'Copied';
        setTimeout(function () {
          btn.textContent = prev;
        }, 1600);
      });
    });
  });
})();
