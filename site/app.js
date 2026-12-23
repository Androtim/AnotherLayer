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

  // Showcase View Switchers (RTX 4060 Ti LayerBench v0.4.1 verified Entry #595 & #600 numbers)
  var views = {
    'all-4k-595': {
      src: './assets/layerbench-v04-heavy.jpg',
      alt: 'LayerBench Heavy Citadel 4K scene rendered inside AnotherLayer on RTX 4060 Ti',
      heroCaption: 'Heavy Citadel 4K render: 99.61% exact pixels and 69.21 dB PSNR vs native Windows DirectX 12.',
      benchCaption: 'Heavy Citadel 4K render: 99.61% exact pixels and 69.21 dB PSNR vs native Windows DirectX 12.'
    },
    'std-off-595': {
      src: './assets/layerbench-4k.png',
      alt: 'LayerBench Standard 4K scene rendered inside AnotherLayer on RTX 4060 Ti',
      heroCaption: 'Standard scene without ray tracing. Visual output matches native Windows DirectX 12.',
      benchCaption: 'Standard 4K RT Off (Entry #595): 706.82 FPS vs 392.69 FPS native DX12 (180.0%).'
    },
    'std-full-595': {
      src: './assets/lb041-4k-hud-spvopt.jpg',
      alt: 'LayerBench Standard 4K scene with full ray tracing rendered inside AnotherLayer',
      heroCaption: 'Standard scene with full ray tracing enabled.',
      benchCaption: 'Standard 4K RT Full (Entry #595): 427.50 FPS vs 335.51 FPS native DX12 (127.4%).'
    },
    'heavy-off-595': {
      src: './assets/lb041-heavy-4k-dcc.jpg',
      alt: 'LayerBench Heavy Citadel 4K scene without ray tracing',
      heroCaption: 'Heavy Citadel stress scene without ray tracing.',
      benchCaption: 'Heavy 4K RT Off (Entry #595): 107.88 FPS vs 78.20 FPS native DX12 (138.0%).'
    },
    'heavy-full-595': {
      src: './assets/layerbench-v04-heavy.jpg',
      alt: 'LayerBench Heavy Citadel 4K scene with full ray tracing',
      heroCaption: 'Heavy Citadel 3D stress scene running inside AnotherLayer with ray-traced shadows, reflections, and fog.',
      benchCaption: 'Heavy 4K RT Full (Entry #595): 76.67 FPS vs 72.29 FPS native DX12 (106.1%), 99.61% exact pixels.'
    },
    'extreme-full-595': {
      src: './assets/layerbench-v04-hud.jpg',
      alt: 'LayerBench Extreme 4K stress scene with full ray tracing',
      heroCaption: 'Extreme 4K stress scene with full ray tracing and heavy GPU memory load.',
      benchCaption: 'Extreme 4K RT Full (Entry #595): 19.84 FPS vs 17.74 FPS native DX12 (111.8%).'
    },
    'cpu-1440-600': {
      src: './assets/layerbench-v04-hud.jpg',
      alt: 'LayerBench 1440p traversal streaming CPU optimization showcase',
      heroCaption: '1440p traversal streaming CPU pass improved +17.4% warm avg FPS in Entry #600.',
      benchCaption: 'Entry #600 cut CPU command-recording overhead on 1440p traversal streaming. Further low-res tuning is ongoing.'
    },
    'v04-heavy': {
      src: './assets/layerbench-v04-heavy.jpg',
      alt: 'LayerBench Heavy Citadel scene running inside AnotherLayer with ray-traced shadows and reflections',
      heroCaption: 'Heavy Citadel 3D stress scene running inside AnotherLayer with ray-traced shadows, reflections, and fog.',
      benchCaption: 'Heavy Citadel 3D stress scene.'
    },
    'v04-vram80': {
      src: './assets/layerbench-v04-hud.jpg',
      alt: 'LayerBench Adaptive Stress Lab HUD running inside AnotherLayer',
      heroCaption: 'Stress Lab HUD showing live frame timing and GPU memory headroom.',
      benchCaption: 'Stress Lab HUD running under heavy video memory load.'
    },
    'v04-hud': {
      src: './assets/layerbench-v04-hud.jpg',
      alt: 'LayerBench Adaptive Stress Lab HUD running inside AnotherLayer',
      heroCaption: 'Stress Lab HUD showing live frame timing and GPU memory headroom.',
      benchCaption: 'Stress Lab HUD showing live frame timing and GPU memory headroom.'
    },
    hud: {
      src: './assets/layerbench-hud.png',
      alt: 'LayerBench v0.3.0 Stress Lab running at 1080p',
      heroCaption: 'Earlier Stress Lab baseline at 1080p.',
      benchCaption: 'Earlier v0.3.0 baseline run kept for historical reference.'
    },
    '4k': {
      src: './assets/layerbench-4k.png',
      alt: 'LayerBench v0.3.0 4K baseline render',
      heroCaption: 'Earlier 4K baseline scene running inside AnotherLayer.',
      benchCaption: 'Earlier v0.3.0 4K baseline run kept for historical reference.'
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

  var entry595FullTable = [
    { res: 'Std RT Off (4K)', al: '706.82 FPS', dx12: '392.69 FPS', pct: '180.0%' },
    { res: 'Std RT Full (4K)', al: '427.50 FPS', dx12: '335.51 FPS', pct: '127.4%' },
    { res: 'Heavy RT Off (4K)', al: '107.88 FPS', dx12: '78.20 FPS', pct: '138.0%' },
    { res: 'Heavy RT Full (4K)', al: '76.67 FPS', dx12: '72.29 FPS', pct: '106.1%' },
    { res: 'Extreme RT Full (4K)', al: '19.84 FPS', dx12: '17.74 FPS', pct: '111.8%' }
  ];

  var entry600CpuTable = [
    { res: 'Cold Avg', al: '5,878.4 FPS', dx12: '4,774.9 FPS', pct: '+23.1%' },
    { res: 'Warm Avg', al: '6,782.6 FPS', dx12: '5,775.6 FPS', pct: '+17.4%' },
    { res: 'Warm 1% Low', al: '1,553.3 FPS', dx12: '1,277.4 FPS', pct: '+21.6%' },
    { res: 'Warm 0.1% Low', al: '697.5 FPS', dx12: '587.7 FPS', pct: '+18.7%' },
    { res: 'Total Wall Time', al: '611.91 ms', dx12: '721.85 ms', pct: '-15.2%' }
  ];

  var benchCharts = {
    'all-4k-595': {
      title: 'All 5 Presets at 4K (Entry #595)',
      badge: '106% to 180% vs DX12',
      badgeClass: 'bench-badge bench-badge-emerald',
      sub: 'Higher FPS is faster. All 5 presets passed 102/102 checks on RTX 4060 Ti.',
      legend: [
        { cls: 'swatch-cobalt', label: 'AnotherLayer (Vulkan 1.4)' },
        { cls: 'swatch-slate', label: 'Native Windows DX12' }
      ],
      note: 'Std and Heavy/Extreme bars use separate scales. Heavy RT Full matches native DX12 at 99.61% exact pixels (69.21 dB PSNR). CPU-bound 1440p traversal improved +17.4% in Entry #600; tuning is ongoing.',
      tableHeaders: ['Preset (4K)', 'AnotherLayer', 'Native DX12', 'Share'],
      fullTable: entry595FullTable,
      methodNote: 'Measured on Windows 11 with an NVIDIA RTX 4060 Ti (8 GB) and LayerBench v0.4.1 (Entry #595, 102/102 checks, 0 errors, 0 leaks). Native DX12 baselines are carried from Entry #519/#568. Heavy RT Full 4K PNG matches Entries #391/#465/#519/#568 byte-for-byte (SHA-256 c158f2b9..., 99.61% exact pixels, 69.21 dB PSNR).',
      rows: [
        {
          res: 'Std Off',
          dims: '4K \u00B7 1.12 ms',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 100.0, val: '706.82 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 55.6, val: '392.69 FPS' }
          ],
          delta: '180.0%',
          deltaNeutral: false,
          meta: '1% low 676.68 FPS'
        },
        {
          res: 'Std Full',
          dims: '4K \u00B7 2.00 ms',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 60.5, val: '427.50 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 47.5, val: '335.51 FPS' }
          ],
          delta: '127.4%',
          deltaNeutral: false,
          meta: '1% low 393.25 FPS'
        },
        {
          res: 'Heavy Off',
          dims: '4K \u00B7 8.41 ms',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 100.0, val: '107.88 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 72.5, val: '78.20 FPS' }
          ],
          delta: '138.0%',
          deltaNeutral: false,
          meta: '1% low 104.78 FPS'
        },
        {
          res: 'Heavy Full',
          dims: '4K \u00B7 12.19 ms',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 71.1, val: '76.67 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 67.0, val: '72.29 FPS' }
          ],
          delta: '106.1%',
          deltaNeutral: false,
          meta: '1% low 74.90 FPS'
        },
        {
          res: 'Extreme Full',
          dims: '4K \u00B7 47.75 ms',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 18.4, val: '19.84 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 16.4, val: '17.74 FPS' }
          ],
          delta: '111.8%',
          deltaNeutral: false,
          meta: '1% low 19.57 FPS'
        }
      ]
    },
    'std-off-595': {
      title: 'Standard 4K (RT Off)',
      badge: '180.0% at 4K',
      badgeClass: 'bench-badge bench-badge-emerald',
      sub: 'Entry #595 on RTX 4060 Ti. 102/102 checks passed with 0 errors and 0 leaks.',
      legend: [
        { cls: 'swatch-cobalt', label: 'AnotherLayer (Vulkan 1.4)' },
        { cls: 'swatch-slate', label: 'Native Windows DX12' }
      ],
      note: '4K GPU time: 1.12 ms vs 2.33 ms native DirectX 12. VRAM: 461.3 MiB. SSIM: 0.9819.',
      tableHeaders: ['Preset (4K)', 'AnotherLayer', 'Native DX12', 'Share'],
      fullTable: entry595FullTable,
      methodNote: 'Standard RT Off cold-cache first pass ran at 713.70 FPS (1% low 690.04); warm pass ran at 706.82 FPS (1% low 676.68, max 1.48 ms). CPU-bound low-res scenes are still being optimized.',
      rows: [
        {
          res: '4K Avg',
          dims: '3840 x 2160',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 100.0, val: '706.82 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 55.6, val: '392.69 FPS' }
          ],
          delta: '180.0%',
          deltaNeutral: false,
          meta: '1% low 676.68 FPS \u00B7 max 1.48 ms'
        }
      ]
    },
    'std-full-595': {
      title: 'Standard 4K (RT Full)',
      badge: '127.4% at 4K',
      badgeClass: 'bench-badge bench-badge-emerald',
      sub: 'Full ray tracing enabled. Entry #595 on RTX 4060 Ti (102/102 checks).',
      legend: [
        { cls: 'swatch-cobalt', label: 'AnotherLayer (Vulkan 1.4)' },
        { cls: 'swatch-slate', label: 'Native Windows DX12' }
      ],
      note: '4K GPU time: 2.00 ms vs 2.82 ms native DirectX 12. VRAM: 461.3 MiB. SSIM: 0.9415.',
      tableHeaders: ['Preset (4K)', 'AnotherLayer', 'Native DX12', 'Share'],
      fullTable: entry595FullTable,
      methodNote: 'Warm shader and pipeline caches hit 156/156 shaders (0 misses, 0 errors).',
      rows: [
        {
          res: '4K Avg',
          dims: '3840 x 2160',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 100.0, val: '427.50 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 78.5, val: '335.51 FPS' }
          ],
          delta: '127.4%',
          deltaNeutral: false,
          meta: '1% low 393.25 FPS \u00B7 max 2.54 ms'
        }
      ]
    },
    'heavy-off-595': {
      title: 'Heavy Citadel 4K (RT Off)',
      badge: '138.0% at 4K',
      badgeClass: 'bench-badge bench-badge-emerald',
      sub: 'Heavy geometry stress scene without ray tracing (Entry #595, 102/102 checks).',
      legend: [
        { cls: 'swatch-cobalt', label: 'AnotherLayer (Vulkan 1.4)' },
        { cls: 'swatch-slate', label: 'Native Windows DX12' }
      ],
      note: '4K GPU time: 8.41 ms vs 11.88 ms native DirectX 12. VRAM: 5,906.6 MiB. SSIM: 0.2096.',
      tableHeaders: ['Preset (4K)', 'AnotherLayer', 'Native DX12', 'Share'],
      fullTable: entry595FullTable,
      methodNote: 'First-pass Heavy RT Off finished cleanly at 107.88 FPS (1% low 104.78, max 9.54 ms) with zero frame hitches.',
      rows: [
        {
          res: '4K Avg',
          dims: '3840 x 2160',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 100.0, val: '107.88 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 72.5, val: '78.20 FPS' }
          ],
          delta: '138.0%',
          deltaNeutral: false,
          meta: '1% low 104.78 FPS \u00B7 max 9.54 ms'
        }
      ]
    },
    'heavy-full-595': {
      title: 'Heavy Citadel 4K (RT Full)',
      badge: '106.1% at 4K',
      badgeClass: 'bench-badge bench-badge-emerald',
      sub: 'Heavy geometry with full ray tracing. Byte-exact pixel match with Entries #391/#465/#519/#568.',
      legend: [
        { cls: 'swatch-cobalt', label: 'AnotherLayer (Vulkan 1.4)' },
        { cls: 'swatch-slate', label: 'Native Windows DX12' }
      ],
      note: '4K GPU time: 12.19 ms vs 13.16 ms native DX12. 99.61% exact pixels, 69.21 dB PSNR vs native DX12.',
      tableHeaders: ['Preset (4K)', 'AnotherLayer', 'Native DX12', 'Share'],
      fullTable: entry595FullTable,
      methodNote: '4K Heavy RT Full PNG (18,281,720 B, SHA-256 c158f2b9...) matches Native DX12 with MAE 0.0024/255, 99.61% exact pixels, 99.96% within +/-1, and 69.21 dB PSNR (SSIM 0.2051 vs 0.2051).',
      rows: [
        {
          res: '4K Avg',
          dims: '3840 x 2160',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 100.0, val: '76.67 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 94.3, val: '72.29 FPS' }
          ],
          delta: '106.1%',
          deltaNeutral: false,
          meta: '1% low 74.90 FPS \u00B7 5,906.6 MiB VRAM'
        }
      ]
    },
    'extreme-full-595': {
      title: 'Extreme 4K (RT Full)',
      badge: '111.8% at 4K',
      badgeClass: 'bench-badge bench-badge-emerald',
      sub: 'Maximum stress scene with full ray tracing and 6.2 GB VRAM load (Entry #595, 102/102 checks).',
      legend: [
        { cls: 'swatch-cobalt', label: 'AnotherLayer (Vulkan 1.4)' },
        { cls: 'swatch-slate', label: 'Native Windows DX12' }
      ],
      note: '4K GPU time: 47.75 ms vs 54.26 ms native DirectX 12. VRAM: 6,226.9 MiB. SSIM: 0.2097.',
      tableHeaders: ['Preset (4K)', 'AnotherLayer', 'Native DX12', 'Share'],
      fullTable: entry595FullTable,
      methodNote: 'Native 4K render time exceeds 33.3 ms on both Vulkan (47.75 ms) and DX12 (54.26 ms). Zero leaks, zero corrupt evictions, 102/102 checks passed.',
      rows: [
        {
          res: '4K Avg',
          dims: '3840 x 2160',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 100.0, val: '19.84 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 89.4, val: '17.74 FPS' }
          ],
          delta: '111.8%',
          deltaNeutral: false,
          meta: '1% low 19.57 FPS \u00B7 max 51.10 ms'
        }
      ]
    },
    'cpu-1440-600': {
      title: '1440p Traversal CPU Pass (Entry #600)',
      badge: '+17.4% Warm Avg',
      badgeClass: 'bench-badge bench-badge-emerald',
      sub: 'Low-resolution CPU-bound streaming optimization (3-run means, RTX 4060 Ti). Work is ongoing.',
      legend: [
        { cls: 'swatch-cobalt', label: 'After Entry #600' },
        { cls: 'swatch-slate', label: 'Before Entry #600' }
      ],
      note: 'Cut total wall time from 721.85 ms to 611.91 ms (-15.2%) with identical GPU work and exact 4K Heavy RT Full hash parity.',
      tableHeaders: ['1440p Metric', 'After #600', 'Before #600', 'Change'],
      fullTable: entry600CpuTable,
      methodNote: 'Same-session 3-run means on LayerBench v0.4.1 (--traversal --headless --width 2560 --height 1440 --frames 300). CPU-bound workloads can still trail native DX12 in short bursts while further recording and submission tuning continues.',
      rows: [
        {
          res: 'Cold Avg',
          dims: '2560 x 1440',
          tracks: [
            { tag: 'After', cls: 'bar-cobalt', pct: 86.7, val: '5,878.4 FPS' },
            { tag: 'Before', cls: 'bar-slate', pct: 70.4, val: '4,774.9 FPS' }
          ],
          delta: '123.1%',
          deltaNeutral: false,
          meta: '+23.1% vs before #600'
        },
        {
          res: 'Warm Avg',
          dims: '2560 x 1440',
          tracks: [
            { tag: 'After', cls: 'bar-cobalt', pct: 100.0, val: '6,782.6 FPS' },
            { tag: 'Before', cls: 'bar-slate', pct: 85.2, val: '5,775.6 FPS' }
          ],
          delta: '117.4%',
          deltaNeutral: false,
          meta: 'Peak 6,986.4 FPS (+17.4%)'
        },
        {
          res: 'Warm 1% Low',
          dims: '2560 x 1440',
          tracks: [
            { tag: 'After', cls: 'bar-cobalt', pct: 22.9, val: '1,553.3 FPS' },
            { tag: 'Before', cls: 'bar-slate', pct: 18.8, val: '1,277.4 FPS' }
          ],
          delta: '121.6%',
          deltaNeutral: false,
          meta: 'Peak 1,697.2 FPS (+21.6%)'
        }
      ]
    },
    'std-off-331': {
      title: 'Standard (RT Off)',
      badge: '175.1% at 4K',
      badgeClass: 'bench-badge bench-badge-emerald',
      sub: 'Higher FPS is faster. Measured on RTX 4060 Ti at 1080p, 1440p, and 4K.',
      legend: [
        { cls: 'swatch-cobalt', label: 'AnotherLayer (Vulkan 1.4)' },
        { cls: 'swatch-slate', label: 'Native Windows DX12' }
      ],
      note: '4K GPU time: 1.12 ms vs 2.33 ms native DirectX 12.',
      fullTable: [
        { res: '720p', al: '2,500.2 FPS', dx12: '2,754.0 FPS', pct: '90.8%' },
        { res: '1080p', al: '1,756.4 FPS', dx12: '1,465.2 FPS', pct: '119.9%' },
        { res: '1440p', al: '1,317.6 FPS', dx12: '859.9 FPS', pct: '153.2%' },
        { res: '4K', al: '708.75 FPS', dx12: '404.73 FPS', pct: '175.1%' }
      ],
      methodNote: 'Measured on Windows 11 with an NVIDIA RTX 4060 Ti (8 GB) and LayerBench v0.4.1 (102/102 checks, 0.9996 visual match). 4K 1% low: 667.1 FPS vs 379.5 native. 720p is tucked here because very short low-resolution warmups can catch the GPU before it boosts to full clock speed.',
      rows: [
        {
          res: '1080p',
          dims: '1920 x 1080',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 100.0, val: '1,756.4 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 83.4, val: '1,465.2 FPS' }
          ],
          delta: '119.9%',
          deltaNeutral: false,
          meta: 'vs Native DX12'
        },
        {
          res: '1440p',
          dims: '2560 x 1440',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 75.0, val: '1,317.6 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 49.0, val: '859.9 FPS' }
          ],
          delta: '153.2%',
          deltaNeutral: false,
          meta: 'vs Native DX12'
        },
        {
          res: '4K',
          dims: '3840 x 2160',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 40.4, val: '708.75 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 23.0, val: '404.73 FPS' }
          ],
          delta: '175.1%',
          deltaNeutral: false,
          meta: '1% low 667.1 FPS \u00B7 1.12 ms GPU'
        }
      ]
    },
    'std-full-331': {
      title: 'Standard (RT Full)',
      badge: '122.2% at 4K',
      badgeClass: 'bench-badge bench-badge-emerald',
      sub: 'Full ray tracing enabled. Faster than native DirectX 12 at 1440p and 4K.',
      legend: [
        { cls: 'swatch-cobalt', label: 'AnotherLayer (Vulkan 1.4)' },
        { cls: 'swatch-slate', label: 'Native Windows DX12' }
      ],
      note: '4K GPU time: 1.95 ms vs 2.63 ms native DirectX 12.',
      fullTable: [
        { res: '720p', al: '1,954.8 FPS', dx12: '2,280.6 FPS', pct: '85.7%' },
        { res: '1080p', al: '1,235.8 FPS', dx12: '1,317.2 FPS', pct: '93.8%' },
        { res: '1440p', al: '842.0 FPS', dx12: '786.0 FPS', pct: '107.1%' },
        { res: '4K', al: '438.86 FPS', dx12: '359.28 FPS', pct: '122.2%' }
      ],
      methodNote: 'Measured on Windows 11 with an NVIDIA RTX 4060 Ti (8 GB) and LayerBench v0.4.1 (102/102 checks, 0.9996 visual match). 4K 1% low: 412.1 FPS vs 347.6 native. 720p is tucked here because very short low-resolution warmups can catch the GPU before it boosts to full clock speed.',
      rows: [
        {
          res: '1080p',
          dims: '1920 x 1080',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 93.8, val: '1,235.8 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 100.0, val: '1,317.2 FPS' }
          ],
          delta: '93.8%',
          deltaNeutral: true,
          meta: 'vs Native DX12'
        },
        {
          res: '1440p',
          dims: '2560 x 1440',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 63.9, val: '842.0 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 59.7, val: '786.0 FPS' }
          ],
          delta: '107.1%',
          deltaNeutral: false,
          meta: 'vs Native DX12'
        },
        {
          res: '4K',
          dims: '3840 x 2160',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 33.3, val: '438.86 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 27.3, val: '359.28 FPS' }
          ],
          delta: '122.2%',
          deltaNeutral: false,
          meta: '1% low 412.1 FPS \u00B7 1.95 ms GPU'
        }
      ]
    },
    'heavy-off-331': {
      title: 'Heavy Citadel (RT Off)',
      badge: '129.3% at 4K',
      badgeClass: 'bench-badge bench-badge-emerald',
      sub: 'Heavy geometry scene without ray tracing. Leads native DirectX 12 at 4K once boosted.',
      legend: [
        { cls: 'swatch-cobalt', label: 'AnotherLayer (Vulkan 1.4)' },
        { cls: 'swatch-slate', label: 'Native Windows DX12' }
      ],
      note: '4K GPU time: 8.46 ms vs 11.69 ms native DirectX 12. 1080p and 1440p ran during a low-power GPU clock ramp.',
      fullTable: [
        { res: '720p', al: '202.5 FPS', dx12: '290.3 FPS', pct: '69.8% (low-power clock)' },
        { res: '1080p', al: '113.8 FPS', dx12: '171.8 FPS', pct: '66.2% (low-power clock)' },
        { res: '1440p', al: '66.6 FPS', dx12: '109.6 FPS', pct: '60.8% (low-power clock)' },
        { res: '4K', al: '104.29 FPS', dx12: '80.69 FPS', pct: '129.3%' }
      ],
      methodNote: 'Measured on Windows 11 with an NVIDIA RTX 4060 Ti (8 GB) and LayerBench v0.4.1 (102/102 checks). GPU telemetry showed the card stayed in a lower power state (P5) during the short texture upload ramp at 720p to 1440p. At 4K boost clocks (P0), AnotherLayer runs 29.3% faster than native DirectX 12.',
      rows: [
        {
          res: '1080p',
          dims: '1920 x 1080',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 66.2, val: '113.8 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 100.0, val: '171.8 FPS' }
          ],
          delta: '66.2%',
          deltaNeutral: true,
          meta: 'Low-power clock ramp'
        },
        {
          res: '1440p',
          dims: '2560 x 1440',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 38.8, val: '66.6 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 63.8, val: '109.6 FPS' }
          ],
          delta: '60.8%',
          deltaNeutral: true,
          meta: 'Low-power clock ramp'
        },
        {
          res: '4K',
          dims: '3840 x 2160',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 60.7, val: '104.29 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 47.0, val: '80.69 FPS' }
          ],
          delta: '129.3%',
          deltaNeutral: false,
          meta: '1% low 82.1 FPS \u00B7 8.46 ms GPU'
        }
      ]
    },
    'heavy-full-331': {
      title: 'Heavy Citadel (RT Full)',
      badge: '105.0% at 4K',
      badgeClass: 'bench-badge bench-badge-emerald',
      sub: 'Heavy geometry with full ray tracing. Beats native DirectX 12 at 1080p, 1440p, and 4K.',
      legend: [
        { cls: 'swatch-cobalt', label: 'AnotherLayer (Vulkan 1.4)' },
        { cls: 'swatch-slate', label: 'Native Windows DX12' }
      ],
      note: '4K GPU time: 12.22 ms vs 13.18 ms native DirectX 12.',
      fullTable: [
        { res: '720p', al: '97.9 FPS', dx12: '275.5 FPS', pct: '35.6% (low-power clock)' },
        { res: '1080p', al: '214.9 FPS', dx12: '211.4 FPS', pct: '101.6%' },
        { res: '1440p', al: '146.3 FPS', dx12: '145.2 FPS', pct: '100.8%' },
        { res: '4K', al: '75.68 FPS', dx12: '72.10 FPS', pct: '105.0%' }
      ],
      methodNote: 'Measured on Windows 11 with an NVIDIA RTX 4060 Ti (8 GB) and LayerBench v0.4.1 (102/102 checks). 4K 1% low: 73.7 FPS vs 70.1 native. The 720p sub-run dipped while the GPU stayed in a lower power state (P5) during the short texture upload warmup; from 1080p to 4K it runs at full clock and leads native DirectX 12.',
      rows: [
        {
          res: '1080p',
          dims: '1920 x 1080',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 100.0, val: '214.9 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 98.4, val: '211.4 FPS' }
          ],
          delta: '101.6%',
          deltaNeutral: false,
          meta: 'vs Native DX12'
        },
        {
          res: '1440p',
          dims: '2560 x 1440',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 68.1, val: '146.3 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 67.6, val: '145.2 FPS' }
          ],
          delta: '100.8%',
          deltaNeutral: false,
          meta: 'vs Native DX12'
        },
        {
          res: '4K',
          dims: '3840 x 2160',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 35.2, val: '75.68 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 33.6, val: '72.10 FPS' }
          ],
          delta: '105.0%',
          deltaNeutral: false,
          meta: '1% low 73.7 FPS \u00B7 12.22 ms GPU'
        }
      ]
    },
    'extreme-full-331': {
      title: 'Extreme (RT Full)',
      badge: '111.2% at 4K',
      badgeClass: 'bench-badge bench-badge-emerald',
      sub: 'Maximum stress scene with full ray tracing and heavy GPU memory load. Faster at 1080p, 1440p, and 4K.',
      legend: [
        { cls: 'swatch-cobalt', label: 'AnotherLayer (Vulkan 1.4)' },
        { cls: 'swatch-slate', label: 'Native Windows DX12' }
      ],
      note: '4K GPU time: 48.02 ms vs 54.34 ms native DirectX 12.',
      fullTable: [
        { res: '720p', al: '75.5 FPS', dx12: '89.7 FPS', pct: '84.2%' },
        { res: '1080p', al: '61.2 FPS', dx12: '58.1 FPS', pct: '105.3%' },
        { res: '1440p', al: '39.1 FPS', dx12: '36.1 FPS', pct: '108.2%' },
        { res: '4K', al: '19.67 FPS', dx12: '17.69 FPS', pct: '111.2%' }
      ],
      methodNote: 'Measured on Windows 11 with an NVIDIA RTX 4060 Ti (8 GB) and LayerBench v0.4.1 (102/102 checks, exact visual match vs native DX12). 4K 1% low: 19.2 FPS vs 17.5 native. Full JSON traces are published on GitHub.',
      rows: [
        {
          res: '1080p',
          dims: '1920 x 1080',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 100.0, val: '61.2 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 94.9, val: '58.1 FPS' }
          ],
          delta: '105.3%',
          deltaNeutral: false,
          meta: 'vs Native DX12'
        },
        {
          res: '1440p',
          dims: '2560 x 1440',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 63.9, val: '39.1 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 59.0, val: '36.1 FPS' }
          ],
          delta: '108.2%',
          deltaNeutral: false,
          meta: 'vs Native DX12'
        },
        {
          res: '4K',
          dims: '3840 x 2160',
          tracks: [
            { tag: 'AL', cls: 'bar-cobalt', pct: 32.1, val: '19.67 FPS' },
            { tag: 'DX12', cls: 'bar-slate', pct: 28.9, val: '17.69 FPS' }
          ],
          delta: '111.2%',
          deltaNeutral: false,
          meta: '1% low 19.2 FPS \u00B7 48.02 ms GPU'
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

    var methodBodyEl = document.getElementById('bench-method-body');
    if (methodBodyEl && chart.fullTable) {
      methodBodyEl.textContent = '';
      var wrap = el('div', 'res-table-wrap');
      var tbl = el('table', 'res-table');
      var thead = el('thead');
      var hr = el('tr');
      var tblHeaders = chart.tableHeaders || ['Res', 'AnotherLayer', 'Native DX12', 'Share'];
      tblHeaders.forEach(function (h) {
        hr.appendChild(el('th', '', h));
      });
      thead.appendChild(hr);
      tbl.appendChild(thead);

      var tbody = el('tbody');
      chart.fullTable.forEach(function (r) {
        var tr = el('tr');
        tr.appendChild(el('td', '', r.res));
        tr.appendChild(el('td', 'num', r.al));
        tr.appendChild(el('td', 'num', r.dx12));
        tr.appendChild(el('td', 'num', r.pct));
        tbody.appendChild(tr);
      });
      tbl.appendChild(tbody);
      wrap.appendChild(tbl);
      methodBodyEl.appendChild(wrap);

      if (chart.methodNote) {
        var p = el('p', 'bench-method-note', chart.methodNote + ' Full JSON traces are on ');
        var link = el('a', '', 'GitHub');
        link.href = 'https://github.com/Androtim/AnotherLayer';
        link.target = '_blank';
        link.rel = 'noopener noreferrer';
        p.appendChild(link);
        p.appendChild(document.createTextNode('.'));
        methodBodyEl.appendChild(p);
      }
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
      renderBenchChart('all-4k-595');
    }
  } catch (e) {
    renderBenchChart('all-4k-595');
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
