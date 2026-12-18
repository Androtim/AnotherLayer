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

  // Showcase View Switchers (v0.4.0 Heavy / HUD & v0.3.0 Baseline)
  var views = {
    'v04-heavy': {
      src: './assets/layerbench-v04-heavy.jpg',
      alt: 'LayerBench v0.4.0 Heavy Citadel scene at 1080p with 2.28M triangles, 32 point lights, ray-traced shadows and reflections, SSAO, SSR, volumetric fog, and TAA',
      heroCaption: 'Heavy Citadel 3D stress scene inside AnotherLayer with 2.28M triangles, 32 point lights, ray-traced shadows, reflections, fog, and adaptive video memory.',
      benchCaption: 'Heavy Citadel 3D stress scene inside AnotherLayer. Our latest 4K run now matches and beats native Windows DirectX 12.'
    },
    'v04-hud': {
      src: './assets/layerbench-v04-hud.jpg',
      alt: 'LayerBench v0.4.0 Adaptive Stress Lab HUD running inside AnotherLayer with Heavy Citadel preset and telemetry',
      heroCaption: 'Adaptive Stress Lab inside AnotherLayer during a heavy memory-surge test. Live telemetry tracks frame timing and memory headroom.',
      benchCaption: 'Adaptive Stress Lab HUD inside AnotherLayer during a memory-surge test. Live controls adjust ray tracing, fog, reflections, and memory load.'
    },
    hud: {
      src: './assets/layerbench-hud.png',
      alt: 'LayerBench v0.3.0 Stress Lab running at 1080p with ray-traced shadows and reflections',
      heroCaption: 'Earlier Stress Lab baseline at 1080p with ray tracing, memory surge testing, and live frame telemetry.',
      benchCaption: 'Earlier Stress Lab baseline behind the multi-resolution comparison bars, with live toggles for ray tracing and memory surges.'
    },
    '4k': {
      src: './assets/layerbench-4k.png',
      alt: 'LayerBench v0.3.0 4K 3840x2160 scene render with soft shadows and ray-traced lighting',
      heroCaption: 'Earlier 4K baseline scene running inside AnotherLayer with soft shadows and ray-traced lighting.',
      benchCaption: 'Earlier 4K baseline scene running inside AnotherLayer with soft shadows and ray-traced lighting.'
    }
  };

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
  }

  document.querySelectorAll('[data-showcase-target]').forEach(function (btn) {
    btn.addEventListener('click', function () {
      var target = btn.getAttribute('data-showcase-target');
      var viewKey = btn.getAttribute('data-view');
      setShowcaseView(target, viewKey);
    });
  });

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
