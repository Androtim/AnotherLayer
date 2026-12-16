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

  // Showcase View Switchers (Stress Lab vs 4K Scene)
  var views = {
    hud: {
      src: './assets/layerbench-hud.png',
      alt: 'LayerBench v0.3.0 Stress Lab running at 1080p with ray-traced shadows and reflections',
      heroCaption: '1080p Stress Lab with ray tracing, memory surge testing, and frame telemetry.',
      benchCaption: 'Stress Lab (1080p) with toggles for ray tracing, SSAO, TAA, upscaling, and memory surges.'
    },
    '4k': {
      src: './assets/layerbench-4k.png',
      alt: 'LayerBench v0.3.0 4K 3840x2160 scene render with soft shadows and ray-traced lighting',
      heroCaption: '4K (3840x2160) scene: 351.6 FPS RT OFF, 297.0 FPS RT ON on RTX 4060 Ti.',
      benchCaption: '4K Scene (3840x2160): 351.6 FPS RT OFF, 297.0 FPS RT ON inside AnotherLayer (89 to 94% of native DX12).'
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
