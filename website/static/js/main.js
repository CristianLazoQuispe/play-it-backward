/* Play It Backward: page behaviour. KaTeX rendering, the Rev38 pair list, the per-pair results viewer
   (precomputed), the vector-figure animations and the BibTeX copy button. Data: static/js/data.js. */
(function () {
  'use strict';
  var PAIRS = window.PIB_PAIRS || [];
  var N_FRAMES = 16;

  function $(s, r) { return (r || document).querySelector(s); }
  function $all(s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }

  /* ---------- KaTeX: [data-tex] elements keep a plain-text fallback until KaTeX renders ---------- */
  function renderTex() {
    if (!window.katex) return;
    $all('[data-tex]').forEach(function (el) {
      var display = el.classList.contains('eq-tex');
      try { window.katex.render(el.getAttribute('data-tex'), el, { displayMode: display, throwOnError: false, output: 'htmlAndMathml' }); }
      catch (e) { /* keep the fallback text */ }
    });
  }

  /* ---------- Rev38 pair list ---------- */
  function pairLabel(p) {
    return esc(p.a) + '<span class="x">⇄</span>' + esc(p.b);
  }
  function renderPairs(filter) {
    var list = $('#pairList');
    if (!list) return;
    var rows = PAIRS.filter(function (p) { return p.s === filter; });
    list.innerHTML = rows.map(function (p, k) {
      return '<li><span class="i">' + (k + 1) + '</span><span class="p">' + pairLabel(p) + (p.sym ? ' †' : '') +
        '</span><span class="n" title="test clips">' + p.n + '</span></li>';
    }).join('');
  }
  $all('#pairs [data-filter]').forEach(function (b) {
    b.addEventListener('click', function () {
      $all('#pairs [data-filter]').forEach(function (o) { o.setAttribute('aria-pressed', String(o === b)); });
      renderPairs(b.getAttribute('data-filter'));
    });
  });
  renderPairs('exact');

  /* ---------- examples: inputs -> outputs ---------- */
  function stripHTML(reversed) {
    var h = '';
    for (var i = 0; i < N_FRAMES; i++) {
      var slot = reversed ? N_FRAMES - 1 - i : i;
      var t = i / (N_FRAMES - 1);
      h += '<div class="cell" style="left:calc(' + (slot * 100 / N_FRAMES).toFixed(3) + '% + 1.5px);' +
        'background:color-mix(in srgb, var(--cell-hi) ' + Math.round(t * 100) + '%, var(--cell-lo));' +
        'color:var(--ink-2)">' + (i + 1) + '</div>';
    }
    return '<div class="strip" aria-hidden="true">' + h + '</div>';
  }
  var ARROW = '<svg viewBox="0 0 26 12" aria-hidden="true"><line x1="1" y1="6" x2="21" y2="6" stroke="currentColor" stroke-width="1.3"/><path d="M19 2 L25 6 L19 10 Z" fill="currentColor"/></svg>';

  var exact = PAIRS.filter(function (p) { return p.s === 'exact'; });
  var sel = $('#exSel'), swapBtn = $('#exSwap'), grid = $('#exGrid'), meas = $('#exMeasure');
  var swapped = false;
  function renderExample() {
    var p = exact[+sel.value] || exact[0];
    var A = swapped ? p.b : p.a, B = swapped ? p.a : p.b;
    grid.innerHTML =
      '<div class="ex-h h-tag"></div><div class="ex-h">Input</div><div class="ex-h h-arr"></div><div class="ex-h h-out">Expected answer</div>' +
      '<div class="ex-tag fwd">forward<small>as recorded</small></div>' +
      '<div class="ex-in">' + stripHTML(false) + '<p>a test clip of <span class="gl">' + esc(A) + '</span></p></div>' +
      '<div class="ex-arr">' + ARROW + '</div>' +
      '<div class="ex-out"><span class="g">' + esc(A) + '</span><small>the recorded gloss</small></div>' +
      '<div class="ex-tag rev">reversed<small>last frame first</small></div>' +
      '<div class="ex-in">' + stripHTML(true) + '<p>the same clip of <span class="gl">' + esc(A) + '</span>, played backward</p></div>' +
      '<div class="ex-arr">' + ARROW + '</div>' +
      (p.symg === A
        ? '<div class="ex-out"><span class="g">' + esc(A) + '</span><small>a temporally symmetric gloss reads as itself: not scored (rule A)</small></div>'
        : '<div class="ex-out"><span class="g" style="color:var(--rev)">' + esc(B) + '</span><small>the mate (chance 1 / 2,731)</small></div>');
    var ns = p.ns || p.n;
    var kc = Math.round(p.ce * ns / 100), km = Math.round(p.mg * ns / 100);
    function bar(label, pct, k, color) {
      return '<div class="bar-row"><span class="lbl">' + label + '</span>' +
        '<span class="track"><span class="fill" style="width:' + pct + '%;background:' + color + '"></span></span>' +
        '<span class="v">' + Math.round(pct) + '%<small>' + k + ' / ' + ns + '</small></span></div>';
    }
    var other = p.symg === p.a ? p.b : p.a;
    meas.innerHTML = (p.symg
      ? '<p>PocketSign on the ' + ns + ' test clips of <span class="gl">' + esc(other) + '</span>, each played backward: share answered as the mate <span class="gl">' + esc(p.symg) +
        '</span> († ' + esc(p.symg) + ' is temporally symmetric, so this pair is scored one way only; rule A).</p>'
      : '<p>PocketSign on the ' + ns + ' test clips of <span class="gl">' + esc(p.a) + '</span> and <span class="gl">' + esc(p.b) +
        '</span>, each played backward: share answered as the mate.</p>') +
      bar('CE (reference)', p.ce, kc, 'var(--ce)') +
      bar('+ reverse negative', p.mg, km, 'var(--rn)');
  }
  if (sel && grid && meas && exact.length) {
    sel.innerHTML = exact.map(function (p, k) {
      return '<option value="' + k + '">' + esc(p.a) + ' ⇄ ' + esc(p.b) + (p.sym ? ' †' : '') + '</option>';
    }).join('');
    var start = 0;
    exact.forEach(function (p, k) { if (p.a === 'DEMOTE' && p.b === 'PROMOTE') start = k; });
    sel.value = String(start);
    swapped = true;   // start from PROMOTE, as in the teaser
    sel.addEventListener('change', function () { swapped = false; renderExample(); });
    if (swapBtn) swapBtn.addEventListener('click', function () { swapped = !swapped; renderExample(); });
    renderExample();
  }

  /* ---------- vector figures: play their short animation each time they scroll into view ----------
     Without JS, or with prefers-reduced-motion, the figures stay in their final (complete) state. */
  var reduceMotion = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (reduceMotion) $all('.ob-flow').forEach(function (g) { g.remove(); });
  if (!reduceMotion && 'IntersectionObserver' in window) {
    $all('.rt, .anim-fig').forEach(function (fig) {
      fig.classList.add(fig.classList.contains('rt') ? 'rt-anim' : 'fig-anim');
      new IntersectionObserver(function (es) {
        es.forEach(function (e) {
          if (e.isIntersecting && e.intersectionRatio >= 0.45) fig.classList.add('is-in');
          else if (!e.isIntersecting) fig.classList.remove('is-in');
        });
      }, { threshold: [0, 0.45] }).observe(fig);
    });
  }

  /* ---------- BibTeX copy ---------- */
  var copy = $('#copyBib');
  if (copy) copy.addEventListener('click', function () {
    var text = $('#bibText').textContent;
    var label = copy.querySelector('span');
    function done(ok) { label.textContent = ok ? 'Copied' : 'Select and copy'; setTimeout(function () { label.textContent = 'Copy'; }, 1800); }
    function fallback() {
      var ta = document.createElement('textarea');
      ta.value = text; ta.setAttribute('readonly', ''); ta.style.position = 'fixed'; ta.style.opacity = '0';
      document.body.appendChild(ta); ta.select();
      var ok = false; try { ok = document.execCommand('copy'); } catch (e) {}
      document.body.removeChild(ta); done(ok);
    }
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(text).then(function () { done(true); }, fallback);
    } else fallback();
  });

  if (window.katex) renderTex();
  else window.addEventListener('load', renderTex);
})();
