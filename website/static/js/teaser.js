/* Teaser: a hand-designed, synthetic upper-body skeleton signs PROMOTE (both bent hands rise from
   the chest to above the head), then the same motion is played backward, which looks like DEMOTE.
   No ASL-Citizen frame or pose is used. render(t) is a pure function of time so the animation can be
   recorded frame by frame (window.PIBTeaser.renderAt). */
(function () {
  'use strict';
  var NS = 'http://www.w3.org/2000/svg';
  var stage = document.getElementById('stage');
  if (!stage) return;

  // ---- timeline (ms) ----
  var T = { fwd: 2600, hold1: 1700, flip1: 700, bwd: 2600, hold2: 1700, flip2: 700 };
  var CYCLE = T.fwd + T.hold1 + T.flip1 + T.bwd + T.hold2 + T.flip2;
  var N_FRAMES = 16;

  function el(name, attrs, parent) {
    var e = document.createElementNS(NS, name);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function lerp(a, b, t) { return a + (b - a) * t; }
  function clamp(x, a, b) { return Math.max(a, Math.min(b, x)); }
  function ease(t) { return t < .5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; }
  function easeOut(t) { return 1 - Math.pow(1 - t, 3); }

  // ---- geometry (viewBox 420 x 420) ----
  var CX = 210;
  var HEAD = { x: CX, y: 104, r: 36 };
  var NECK = { x: CX, y: 150 };
  var SH = [{ x: 148, y: 176 }, { x: 272, y: 176 }];      // viewer-left, viewer-right shoulder
  var HIP = [{ x: 166, y: 372 }, { x: 254, y: 372 }];
  var UPPER = 80, FORE = 76;

  // PROMOTE wrist path for the viewer-left hand (mirrored for the other): chest -> beside the head,
  // in two pulses (a slight pause mid-way), as a quadratic Bezier.
  var P0 = { x: 176, y: 272 }, P1 = { x: 178, y: 192 }, P2 = { x: 148, y: 84 };
  // elbow path (2D projection: the forearm foreshortens as the hands come forward)
  var E0 = { x: 112, y: 262 }, E1 = { x: 92, y: 250 }, E2 = { x: 92, y: 150 };
  function bezE(u) {
    var a = (1 - u) * (1 - u), b = 2 * (1 - u) * u, c = u * u;
    return { x: a * E0.x + b * E1.x + c * E2.x, y: a * E0.y + b * E1.y + c * E2.y };
  }
  function bez(u) {
    var a = (1 - u) * (1 - u), b = 2 * (1 - u) * u, c = u * u;
    return { x: a * P0.x + b * P1.x + c * P2.x, y: a * P0.y + b * P1.y + c * P2.y };
  }
  // two-step progress: rises, eases, rises again
  function stepped(p) {
    var s1 = ease(clamp(p / 0.48, 0, 1)) * 0.52;
    var s2 = ease(clamp((p - 0.52) / 0.48, 0, 1)) * 0.48;
    return s1 + s2;
  }
  function mirror(pt) { return { x: 2 * CX - pt.x, y: pt.y }; }

  function ik(S, W, side) {   // side -1: elbow to the viewer-left (outward for left arm)
    var dx = W.x - S.x, dy = W.y - S.y, d = Math.sqrt(dx * dx + dy * dy);
    d = clamp(d, Math.abs(UPPER - FORE) + 1, UPPER + FORE - 1);
    var base = Math.atan2(dy, dx);
    var a = Math.acos(clamp((UPPER * UPPER + d * d - FORE * FORE) / (2 * UPPER * d), -1, 1));
    var ang = base + (side < 0 ? a : -a);
    return { x: S.x + UPPER * Math.cos(ang), y: S.y + UPPER * Math.sin(ang) };
  }

  // hand keypoints in a local frame: f = along the hand, s = toward the body midline (bent-B handshape)
  var HAND = [
    [[0, 0], [7, 6], [13, 10], [18, 12]],                       // thumb
    [[0, 0], [23, 7], [33, 8], [37, 14]],                       // index
    [[0, 0], [25, 2.5], [36, 3], [40, 10]],                     // middle
    [[0, 0], [24, -2], [34, -2.5], [38, 4]],                    // ring
    [[0, 0], [21, -6.5], [29, -7], [33, -1.5]]                  // little
  ];
  function handPts(W, E, inward) {
    var fx = W.x - E.x, fy = W.y - E.y, fl = Math.sqrt(fx * fx + fy * fy) || 1;
    fx /= fl; fy /= fl;
    // blend toward pointing up so the hand reads as a bent-B
    fx = fx * 0.45; fy = fy * 0.45 - 0.55;
    fl = Math.sqrt(fx * fx + fy * fy); fx /= fl; fy /= fl;
    var sx = -fy * inward, sy = fx * inward;
    if (sx * inward < 0) { sx = -sx; sy = -sy; }
    return HAND.map(function (ch) {
      return ch.map(function (p) { return { x: W.x + 1.3 * (p[0] * fx + p[1] * sx), y: W.y + 1.3 * (p[0] * fy + p[1] * sy) }; });
    });
  }

  // ---- build the SVG once ----
  var defs = el('defs', {}, stage);
  var gradF = el('linearGradient', { id: 'trajGradF', x1: '0', y1: '1', x2: '0', y2: '0' }, defs);
  el('stop', { offset: '0', 'stop-color': 'var(--fwd)', 'stop-opacity': '.15' }, gradF);
  el('stop', { offset: '1', 'stop-color': 'var(--fwd)', 'stop-opacity': '1' }, gradF);
  var gradB = el('linearGradient', { id: 'trajGradB', x1: '0', y1: '0', x2: '0', y2: '1' }, defs);
  el('stop', { offset: '0', 'stop-color': 'var(--rev)', 'stop-opacity': '.15' }, gradB);
  el('stop', { offset: '1', 'stop-color': 'var(--rev)', 'stop-opacity': '1' }, gradB);
  var mk = el('marker', { id: 'trajHead', viewBox: '0 0 10 10', refX: '5', refY: '5', markerWidth: '7', markerHeight: '7', orient: 'auto-start-reverse' }, defs);
  var mkPath = el('path', { d: 'M1 1 L9 5 L1 9 z', fill: 'var(--fwd)' }, mk);

  // ---- pose palette: pastel version of the usual pose-estimation colour coding ----
  // signer's right arm (viewer-left) apricot, signer's left arm (viewer-right) sage, torso and head
  // neutral slate; each hand's fingers run through a small gradient of its arm's hue (thumb -> little).
  var PAL = {
    body: { bone: '#c3ccd9', fill: '#dfe4ec', edge: '#97a3b6' },
    head: { line: '#d3d9e2', kp: '#b4bdcc', edge: '#8f9bb0' },
    arm: [
      { bone: '#f0b48e', fill: '#f7cdb1', edge: '#d0875c',
        fingers: ['#f2c38c', '#f0ad88', '#eb9a8a', '#e38c98', '#d78aa8'] },
      { bone: '#9fcd9b', fill: '#c3e1bf', edge: '#679f63',
        fingers: ['#cbdc8f', '#b2d394', '#9ac99a', '#86bd9f', '#78b0a4'] }
    ]
  };

  // torso: neutral bones from the shoulders to the hips
  [0, 1].forEach(function (k) {
    el('line', { x1: SH[k].x, y1: SH[k].y, x2: HIP[k].x, y2: HIP[k].y, stroke: PAL.body.bone, 'stroke-width': 4, 'stroke-linecap': 'round', opacity: '.75' }, stage);
  });
  el('line', { x1: HIP[0].x, y1: HIP[0].y, x2: HIP[1].x, y2: HIP[1].y, stroke: PAL.body.bone, 'stroke-width': 4, 'stroke-linecap': 'round', opacity: '.75' }, stage);
  HIP.forEach(function (h) { el('circle', { cx: h.x, cy: h.y, r: 4.5, fill: PAL.body.fill, stroke: PAL.body.edge, 'stroke-width': 1.2 }, stage); });

  // head: a faint silhouette and the five face keypoints of body pose (ears, eyes, nose), connected as
  // in the usual pose skeleton: ear - eye - nose - eye - ear, and the nose down to the neck.
  el('circle', { cx: HEAD.x, cy: HEAD.y, r: HEAD.r, fill: '#fbfaff', stroke: '#e6e2f3', 'stroke-width': 1.2 }, stage);
  var FACE = [{ x: -30, y: 2 }, { x: -12, y: -6 }, { x: 0, y: 8 }, { x: 12, y: -6 }, { x: 30, y: 2 }];
  var FC = {
    ear: { fill: '#e7dcf5', edge: '#a58fc9' },      // lavender
    eye: { fill: '#f6cfdc', edge: '#c9849c' },      // rose
    nose: { fill: '#c9dcf3', edge: '#7d9cc6' }      // powder blue
  };
  var FACE_COL = [FC.ear, FC.eye, FC.nose, FC.eye, FC.ear];
  function fp(i) { return { x: HEAD.x + FACE[i].x, y: HEAD.y + FACE[i].y }; }
  var faceBones = [[0, 1, '#d9cbef'], [1, 2, '#efc1d1'], [2, 3, '#efc1d1'], [3, 4, '#d9cbef']];
  // nose -> neck, drawn first so the neck joint sits on top
  el('line', { x1: fp(2).x, y1: fp(2).y, x2: NECK.x, y2: NECK.y, stroke: '#bfd3ee', 'stroke-width': 4, 'stroke-linecap': 'round' }, stage);
  faceBones.forEach(function (b) {
    el('line', { x1: fp(b[0]).x, y1: fp(b[0]).y, x2: fp(b[1]).x, y2: fp(b[1]).y, stroke: b[2], 'stroke-width': 3, 'stroke-linecap': 'round' }, stage);
  });
  FACE.forEach(function (p, i) {
    var c = FACE_COL[i];
    el('circle', { cx: fp(i).x, cy: fp(i).y, r: i === 2 ? 3.8 : 3.4, fill: c.fill, stroke: c.edge, 'stroke-width': 1.1 }, stage);
  });

  // trajectories (both wrists): full path, faint; direction arrows
  function trajD(mirrorIt, reverse) {
    var pts = [];
    for (var k = 0; k <= 40; k++) { var p = bez(k / 40); pts.push(mirrorIt ? mirror(p) : p); }
    if (reverse) pts.reverse();
    return 'M' + pts.map(function (p) { return p.x.toFixed(1) + ' ' + p.y.toFixed(1); }).join(' L ');
  }
  var trajs = [0, 1].map(function (m) {
    return el('path', { class: 'traj', d: trajD(m, false), stroke: 'url(#trajGradF)' }, stage);
  });
  var arrows = [0, 1].map(function () { return el('path', { d: 'M0 -5.5 L11 0 L0 5.5 z', fill: 'var(--fwd)', opacity: '0' }, stage); });

  // comet trail of the wrists
  var TRAIL = 14;
  var trailDots = [0, 1].map(function () {
    var arr = [];
    for (var k = 0; k < TRAIL; k++) arr.push(el('circle', { r: 3, fill: 'var(--fwd)', opacity: 0 }, stage));
    return arr;
  });

  // neck and shoulders (neutral)
  function bone(col, w) { return el('line', { stroke: col, 'stroke-width': w, 'stroke-linecap': 'round' }, stage); }
  function joint(c, r) { return el('circle', { r: r, fill: c.fill, stroke: c.edge, 'stroke-width': 1.2 }, stage); }
  var shoulderLine = el('path', { d: 'M' + SH[0].x + ' ' + SH[0].y + ' L ' + NECK.x + ' ' + (NECK.y + 4) + ' L ' + SH[1].x + ' ' + SH[1].y,
    fill: 'none', stroke: PAL.body.bone, 'stroke-width': 4.5, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }, stage);
  var arms = [0, 1].map(function (k) {
    var c = PAL.arm[k];
    return {
      upper: bone(c.bone, 5),
      fore: bone(c.bone, 5),
      fingers: HAND.map(function (h, j) { return el('polyline', { fill: 'none', stroke: c.fingers[j], 'stroke-width': 2.2, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }, stage); }),
      tips: HAND.map(function (h, j) { return el('circle', { r: 2.1, fill: c.fingers[j], stroke: c.edge, 'stroke-width': .8 }, stage); }),
      elbow: joint(c, 5),
      wrist: joint(c, 4.6)
    };
  });
  SH.forEach(function (s, k) { var j = joint(PAL.body, 5.4); j.setAttribute('cx', s.x); j.setAttribute('cy', s.y); });
  var nj = joint(PAL.body, 4.4); nj.setAttribute('cx', NECK.x); nj.setAttribute('cy', NECK.y);

  // ---- panel elements ----
  var strip = document.getElementById('teaserStrip');
  var badge = document.getElementById('stageBadge');
  var modeTag = document.getElementById('modeTag');
  var timeArrow = document.getElementById('timeArrow');
  var tlL = document.getElementById('tlLeft'), tlR = document.getElementById('tlRight');
  var ansReads = document.getElementById('ansReads');
  var ansBlind = document.getElementById('ansBlind');
  var cells = [];
  if (strip) {
    for (var c = 0; c < N_FRAMES; c++) {
      var d = document.createElement('div');
      d.className = 'cell';
      d.textContent = String(c + 1);
      strip.appendChild(d);
      cells.push(d);
    }
  }
  function shade(i) {   // frame index -> shade, light to dark as in the paper's figures
    var t = i / (N_FRAMES - 1);
    return 'color-mix(in srgb, var(--cell-hi) ' + Math.round(t * 100) + '%, var(--cell-lo))';
  }
  cells.forEach(function (cl, i) {
    cl.style.background = shade(i);
    cl.style.color = 'var(--ink-2)';
  });

  var lastAns = '';
  function ansHTML(gloss, note, cls) {
    return '<span class="ans"><span class="g">' + gloss + '</span><span class="s ' + cls + '">' + note + '</span></span>';
  }
  function setAnswers(state, alpha) {
    // state: 'think' | 'fwd' | 'bwd'
    if (state !== lastAns) {
      if (state === 'think') {
        ansReads.innerHTML = ansBlind.innerHTML = '<span class="ans wait"><span class="g">&hellip;</span><span class="s"></span></span>';
      } else if (state === 'fwd') {
        ansReads.innerHTML = ansHTML('PROMOTE', 'recorded sign', 'ok');
        ansBlind.innerHTML = ansHTML('PROMOTE', 'recorded sign', 'ok');
      } else {
        ansReads.innerHTML = ansHTML('DEMOTE', 'the mate', 'ok');
        ansBlind.innerHTML = ansHTML('PROMOTE', 'not the mate', 'no');
      }
      lastAns = state;
    }
    [ansReads, ansBlind].forEach(function (n) {
      var a = n.querySelector('.ans');
      if (a && state !== 'think') a.style.opacity = alpha.toFixed(3);
    });
  }

  var lastMode = '';
  function setMode(mode) {
    if (mode === lastMode) return;
    lastMode = mode;
    var bwd = mode === 'bwd';
    badge.setAttribute('data-mode', mode);
    badge.innerHTML = bwd ? '<svg aria-hidden="true" style="transform:scaleX(-1)"><use href="#i-play"/></svg>played backward'
                          : '<svg aria-hidden="true"><use href="#i-play"/></svg>played forward';
    modeTag.setAttribute('data-mode', mode);
    modeTag.innerHTML = bwd ? 'reversed clip <i>R</i>(<i>v</i>)' : 'forward clip <i>v</i>';
    var col = bwd ? 'var(--rev)' : 'var(--fwd)';
    trajs.forEach(function (p, m) { p.setAttribute('stroke', bwd ? 'url(#trajGradB)' : 'url(#trajGradF)'); });
    arrows.forEach(function (a) { a.setAttribute('fill', col); });
    mkPath.setAttribute('fill', col);
    trailDots.forEach(function (arr) { arr.forEach(function (dot) { dot.setAttribute('fill', col); }); });
  }

  // ---- the pose at progress u (0 = chest, 1 = above the head) ----
  var history = [[], []];
  function drawPose(u, playingDir, moving) {
    var W = [bez(u), mirror(bez(u))];
    var sh = 'M' + SH[0].x + ' ' + SH[0].y + ' L ' + NECK.x + ' ' + (NECK.y + 4) + ' L ' + SH[1].x + ' ' + SH[1].y;
    shoulderLine.setAttribute('d', sh);
    [0, 1].forEach(function (k) {
      var S = SH[k], w = W[k];
      var E = bezE(u); if (k === 1) E = mirror(E);
      var A = arms[k];
      A.upper.setAttribute('x1', S.x); A.upper.setAttribute('y1', S.y); A.upper.setAttribute('x2', E.x); A.upper.setAttribute('y2', E.y);
      A.fore.setAttribute('x1', E.x); A.fore.setAttribute('y1', E.y); A.fore.setAttribute('x2', w.x); A.fore.setAttribute('y2', w.y);
      A.elbow.setAttribute('cx', E.x); A.elbow.setAttribute('cy', E.y);
      A.wrist.setAttribute('cx', w.x); A.wrist.setAttribute('cy', w.y);
      var hp = handPts(w, E, k === 0 ? 1 : -1);
      hp.forEach(function (ch, j) {
        A.fingers[j].setAttribute('points', ch.map(function (p) { return p.x.toFixed(1) + ',' + p.y.toFixed(1); }).join(' '));
        var tip = ch[ch.length - 1];
        A.tips[j].setAttribute('cx', tip.x); A.tips[j].setAttribute('cy', tip.y);
      });
    });
  }

  function trailAt(uNow, dir, alpha) {
    // the trail samples previous positions along the path in the direction of play
    [0, 1].forEach(function (k) {
      for (var j = 0; j < TRAIL; j++) {
        var du = (j + 1) * 0.018;
        var u = uNow - dir * du;
        var dot = trailDots[k][j];
        if (u < 0 || u > 1 || alpha <= 0) { dot.setAttribute('opacity', 0); continue; }
        var p = bez(u); if (k === 1) p = mirror(p);
        dot.setAttribute('cx', p.x); dot.setAttribute('cy', p.y);
        dot.setAttribute('r', (2.6 - j * 0.13).toFixed(2));
        dot.setAttribute('opacity', ((1 - j / TRAIL) * 0.35 * alpha).toFixed(3));
      }
    });
  }

  function placeArrows(dir) {
    // a direction chevron at the middle of each trajectory, pointing in the direction of play
    [0, 1].forEach(function (k) {
      var u = 0.62, e = 0.02;
      var a = bez(u - e), b = bez(u + e);
      if (k === 1) { a = mirror(a); b = mirror(b); }
      var ang = Math.atan2(b.y - a.y, b.x - a.x) * 180 / Math.PI + (dir < 0 ? 180 : 0);
      var p = bez(u); if (k === 1) p = mirror(p);
      var off = k === 0 ? -24 : 24;
      arrows[k].setAttribute('transform', 'translate(' + (p.x + off).toFixed(1) + ' ' + p.y.toFixed(1) + ') rotate(' + ang.toFixed(1) + ')');
      arrows[k].setAttribute('opacity', '.9');
    });
  }

  function setStrip(reorder, playIdx) {
    // reorder: 0 = forward order, 1 = reversed order. In between, the strip fades out, swaps its
    // order at the midpoint and fades back in, so no intermediate frame shows overlapping cells.
    var rev = reorder >= 0.5;
    var vis = Math.abs(1 - 2 * reorder);
    if (strip) strip.style.opacity = (0.15 + 0.85 * vis).toFixed(3);
    cells.forEach(function (cl, i) {
      var slot = rev ? N_FRAMES - 1 - i : i;
      cl.style.left = 'calc(' + (slot * 100 / N_FRAMES).toFixed(3) + '% + 1.5px)';
      cl.classList.toggle('on', slot === playIdx && (reorder === 0 || reorder === 1));
    });
    if (timeArrow) timeArrow.style.transform = rev ? 'scaleX(-1)' : 'none';
    if (tlL && tlR) { tlL.textContent = rev ? 'frame 16' : 'frame 1'; tlR.textContent = rev ? 'frame 1' : 'frame 16'; }
  }

  // ---- render(t) ----
  function render(tms) {
    var t = ((tms % CYCLE) + CYCLE) % CYCLE;
    var b1 = T.fwd, b2 = b1 + T.hold1, b3 = b2 + T.flip1, b4 = b3 + T.bwd, b5 = b4 + T.hold2;
    var u, mode, reorder, playIdx = -1, ans, alpha = 1, dir, trailAlpha = 1;
    if (t < b1) {                          // forward pass
      var p = t / T.fwd; u = stepped(p); mode = 'fwd'; reorder = 0; dir = 1;
      playIdx = Math.min(N_FRAMES - 1, Math.floor(p * N_FRAMES)); ans = 'think';
    } else if (t < b2) {                   // hold, answer forward
      u = 1; mode = 'fwd'; reorder = 0; dir = 1; ans = 'fwd'; alpha = easeOut(clamp((t - b1) / 350, 0, 1));
      trailAlpha = 1 - clamp((t - b1) / 500, 0, 1);
    } else if (t < b3) {                   // strip flips to reversed order
      u = 1; mode = 'bwd'; reorder = ease((t - b2) / T.flip1); dir = -1; ans = 'think'; trailAlpha = 0;
    } else if (t < b4) {                   // backward pass
      var q = (t - b3) / T.bwd; u = 1 - stepped(q); mode = 'bwd'; reorder = 1; dir = -1;
      playIdx = Math.min(N_FRAMES - 1, Math.floor(q * N_FRAMES)); ans = 'think';
    } else if (t < b5) {                   // hold, answer reversed
      u = 0; mode = 'bwd'; reorder = 1; dir = -1; ans = 'bwd'; alpha = easeOut(clamp((t - b4) / 350, 0, 1));
      trailAlpha = 1 - clamp((t - b4) / 500, 0, 1);
    } else {                               // strip flips back
      u = 0; mode = 'fwd'; reorder = 1 - ease((t - b5) / T.flip2); dir = 1; ans = 'think'; trailAlpha = 0;
    }
    setMode(mode);
    drawPose(u);
    trailAt(u, dir, trailAlpha);
    placeArrows(dir);
    setStrip(reorder, playIdx);
    setAnswers(ans, alpha);
  }

  // ---- loop ----
  var reduce = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
  var playing = !reduce, t0 = performance.now(), tPaused = T.fwd + 900, raf = 0, visible = true;
  var btn = document.getElementById('teaserPlay');
  function syncBtn() {
    if (!btn) return;
    btn.setAttribute('aria-pressed', playing ? 'false' : 'true');
    btn.innerHTML = playing ? '<svg aria-hidden="true"><use href="#i-pause"/></svg><span>Pause</span>'
                            : '<svg aria-hidden="true"><use href="#i-play"/></svg><span>Play</span>';
  }
  function frame(now) {
    raf = 0;
    if (!playing || !visible) return;
    render(now - t0);
    raf = requestAnimationFrame(frame);
  }
  function start() { if (!raf && playing && visible) { t0 = performance.now() - tPaused; raf = requestAnimationFrame(frame); } }
  function stop() { tPaused = performance.now() - t0; if (raf) cancelAnimationFrame(raf); raf = 0; }
  if (btn) btn.addEventListener('click', function () {
    if (playing) { stop(); playing = false; } else { playing = true; start(); }
    syncBtn();
  });
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(function (es) {
      visible = es[0].isIntersecting;
      if (visible) start(); else if (raf) stop();
    }).observe(stage);
  }
  document.addEventListener('visibilitychange', function () { if (document.hidden) { if (raf) stop(); } else start(); });

  render(tPaused);
  syncBtn();
  start();

  // Hooks for recording (GIF / static frame) and for the OG image.
  window.PIBTeaser = {
    cycle: CYCLE,
    phases: T,
    renderAt: function (ms) { playing = false; stop(); syncBtn(); render(ms); },
    resume: function () { playing = true; start(); syncBtn(); }
  };
})();
