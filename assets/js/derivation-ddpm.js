/*
 * Interactive figures for /blog/derivations/ddpm/.
 * Plain canvas, no dependencies. Colours follow the site's --tech-* variables,
 * so every figure redraws when the light/dark theme changes.
 */
(function (root) {
  "use strict";

  // ---------------------------------------------------------------------------
  // Maths: schedules, RNG, toy data
  // ---------------------------------------------------------------------------

  function makeSchedule(betas) {
    var T = betas.length;
    var beta = new Float64Array(T + 1);
    var alpha = new Float64Array(T + 1);
    var abar = new Float64Array(T + 1);
    alpha[0] = 1;
    abar[0] = 1;
    for (var t = 1; t <= T; t++) {
      beta[t] = betas[t - 1];
      alpha[t] = 1 - beta[t];
      abar[t] = abar[t - 1] * alpha[t];
    }
    var logsnr = new Float64Array(T + 1);
    var sqrtAbar = new Float64Array(T + 1);
    var sqrt1mAbar = new Float64Array(T + 1);
    var weight = new Float64Array(T + 1); // VLB weight in eps-space, sigma_t^2 = beta_t
    var wsum = 0;
    for (t = 1; t <= T; t++) {
      logsnr[t] = Math.log(abar[t] / (1 - abar[t]));
      sqrtAbar[t] = Math.sqrt(abar[t]);
      sqrt1mAbar[t] = Math.sqrt(1 - abar[t]);
      weight[t] = beta[t] / (2 * alpha[t] * (1 - abar[t]));
      wsum += weight[t];
    }
    // relative to L_simple (which weighs every t by 1)
    for (t = 1; t <= T; t++) weight[t] = (weight[t] * T) / wsum;
    return {
      T: T,
      beta: beta,
      alpha: alpha,
      abar: abar,
      logsnr: logsnr,
      sqrtAbar: sqrtAbar,
      sqrt1mAbar: sqrt1mAbar,
      weight: weight,
    };
  }

  function linearSchedule(T, b1, bT) {
    var b = [];
    for (var t = 1; t <= T; t++) b.push(b1 + ((bT - b1) * (t - 1)) / Math.max(1, T - 1));
    return makeSchedule(b);
  }

  // Nichol & Dhariwal (2021)
  function cosineSchedule(T, s) {
    s = s === undefined ? 0.008 : s;
    function f(t) {
      var v = Math.cos((((t / T + s) / (1 + s)) * Math.PI) / 2);
      return v * v;
    }
    var b = [];
    for (var t = 1; t <= T; t++) b.push(Math.min(1 - f(t) / f(t - 1), 0.999));
    return makeSchedule(b);
  }

  function rng(seed) {
    var a = seed >>> 0;
    function uniform() {
      a = (a + 0x6d2b79f5) >>> 0;
      var r = Math.imul(a ^ (a >>> 15), 1 | a);
      r = (r + Math.imul(r ^ (r >>> 7), 61 | r)) ^ r;
      return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
    }
    var spare = null;
    function normal() {
      if (spare !== null) {
        var s = spare;
        spare = null;
        return s;
      }
      var u = 0;
      while (u === 0) u = uniform();
      var v = uniform();
      var m = Math.sqrt(-2 * Math.log(u));
      spare = m * Math.sin(2 * Math.PI * v);
      return m * Math.cos(2 * Math.PI * v);
    }
    return { uniform: uniform, normal: normal };
  }

  // A 32x32 smiley in [-1, 1], used as the "image" x_0
  function smiley(n) {
    var img = new Float64Array(n * n);
    var c = (n - 1) / 2;
    for (var i = 0; i < n; i++) {
      for (var j = 0; j < n; j++) {
        var x = (j - c) / (n / 2);
        var y = (i - c) / (n / 2);
        var r = Math.sqrt(x * x + y * y);
        var v = -0.85 + 0.25 * y; // background
        if (r < 0.82) v = 0.85; // face
        if (r >= 0.82 && r < 0.92) v = -0.2; // rim
        var ex = Math.abs(x) - 0.3;
        var ey = y + 0.25;
        if (ex * ex + ey * ey < 0.012) v = -1; // eyes
        var sr = Math.sqrt(x * x + (y + 0.05) * (y + 0.05));
        if (y > 0.12 && sr > 0.42 && sr < 0.55) v = -1; // smile
        img[i * n + j] = v;
      }
    }
    return img;
  }

  // 1-D toy data: mixture of three Gaussians
  var MIX = {
    pi: [0.3, 0.45, 0.25],
    mu: [-2.2, 0.3, 2.0],
    sd: [0.25, 0.35, 0.2],
  };

  function mixParams(abar) {
    var m = [];
    var v = [];
    var sa = Math.sqrt(abar);
    for (var k = 0; k < 3; k++) {
      m.push(sa * MIX.mu[k]);
      v.push(abar * MIX.sd[k] * MIX.sd[k] + 1 - abar);
    }
    return { m: m, v: v };
  }

  function mixDensity(x, p) {
    var d = 0;
    for (var k = 0; k < 3; k++) {
      var z = x - p.m[k];
      d += (MIX.pi[k] * Math.exp((-0.5 * z * z) / p.v[k])) / Math.sqrt(2 * Math.PI * p.v[k]);
    }
    return d;
  }

  // grad_x log q_t(x) for the noised mixture (exact)
  function mixScore(x, p) {
    var num = 0;
    var den = 0;
    for (var k = 0; k < 3; k++) {
      var z = x - p.m[k];
      var w = (MIX.pi[k] * Math.exp((-0.5 * z * z) / p.v[k])) / Math.sqrt(p.v[k]);
      num += w * (-z / p.v[k]);
      den += w;
    }
    return den > 0 ? num / den : -x;
  }

  function sampleMix(r) {
    var u = r.uniform();
    var k = u < MIX.pi[0] ? 0 : u < MIX.pi[0] + MIX.pi[1] ? 1 : 2;
    return MIX.mu[k] + MIX.sd[k] * r.normal();
  }

  // forward chain x_0 -> x_T, every step stored
  function forwardPaths(S, n, seed) {
    var r = rng(seed);
    var paths = [];
    for (var i = 0; i < n; i++) {
      var p = new Float64Array(S.T + 1);
      p[0] = sampleMix(r);
      for (var t = 1; t <= S.T; t++) {
        p[t] = Math.sqrt(S.alpha[t]) * p[t - 1] + Math.sqrt(S.beta[t]) * r.normal();
      }
      paths.push(p);
    }
    return paths;
  }

  // ancestral sampling with the ideal eps*(x_t, t) = -sqrt(1 - abar_t) * score, sigma_t^2 = beta_t
  function reversePaths(S, n, seed) {
    var r = rng(seed);
    var paths = [];
    var params = [];
    for (var t = 0; t <= S.T; t++) params.push(mixParams(S.abar[t]));
    for (var i = 0; i < n; i++) {
      var p = new Float64Array(S.T + 1);
      p[S.T] = r.normal();
      for (t = S.T; t >= 1; t--) {
        var x = p[t];
        var eps = -S.sqrt1mAbar[t] * mixScore(x, params[t]);
        var mean = (x - (S.beta[t] / S.sqrt1mAbar[t]) * eps) / Math.sqrt(S.alpha[t]);
        p[t - 1] = mean + (t > 1 ? Math.sqrt(S.beta[t]) * r.normal() : 0);
      }
      paths.push(p);
    }
    return paths;
  }

  // ---------------------------------------------------------------------------
  // Drawing helpers
  // ---------------------------------------------------------------------------

  function parseColor(s) {
    s = (s || "").trim();
    var m;
    if ((m = /^#([0-9a-f]{3})$/i.exec(s))) {
      return [0, 1, 2].map(function (i) {
        return parseInt(m[1][i] + m[1][i], 16);
      });
    }
    if ((m = /^#([0-9a-f]{6})/i.exec(s))) {
      return [0, 2, 4].map(function (i) {
        return parseInt(m[1].substr(i, 2), 16);
      });
    }
    if ((m = /rgba?\(([^)]+)\)/i.exec(s))) {
      return m[1]
        .split(",")
        .slice(0, 3)
        .map(function (x) {
          return parseFloat(x);
        });
    }
    return [128, 128, 128];
  }

  function rgba(c, a) {
    var v = parseColor(c);
    return "rgba(" + v[0] + "," + v[1] + "," + v[2] + "," + a + ")";
  }

  var FONT = '"JetBrains Mono", ui-monospace, Menlo, Consolas, monospace';

  function niceTicks(lo, hi, n) {
    var span = hi - lo;
    var step = Math.pow(10, Math.floor(Math.log10(span / n)));
    var err = (n * step) / span;
    if (err <= 0.15) step *= 10;
    else if (err <= 0.35) step *= 5;
    else if (err <= 0.75) step *= 2;
    var ticks = [];
    for (var v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) ticks.push(+v.toPrecision(10));
    return ticks;
  }

  function fmt(v) {
    if (v === 0) return "0";
    var a = Math.abs(v);
    if (a >= 1e4 || a < 1e-3) return v.toExponential(0);
    return String(+v.toPrecision(3));
  }

  // series: [{y: Float64Array indexed by t, color, dash, label}]
  function plotPanel(ctx, box, cfg, C) {
    var padL = 44;
    var padB = 22;
    var padT = 30;
    var padR = 8;
    var x0 = box.x + padL;
    var y0 = box.y + padT;
    var w = box.w - padL - padR;
    var h = box.h - padT - padB;
    var T = cfg.T;
    var ylo = cfg.ymin;
    var yhi = cfg.ymax;
    function tf(v) {
      return cfg.ylog ? Math.log10(v) : v;
    }
    var flo = tf(ylo);
    var fhi = tf(yhi);
    function X(t) {
      return x0 + (t / T) * w;
    }
    function Y(v) {
      var f = tf(Math.max(v, cfg.ylog ? ylo : -Infinity));
      return y0 + h - ((f - flo) / (fhi - flo)) * h;
    }

    ctx.save();
    ctx.font = "11px " + FONT;
    ctx.textBaseline = "middle";

    // grid + y ticks
    var yt = [];
    if (cfg.ylog) {
      for (var e = Math.ceil(flo); e <= Math.floor(fhi); e++) yt.push(Math.pow(10, e));
    } else {
      yt = niceTicks(ylo, yhi, 4);
    }
    ctx.strokeStyle = C.border;
    ctx.lineWidth = 1;
    ctx.fillStyle = C.muted;
    ctx.textAlign = "right";
    yt.forEach(function (v) {
      var yy = Math.round(Y(v)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x0, yy);
      ctx.lineTo(x0 + w, yy);
      ctx.stroke();
      ctx.fillText(cfg.ylog ? "1e" + Math.round(Math.log10(v)) : fmt(v), x0 - 5, yy);
    });

    // x ticks
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    [0, T / 2, T].forEach(function (t) {
      ctx.fillText(String(t), X(t), y0 + h + 5);
    });

    // axes
    ctx.strokeStyle = C.muted;
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x0, y0 + h);
    ctx.lineTo(x0 + w, y0 + h);
    ctx.stroke();

    // title
    ctx.fillStyle = C.text;
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
    ctx.font = "600 12px " + FONT;
    ctx.fillText(cfg.title, box.x + 4, box.y + 14);

    // series
    ctx.save();
    ctx.beginPath();
    ctx.rect(x0, y0 - 2, w, h + 4);
    ctx.clip();
    cfg.series.forEach(function (s) {
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.width || 2;
      ctx.setLineDash(s.dash || []);
      ctx.beginPath();
      var start = s.from === undefined ? 1 : s.from;
      for (var t = start; t <= T; t++) {
        var px = X(t);
        var py = Y(s.y[t]);
        if (t === start) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    });
    ctx.setLineDash([]);
    if (cfg.hline !== undefined) {
      ctx.strokeStyle = C.green;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.moveTo(x0, Y(cfg.hline));
      ctx.lineTo(x0 + w, Y(cfg.hline));
      ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.restore();

    // marker
    if (cfg.marker !== undefined) {
      var mx = Math.round(X(cfg.marker)) + 0.5;
      ctx.strokeStyle = rgba(C.text, 0.35);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(mx, y0);
      ctx.lineTo(mx, y0 + h);
      ctx.stroke();
      cfg.series.forEach(function (s) {
        var v = s.y[cfg.marker];
        if (!isFinite(v)) return;
        ctx.fillStyle = s.color;
        ctx.beginPath();
        ctx.arc(mx, Y(v), 3.5, 0, 2 * Math.PI);
        ctx.fill();
      });
    }
    ctx.restore();
  }

  function drawGray(ctx, makeCanvas, data, n, x, y, size) {
    var off = makeCanvas(n, n);
    var octx = off.getContext("2d");
    var im = octx.createImageData(n, n);
    for (var i = 0; i < n * n; i++) {
      var v = Math.max(-1, Math.min(1, data[i]));
      var g = Math.round(((v + 1) / 2) * 255);
      im.data[4 * i] = g;
      im.data[4 * i + 1] = g;
      im.data[4 * i + 2] = g;
      im.data[4 * i + 3] = 255;
    }
    octx.putImageData(im, 0, 0);
    ctx.save();
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, x, y, size, size);
    ctx.restore();
  }

  function noised(img, eps, abar) {
    var out = new Float64Array(img.length);
    var a = Math.sqrt(abar);
    var b = Math.sqrt(1 - abar);
    for (var i = 0; i < img.length; i++) out[i] = a * img[i] + b * eps[i];
    return out;
  }

  // ---------------------------------------------------------------------------
  // Figures (pure: take ctx, size, state, colours)
  // ---------------------------------------------------------------------------

  var N_IMG = 32;
  var IMG = smiley(N_IMG);
  var EPS_IMG = (function () {
    var r = rng(7);
    var e = new Float64Array(N_IMG * N_IMG);
    for (var i = 0; i < e.length; i++) e[i] = r.normal();
    return e;
  })();

  var LIN = linearSchedule(1000, 1e-4, 0.02);
  var COS = cosineSchedule(1000);

  function drawThumb(ctx, makeCanvas, abar, size) {
    drawGray(ctx, makeCanvas, noised(IMG, EPS_IMG, abar), N_IMG, 0, 0, size);
  }

  function drawSchedule(ctx, W, H, state, C) {
    var t = state.t;
    var cols = W >= 720 ? 4 : 2;
    var rows = 4 / cols;
    var pw = W / cols;
    var ph = H / rows;
    var panels = [
      {
        title: "β_t",
        ymin: 0,
        ymax: 0.03,
        series: [
          { y: LIN.beta, color: C.accent },
          { y: COS.beta, color: C.accent2, dash: [6, 4] },
        ],
      },
      {
        title: "√ᾱ_t  与  √(1−ᾱ_t)",
        ymin: 0,
        ymax: 1,
        series: [
          { y: LIN.sqrtAbar, color: C.accent },
          { y: COS.sqrtAbar, color: C.accent2, dash: [6, 4] },
          { y: LIN.sqrt1mAbar, color: C.accent, width: 1.2 },
          { y: COS.sqrt1mAbar, color: C.accent2, dash: [6, 4], width: 1.2 },
        ],
      },
      {
        title: "log SNR(t)",
        ymin: -12,
        ymax: 10,
        series: [
          { y: LIN.logsnr, color: C.accent },
          { y: COS.logsnr, color: C.accent2, dash: [6, 4] },
        ],
      },
      {
        title: "L_vlb 相对权重 λ_t",
        ylog: true,
        ymin: 0.1,
        ymax: 100,
        hline: 1,
        series: [{ y: LIN.weight, color: C.accent }],
      },
    ];
    panels.forEach(function (p, i) {
      var cx = (i % cols) * pw;
      var cy = Math.floor(i / cols) * ph;
      p.T = 1000;
      p.marker = t;
      plotPanel(ctx, { x: cx, y: cy, w: pw - 6, h: ph - 4 }, p, C);
    });
  }

  function drawPosterior(ctx, W, H, state, C) {
    var S = state.S;
    var t = Math.max(2, Math.min(S.T, state.t));
    var x0 = state.x0;
    var xt = state.xt;
    var at = S.alpha[t];
    var bt = S.beta[t];
    var abPrev = S.abar[t - 1];
    var ab = S.abar[t];
    // two "estimates" of x_{t-1}
    var mLik = xt / Math.sqrt(at);
    var vLik = bt / at;
    var mPri = Math.sqrt(abPrev) * x0;
    var vPri = 1 - abPrev;
    var vPost = ((1 - abPrev) / (1 - ab)) * bt;
    var mPost = (Math.sqrt(abPrev) * bt / (1 - ab)) * x0 + (Math.sqrt(at) * (1 - abPrev) / (1 - ab)) * xt;

    var padL = 12;
    var padR = 12;
    var padT = 12;
    var padB = 30;
    var xmin = -3.5;
    var xmax = 3.5;
    var pw = W - padL - padR;
    var ph = H - padT - padB;
    function X(v) {
      return padL + ((v - xmin) / (xmax - xmin)) * pw;
    }
    function Y(v) {
      return padT + ph - v * ph * 0.92;
    }

    ctx.save();
    ctx.font = "11px " + FONT;
    // axis
    ctx.strokeStyle = C.muted;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, padT + ph + 0.5);
    ctx.lineTo(padL + pw, padT + ph + 0.5);
    ctx.stroke();
    ctx.fillStyle = C.muted;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (var v = -3; v <= 3; v++) {
      ctx.fillText(String(v), X(v), padT + ph + 5);
    }
    ctx.textAlign = "right";
    ctx.fillText("x_{t−1}", padL + pw, padT + ph + 17);

    function curve(m, va, color, dash, fill) {
      var sd = Math.sqrt(va);
      ctx.beginPath();
      var n = 600;
      for (var i = 0; i <= n; i++) {
        var xv = xmin + ((xmax - xmin) * i) / n;
        var z = (xv - m) / sd;
        var yv = Math.exp(-0.5 * z * z);
        if (i === 0) ctx.moveTo(X(xv), Y(yv));
        else ctx.lineTo(X(xv), Y(yv));
      }
      if (fill) {
        ctx.lineTo(X(xmax), Y(0));
        ctx.lineTo(X(xmin), Y(0));
        ctx.closePath();
        ctx.fillStyle = rgba(color, 0.18);
        ctx.fill();
        ctx.beginPath();
        for (i = 0; i <= n; i++) {
          xv = xmin + ((xmax - xmin) * i) / n;
          z = (xv - m) / sd;
          yv = Math.exp(-0.5 * z * z);
          if (i === 0) ctx.moveTo(X(xv), Y(yv));
          else ctx.lineTo(X(xv), Y(yv));
        }
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = fill ? 2.2 : 1.8;
      ctx.setLineDash(dash || []);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    curve(mPri, vPri, C.green, [6, 4]);
    curve(mLik, vLik, C.accent2, [3, 3]);
    curve(mPost, vPost, C.accent, null, true);

    // markers on the axis
    function tick(m, color) {
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.moveTo(X(m), padT + ph - 7);
      ctx.lineTo(X(m) - 5, padT + ph + 1);
      ctx.lineTo(X(m) + 5, padT + ph + 1);
      ctx.closePath();
      ctx.fill();
    }
    tick(mPri, C.green);
    tick(mLik, C.accent2);
    tick(mPost, C.accent);

    // legend
    var legend = [
      [C.green, [6, 4], "来自 x₀：N(√ᾱ_{t−1}x₀, 1−ᾱ_{t−1})"],
      [C.accent2, [3, 3], "来自 x_t：N(x_t/√α_t, β_t/α_t)"],
      [C.accent, [], "后验 q(x_{t−1}|x_t,x₀)"],
    ];
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    legend.forEach(function (l, i) {
      var ly = padT + 8 + i * 16;
      ctx.strokeStyle = l[0];
      ctx.lineWidth = 2;
      ctx.setLineDash(l[1]);
      ctx.beginPath();
      ctx.moveTo(padL + 4, ly);
      ctx.lineTo(padL + 26, ly);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = C.text;
      ctx.fillText(l[2], padL + 32, ly);
    });
    ctx.restore();

    return {
      t: t,
      beta: bt,
      betaTilde: vPost,
      muTilde: mPost,
      cx0: (Math.sqrt(abPrev) * bt) / (1 - ab),
      cxt: (Math.sqrt(at) * (1 - abPrev)) / (1 - ab),
      wLik: 1 / vLik / (1 / vLik + 1 / vPri),
    };
  }

  // cached heat map, recomputed only when size changes
  var heatCache = { key: "", grid: null, cols: 0, rows: 0 };

  function heatGrid(S, cols, rows, xmin, xmax) {
    var key = cols + "x" + rows;
    if (heatCache.key === key) return heatCache;
    var grid = new Float64Array(cols * rows);
    for (var c = 0; c < cols; c++) {
      var t = Math.round((c / (cols - 1)) * S.T);
      var p = mixParams(S.abar[t]);
      var mx = 0;
      var col = new Float64Array(rows);
      for (var r = 0; r < rows; r++) {
        var xv = xmax - ((r + 0.5) / rows) * (xmax - xmin);
        col[r] = mixDensity(xv, p);
        if (col[r] > mx) mx = col[r];
      }
      for (r = 0; r < rows; r++) grid[r * cols + c] = Math.pow(col[r] / mx, 0.6);
    }
    heatCache = { key: key, grid: grid, cols: cols, rows: rows };
    return heatCache;
  }

  function drawToy(ctx, W, H, state, C, makeCanvas) {
    var S = LIN;
    var T = S.T;
    var t = state.t;
    var sideW = Math.max(110, Math.round(W * 0.22));
    var gap = 14;
    var padL = 34;
    var padT = 22;
    var padB = 24;
    var mainW = W - sideW - gap - padL;
    var ph = H - padT - padB;
    var xmin = -4;
    var xmax = 4;
    function X(tt) {
      return padL + (tt / T) * mainW;
    }
    function Y(v) {
      return padT + ((xmax - v) / (xmax - xmin)) * ph;
    }

    ctx.save();
    ctx.font = "11px " + FONT;

    // heat map of q_t(x)
    var cols = Math.max(2, Math.min(260, Math.round(mainW)));
    var rows = 140;
    var hc = heatGrid(S, cols, rows, xmin, xmax);
    var bg = parseColor(C.bg);
    var ac = parseColor(C.accent);
    var off = makeCanvas(cols, rows);
    var octx = off.getContext("2d");
    var im = octx.createImageData(cols, rows);
    for (var i = 0; i < cols * rows; i++) {
      var a = hc.grid[i] * 0.85;
      im.data[4 * i] = Math.round(bg[0] + (ac[0] - bg[0]) * a);
      im.data[4 * i + 1] = Math.round(bg[1] + (ac[1] - bg[1]) * a);
      im.data[4 * i + 2] = Math.round(bg[2] + (ac[2] - bg[2]) * a);
      im.data[4 * i + 3] = 255;
    }
    octx.putImageData(im, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(off, padL, padT, mainW, ph);

    function path(p, color, width) {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.beginPath();
      for (var tt = 0; tt <= T; tt += 4) {
        var yy = Y(Math.max(xmin, Math.min(xmax, p[tt])));
        if (tt === 0) ctx.moveTo(X(tt), yy);
        else ctx.lineTo(X(tt), yy);
      }
      ctx.stroke();
    }
    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, mainW, ph);
    ctx.clip();
    if (state.showForward) {
      state.fwd.forEach(function (p) {
        path(p, rgba(C.text, 0.35), 0.8);
      });
    }
    if (state.showReverse) {
      state.rev.slice(0, 16).forEach(function (p) {
        path(p, rgba(C.accent2, 0.85), 1.1);
      });
    }
    ctx.restore();

    // axes
    ctx.strokeStyle = C.muted;
    ctx.lineWidth = 1;
    ctx.strokeRect(padL + 0.5, padT + 0.5, mainW - 1, ph - 1);
    ctx.fillStyle = C.muted;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    [-4, -2, 0, 2, 4].forEach(function (v) {
      ctx.fillText(String(v), padL - 5, Y(v));
    });
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    [0, T / 2, T].forEach(function (tt) {
      ctx.fillText("t=" + tt, X(tt), padT + ph + 5);
    });
    ctx.textBaseline = "alphabetic";
    ctx.textAlign = "left";
    ctx.fillStyle = C.text;
    ctx.fillText("← 数据 q(x₀)", padL + 4, padT - 7);
    ctx.textAlign = "right";
    ctx.fillText("≈ N(0,1) →", padL + mainW - 4, padT - 7);

    // marker
    var mx = Math.round(X(t)) + 0.5;
    ctx.strokeStyle = C.text;
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(mx, padT);
    ctx.lineTo(mx, padT + ph);
    ctx.stroke();
    ctx.setLineDash([]);

    // side panel: q_t(x) and histogram of reverse samples at t
    var sx = padL + mainW + gap;
    var p = mixParams(S.abar[t]);
    var n = 200;
    var dens = [];
    var dmax = 0;
    for (i = 0; i <= n; i++) {
      var xv = xmax - (i / n) * (xmax - xmin);
      dens.push(mixDensity(xv, p));
      dmax = Math.max(dmax, dens[i]);
    }
    var bins = 40;
    var hist = new Float64Array(bins);
    var binW = (xmax - xmin) / bins;
    state.rev.forEach(function (pth) {
      var b = Math.floor((xmax - pth[t]) / binW);
      if (b >= 0 && b < bins) hist[b] += 1;
    });
    var hnorm = state.rev.length * binW; // -> density
    var scale = (sideW - 8) / (dmax * 1.05);
    ctx.fillStyle = rgba(C.accent2, 0.35);
    for (var b = 0; b < bins; b++) {
      var hh = (hist[b] / hnorm) * scale;
      ctx.fillRect(sx, padT + (b / bins) * ph, Math.min(hh, sideW), ph / bins - 0.5);
    }
    ctx.strokeStyle = C.accent;
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (i = 0; i <= n; i++) {
      var yy = padT + (i / n) * ph;
      var xx = sx + dens[i] * scale;
      if (i === 0) ctx.moveTo(xx, yy);
      else ctx.lineTo(xx, yy);
    }
    ctx.stroke();
    ctx.strokeStyle = C.muted;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(sx + 0.5, padT);
    ctx.lineTo(sx + 0.5, padT + ph);
    ctx.stroke();
    ctx.fillStyle = C.text;
    ctx.textAlign = "left";
    ctx.fillText("q_t(x) @ t=" + t, sx, padT - 7);
    ctx.restore();
  }

  // ---------------------------------------------------------------------------
  // DOM wiring
  // ---------------------------------------------------------------------------

  var api = {
    linearSchedule: linearSchedule,
    cosineSchedule: cosineSchedule,
    forwardPaths: forwardPaths,
    reversePaths: reversePaths,
    drawSchedule: drawSchedule,
    drawPosterior: drawPosterior,
    drawToy: drawToy,
    drawThumb: drawThumb,
    LIN: LIN,
    COS: COS,
    mixParams: mixParams,
    mixDensity: mixDensity,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
    return;
  }

  var doc = root.document;

  function makeCanvas(w, h) {
    var c = doc.createElement("canvas");
    c.width = w;
    c.height = h;
    return c;
  }

  function colors() {
    var cs = root.getComputedStyle(doc.documentElement);
    function v(name, fb) {
      var s = cs.getPropertyValue(name).trim();
      return s || fb;
    }
    return {
      text: v("--tech-text", "#0f172a"),
      muted: v("--tech-muted", "#526079"),
      border: v("--tech-border", "rgba(15,23,42,0.1)"),
      bg: v("--tech-bg", "#f5f8fc"),
      accent: v("--tech-accent", "#0891b2"),
      accent2: v("--tech-accent-2", "#7c3aed"),
      green: v("--tech-green", "#059669"),
    };
  }

  function fit(canvas, cssH) {
    var w = Math.max(240, canvas.parentElement.clientWidth);
    var dpr = root.devicePixelRatio || 1;
    canvas.style.width = w + "px";
    canvas.style.height = cssH + "px";
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(cssH * dpr);
    var ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, cssH);
    return { ctx: ctx, w: w };
  }

  function $(id) {
    return doc.getElementById(id);
  }

  function setText(id, s) {
    var el = $(id);
    if (el) el.textContent = s;
  }

  var redraws = [];

  // Fig. 1: thumbnails along the Markov chain
  function initChain() {
    var nodes = doc.querySelectorAll("[data-ddpm-thumb]");
    if (!nodes.length) return;
    function draw() {
      nodes.forEach(function (c) {
        var t = parseInt(c.getAttribute("data-ddpm-thumb"), 10);
        var size = 72;
        var dpr = root.devicePixelRatio || 1;
        c.width = size * dpr;
        c.height = size * dpr;
        c.style.width = size + "px";
        c.style.height = size + "px";
        var ctx = c.getContext("2d");
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        drawThumb(ctx, makeCanvas, LIN.abar[t], size);
      });
    }
    draw();
  }

  // Fig. 2: schedules
  function initSchedule() {
    var canvas = $("ddpm-schedule-canvas");
    if (!canvas) return;
    var slider = $("ddpm-schedule-t");
    var thumbL = $("ddpm-schedule-img-lin");
    var thumbC = $("ddpm-schedule-img-cos");
    function draw() {
      var t = parseInt(slider.value, 10);
      var w = canvas.parentElement.clientWidth;
      var H = w >= 720 ? 210 : 400;
      var f = fit(canvas, H);
      drawSchedule(f.ctx, f.w, H, { t: t }, colors());
      [
        [thumbL, LIN],
        [thumbC, COS],
      ].forEach(function (pair) {
        var c = pair[0];
        var size = 96;
        var dpr = root.devicePixelRatio || 1;
        c.width = size * dpr;
        c.height = size * dpr;
        c.style.width = size + "px";
        c.style.height = size + "px";
        var ctx = c.getContext("2d");
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        drawThumb(ctx, makeCanvas, pair[1].abar[t], size);
      });
      setText("ddpm-schedule-tval", t);
      setText("ddpm-lin-abar", LIN.abar[t].toPrecision(3));
      setText("ddpm-cos-abar", COS.abar[t].toPrecision(3));
      setText("ddpm-lin-snr", LIN.logsnr[t].toFixed(2));
      setText("ddpm-cos-snr", COS.logsnr[t].toFixed(2));
      setText("ddpm-lin-beta", LIN.beta[t].toPrecision(3));
      setText("ddpm-cos-beta", COS.beta[t].toPrecision(3));
    }
    slider.addEventListener("input", draw);
    redraws.push(draw);
    draw();
  }

  // Fig. 3: posterior as a product of Gaussians
  function initPosterior() {
    var canvas = $("ddpm-post-canvas");
    if (!canvas) return;
    var sT = $("ddpm-post-t");
    var sX0 = $("ddpm-post-x0");
    var sXt = $("ddpm-post-xt");
    var sSched = $("ddpm-post-sched");
    var coarse = linearSchedule(20, 0.02, 0.4);
    function sched() {
      return sSched.value === "coarse" ? coarse : LIN;
    }
    function draw() {
      var S = sched();
      sT.max = S.T;
      if (parseInt(sT.value, 10) > S.T) sT.value = S.T;
      var f = fit(canvas, 230);
      var r = drawPosterior(
        f.ctx,
        f.w,
        230,
        { S: S, t: parseInt(sT.value, 10), x0: parseFloat(sX0.value), xt: parseFloat(sXt.value) },
        colors(),
      );
      setText("ddpm-post-tval", r.t + " / " + S.T);
      setText("ddpm-post-x0val", parseFloat(sX0.value).toFixed(2));
      setText("ddpm-post-xtval", parseFloat(sXt.value).toFixed(2));
      setText("ddpm-post-beta", r.beta.toPrecision(3));
      setText("ddpm-post-btilde", r.betaTilde.toPrecision(3));
      setText("ddpm-post-cx0", r.cx0.toPrecision(3));
      setText("ddpm-post-cxt", r.cxt.toPrecision(3));
      setText("ddpm-post-mu", r.muTilde.toFixed(3));
      setText("ddpm-post-wlik", (100 * r.wLik).toFixed(1) + "%");
    }
    [sT, sX0, sXt].forEach(function (el) {
      el.addEventListener("input", draw);
    });
    sSched.addEventListener("change", function () {
      sT.max = sched().T;
      sT.value = sSched.value === "coarse" ? 10 : 500;
      draw();
    });
    redraws.push(draw);
    draw();
  }

  // Fig. 4: 1-D toy diffusion with the ideal denoiser
  function initToy() {
    var canvas = $("ddpm-toy-canvas");
    if (!canvas) return;
    var slider = $("ddpm-toy-t");
    var cbF = $("ddpm-toy-fwd");
    var cbR = $("ddpm-toy-rev");
    var btn = $("ddpm-toy-resample");
    var seed = 1;
    var state = { t: 0, showForward: true, showReverse: true, fwd: null, rev: null };
    function sample() {
      state.fwd = forwardPaths(LIN, 16, 100 + seed);
      state.rev = reversePaths(LIN, 600, 200 + seed);
    }
    function draw() {
      state.t = parseInt(slider.value, 10);
      state.showForward = cbF.checked;
      state.showReverse = cbR.checked;
      var f = fit(canvas, 320);
      drawToy(f.ctx, f.w, 320, state, colors(), makeCanvas);
      setText("ddpm-toy-tval", state.t);
      setText("ddpm-toy-abar", LIN.abar[state.t].toPrecision(3));
    }
    slider.addEventListener("input", draw);
    cbF.addEventListener("change", draw);
    cbR.addEventListener("change", draw);
    btn.addEventListener("click", function () {
      seed += 1;
      sample();
      draw();
    });
    sample();
    redraws.push(draw);
    draw();
  }

  function init() {
    initChain();
    initSchedule();
    initPosterior();
    initToy();
    var timer = null;
    root.addEventListener("resize", function () {
      clearTimeout(timer);
      timer = setTimeout(function () {
        redraws.forEach(function (f) {
          f();
        });
      }, 120);
    });
    new MutationObserver(function () {
      redraws.forEach(function (f) {
        f();
      });
    }).observe(doc.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  }

  if (doc.readyState === "loading") doc.addEventListener("DOMContentLoaded", init);
  else init();
})(typeof window !== "undefined" ? window : this);
