/* Part V widgets (training and decoding): corpusBars, shortlist, liveTrain, nllCurve, initDemo, uniformStart, adadeltaValley, adadeltaRace,
   clipDemo, sortBatches, beamViz. */
(function () {
  'use strict';
  const Book = window.Book, W = Book.widgets, el = Book.el, U = window.BU, C = U.C;

  // Ch. 34: the WMT'14 corpora (paper numbers, §4.1)
  W.corpusBars = function (host) {
    Book.head(host, 'The training data, in millions of words', 'The English–French parallel corpora of WMT’14 listed in §4.1, their total, and what was kept after data selection. Moses, the comparison system, also uses a separate 418M-word monolingual corpus (§5.1).');
    const ch = el('div', null, host), out = U.out(host);
    U.hbars(ch, [{ label: 'Europarl', value: 61, note: '61M' }, { label: 'news commentary', value: 5.5, note: '5.5M' }, { label: 'UN', value: 421, note: '421M' }, { label: 'crawled corpus 1', value: 90, note: '90M' }, { label: 'crawled corpus 2', value: 272.5, note: '272.5M' }, { label: 'total', value: 850, note: '850M', color: C.grey, bold: true }, { label: 'after data selection', value: 348, note: '348M', color: C.teal, bold: true }, { label: 'Moses’ extra monolingual', value: 418, note: '418M (not used by RNNsearch)', color: C.orange }], { labelW: 190, width: 660, max: 1100 });
    out.innerHTML = 'Data selection kept ' + U.f(100 * 348 / 850, 0) + '% of the words (348 of 850 million), using the method of Axelrod et al. (2011). Dev set: news-test-2012 + news-test-2013. Test set: news-test-2014, 3003 sentences (all §4.1).';
  };

  // Ch. 34: why a 30,000-word shortlist leaves [UNK]s (Zipf's law model; not the paper's data)
  W.shortlist = function (host) {
    Book.head(host, 'How many sentences contain an unknown word?', 'A model of word frequencies, not the paper’s data: the k-th most common word is used in proportion to 1/k (Zipf’s law) over a vocabulary of V words. Keeping the top K words covers most running text, yet a long sentence still often contains at least one [UNK].');
    let V = 500000, K = 30000;
    const ctr = el('div', { class: 'controls' }, host);
    Book.slider(ctr, 'shortlist K', 1000, 100000, 1000, K, function (v) { K = v; draw(); }, function (v) { return U.int(v); });
    Book.slider(ctr, 'total vocabulary V', 50000, 2000000, 50000, V, function (v) { V = v; draw(); }, function (v) { return U.int(v); });
    const ch = el('div', null, host), out = U.out(host);
    const H = function (n) { return Math.log(n) + 0.5772156649 + 1 / (2 * n); };
    function draw() {
      const cov = H(K) / H(V), pts = []; for (let L = 1; L <= 60; L++) pts.push([L, Math.pow(cov, L)]);
      U.lines(ch, [{ name: 'share of sentences with no [UNK] (model)', color: C.teal, points: pts, marker: 'none' }], { ymin: 0, ymax: 1, xticks: [1, 10, 20, 30, 40, 50, 60], xlabel: 'sentence length (words)', height: 210 });
      out.innerHTML = 'Top ' + U.int(K) + ' words cover ' + U.f(100 * cov, 1) + '% of running words in this model; a 30-word sentence is [UNK]-free with probability ' + U.f(100 * Math.pow(cov, 30), 0) + '%. The paper evaluates both on all sentences and on those with no unknown word (Table 1).';
    }
    draw();
  };

  // Ch. 35: train a toy RNNsearch live and watch the alignment form
  W.liveTrain = function (host) {
    Book.head(host, 'Train a toy RNNsearch here, now', 'A fresh toy model (31,109 numbers) learns from random toy sentences of 4–10 words, in your browser. Every half-second the alignment it produces for a fixed test sentence is redrawn. It starts uniform; within a few thousand sentences a diagonal appears, then the adjective reversal.');
    const ctr = el('div', { class: 'controls' }, host);
    let model = null, run = null, stream = null, log = [], mode = 'search';
    const probe = BA.split(BA.EX.area), probeFr = TOY.translate(probe).fr;
    Book.select(ctr, 'model', [{ value: 'search', label: 'RNNsearch' }, { value: 'encdec', label: 'RNNencdec' }], mode, function (v) { mode = v; reset(); });
    const go = Book.button(ctr, '▶ Train', function () { if (run) stop(); else start(); });
    Book.button(ctr, 'Reset', reset);
    const g = el('div', { class: 'grid2' }, host), a = el('div', null, g), b = el('div', null, g), out = U.out(host);
    function reset() { stop(); model = BA.fresh(mode, 3); stream = TOY.stream(42, 4, 10); log = []; draw(); }
    function stop() { if (run) run.stop(); run = null; go.textContent = '▶ Train'; }
    function start() { go.textContent = '❚❚ Pause'; let acc = 0, k = 0; run = U.run(function () { const bt = []; for (let q = 0; q < 8; q++) bt.push(stream()); const r = model.train(bt, { opt: 'adam', lr: 0.01 }); acc += r.perWord; k++; if (k === 10) { log.push([model.seen, acc / k]); acc = 0; k = 0; } return model.seen < 40000 && document.body.contains(host); }, draw, stop); }
    function draw() {
      const r = model.translate(TOY.src.enc(probe), 1, { keep: true }), fr = TOY.tgt.dec(r.ids).concat(['<end>']);
      const A = mode === 'search' ? r.A.map(function (q) { return Array.from(q); }) : null;
      a.innerHTML = '';
      if (A) U.heatmap(a, A, probe, fr, { cell: 22, maxw: 330 }); else el('div', { class: 'note', html: 'RNNencdec has no alignment to draw: every word sees the same c.' }, a);
      U.lines(b, [{ name: 'training loss per word (toy)', color: C.purple, points: log.length ? log : [[0, 4.2]], marker: 'none' }], { ymin: 0, ymax: 4.5, xlabel: 'sentences seen', xticks: [0, 10000, 20000, 30000, 40000], xmin: 0, xmax: Math.max(4000, model.seen), xfmt: function (v) { return v / 1000 + 'k'; }, height: 200 });
      const ok = TOY.tgt.dec(r.ids).join(' ') === probeFr.join(' ');
      out.innerHTML = U.int(model.seen) + ' sentences seen. Output: <b>' + U.esc(TOY.tgt.dec(r.ids).join(' ') || '(nothing)') + '</b> ' + (ok ? '✓' : '') + '<br>Target: ' + U.esc(probeFr.join(' ')) + '. The test sentence is never trained on as such (training sentences are random). Trained with Adam (see the Adadelta chapter for why), batches of 8, clip 1 (toy).';
    }
    reset();
  };

  // Ch. 35: the stored toys' training curves (NLL)
  W.nllCurve = function (host) {
    Book.head(host, 'Negative log-likelihood during training (toy)', 'The four stored toy models (compared in Part VI), trained for 90,000 sentences each in batches of 16. Lower is better. “dev” is a fixed set of 200 sentences in each model’s training length range that it never trains on.');
    let which = 'dev';
    const ctr = el('div', { class: 'controls' }, host);
    Book.select(ctr, 'curve', [{ value: 'dev', label: 'dev NLL per sentence' }, { value: 'train', label: 'training NLL per sentence' }], which, function (v) { which = v; draw(); });
    const ch = el('div', null, host), out = U.out(host);
    const M = [['encdec12', 'toy RNNencdec-12', C.purple, '5 4'], ['search12', 'toy RNNsearch-12', C.teal, '5 4'], ['encdec20', 'toy RNNencdec-20', C.purple, ''], ['search20', 'toy RNNsearch-20', C.teal, '']];
    function draw() {
      U.logLines(ch, M.map(function (m) { return { name: m[1], color: m[2], dash: m[3], marker: 'none', points: BA_R.models[m[0]].curve.map(function (c) { return [c.seen, Math.max(1e-3, c[which])]; }) }; }), { ymin: 1e-3, ymax: 100, xticks: [0, 30000, 60000, 90000], xfmt: function (v) { return v / 1000 + 'k'; }, xlabel: 'sentences seen', height: 230 });
      out.innerHTML = 'Final dev NLL per sentence: ' + M.map(function (m) { const c = BA_R.models[m[0]].curve; return m[1] + ' ' + U.f(c[c.length - 1].dev, 3); }).join('; ') + '. The paper’s Table 2 reports the same quantity for its models (Chapter 44).';
    }
    draw();
  };

  // Ch. 36: orthogonal vs Gaussian recurrent matrices
  W.initDemo = function (host) {
    Book.head(host, 'Why orthogonal recurrent weights?', 'Multiply a vector by the same 32 × 32 matrix 60 times, as a recurrent network does with U when its gates are open. An orthogonal matrix keeps the length exactly; random Gaussian matrices shrink or blow it up depending on their scale.');
    let sd = 0.15;
    const ctr = el('div', { class: 'controls' }, host);
    Book.slider(ctr, 'Gaussian standard deviation', 0.01, 0.4, 0.01, sd, function (v) { sd = v; draw(); }, function (v) { return v.toFixed(2); });
    const ch = el('div', null, host), out = U.out(host);
    const n = 32, r = ATT.rng(2), Q = ATT.orthogonal(n, r), G0 = []; for (let i = 0; i < n; i++) { const row = []; for (let j = 0; j < n; j++) row.push(r.normal()); G0.push(row); }
    const x0 = []; for (let i = 0; i < n; i++) x0.push(r.normal()); const nx = Math.sqrt(x0.reduce(function (a, v) { return a + v * v; }, 0));
    function run(M) { let x = x0.map(function (v) { return v / nx; }); const pts = [[0, 1]]; for (let t = 1; t <= 60; t++) { x = M.map(function (row) { let s = 0; for (let j = 0; j < n; j++) s += row[j] * x[j]; return s; }); pts.push([t, Math.max(1e-30, Math.sqrt(x.reduce(function (a, v) { return a + v * v; }, 0)))]); } return pts; }
    function draw() {
      const G = G0.map(function (row) { return row.map(function (v) { return v * sd; }); });
      const pq = run(Q), pg = run(G);
      U.logLines(ch, [{ name: 'orthogonal U', color: C.teal, points: pq, marker: 'none' }, { name: 'Gaussian U, sd ' + sd.toFixed(2), color: C.red, points: pg, marker: 'none' }], { ymin: 1e-20, ymax: 1e20, xticks: [0, 20, 40, 60], xlabel: 'steps', height: 220 });
      out.innerHTML = 'After 60 steps the length is ' + pq[60][1].toFixed(3) + ' (orthogonal) and ' + pg[60][1].toExponential(1) + ' (Gaussian). A Gaussian matrix keeps length on average only at sd ≈ 1/√32 ≈ 0.18, and even then individual directions grow or shrink. The paper’s non-recurrent weights use sd 0.01 (App. B.1).';
    }
    draw();
  };

  // Ch. 36: v_a = 0 means uniform attention at the start
  W.uniformStart = function (host) {
    Book.head(host, 'Attention starts out uniform', 'A brand-new toy RNNsearch with the paper’s initialisation (App. B.1): v<sub>a</sub> = 0, W<sub>a</sub>, U<sub>a</sub> ~ N(0, 0.001²), other weights N(0, 0.01²), recurrent weights orthogonal. With v<sub>a</sub> = 0 every energy is 0, so every row of α is exactly 1/T<sub>x</sub>.');
    const ctr = el('div', { class: 'controls' }, host); let steps = 0;
    const box = el('div', null, host), out = U.out(host);
    let m = BA.fresh('search', 5, { init: { w: 0.01, a: 0.001 } }); const st = TOY.stream(7, 4, 8);
    Book.button(ctr, 'Take 20 training steps (Adam)', function () { for (let k = 0; k < 20; k++) { const b = []; for (let q = 0; q < 8; q++) b.push(st()); m.train(b, { opt: 'adam', lr: 0.01 }); } steps += 20; draw(); });
    Book.button(ctr, 'New model', function () { m = BA.fresh('search', 5 + steps, { init: { w: 0.01, a: 0.001 } }); steps = 0; draw(); });
    function draw() {
      const en = BA.split(BA.EX.man), fr = TOY.translate(en).fr, A = m.align(TOY.src.enc(en), TOY.tgt.enc(fr).concat([0])).map(function (q) { return Array.from(q); });
      box.innerHTML = ''; U.heatmap(box, A.map(function (r) { return r.map(function (v) { return Math.min(1, v * 3); }); }), en, fr.concat(['<end>']), { gray: false, cell: 30, maxw: 380 });
      let mx = 0, mn = 1; A.forEach(function (r) { r.forEach(function (v) { mx = Math.max(mx, v); mn = Math.min(mn, v); }); });
      out.innerHTML = steps + ' training steps. α ranges from ' + U.f(mn, 4) + ' to ' + U.f(mx, 4) + ' (1/T<sub>x</sub> = ' + U.f(1 / en.length, 4) + '; colours ×3 so small differences show). As soon as v<sub>a</sub> moves away from 0, the rows start to differ (toy). GroundHog initialises <code>D_pe</code> (v<sub>a</sub>) with zeros (encdec.py L285).';
    }
    draw();
  };

  // Ch. 37: Adadelta vs SGD on a stretched valley
  W.adadeltaValley = function (host) {
    Book.head(host, 'Adadelta picks a step size for every weight', 'Minimise f(w₁, w₂) = 0.5·(20 w₁² + 0.2 w₂²), a valley that is 100 times steeper in one direction. Plain gradient descent must use a small rate or it bounces; Adadelta (ρ = 0.95, ε = 10⁻⁶ as in App. B.2) scales each weight’s step by its own history.');
    let lr = 0.09, eps = -6;
    const ctr = el('div', { class: 'controls' }, host);
    Book.slider(ctr, 'SGD learning rate', 0.01, 0.11, 0.005, lr, function (v) { lr = v; draw(); }, function (v) { return v.toFixed(3); });
    Book.slider(ctr, 'Adadelta log₁₀ ε', -8, -2, 1, eps, function (v) { eps = v; draw(); }, function (v) { return '10^' + v; });
    const g = el('div', { class: 'grid2' }, host), a = el('div', null, g), b = el('div', null, g), out = U.out(host);
    const grad = function (w) { return [20 * w[0], 0.2 * w[1]]; }, f = function (w) { return 0.5 * (20 * w[0] * w[0] + 0.2 * w[1] * w[1]); };
    function draw() {
      const N = 300, s = [[1, 4]], d = [[1, 4]]; let w = [1, 4], v = [1, 4]; const g2 = [0, 0], x2 = [0, 0], E = Math.pow(10, eps);
      const fs = [], fd = [];
      for (let t = 0; t < N; t++) {
        const gg = grad(w); w = [w[0] - lr * gg[0], w[1] - lr * gg[1]]; s.push(w);
        const gv = grad(v); const st = [0, 1].map(function (k) { g2[k] = 0.95 * g2[k] + 0.05 * gv[k] * gv[k]; const dx = -Math.sqrt(x2[k] + E) / Math.sqrt(g2[k] + E) * gv[k]; x2[k] = 0.95 * x2[k] + 0.05 * dx * dx; return dx; }); v = [v[0] + st[0], v[1] + st[1]]; d.push(v);
        fs.push([t + 1, Math.max(1e-12, f(w))]); fd.push([t + 1, Math.max(1e-12, f(v))]);
      }
      a.innerHTML = ''; const svg = U.svg(a, 260, 260, 260), X = function (q) { return 130 + q * 100; }, Y = function (q) { return 130 - q * 28; };
      [0.2, 0.6, 1.4, 3].forEach(function (lv) { Book.svg('ellipse', { cx: 130, cy: 130, rx: Math.sqrt(2 * lv / 20) * 100, ry: Math.sqrt(2 * lv / 0.2) * 28, fill: 'none', stroke: 'var(--line)' }, svg); });
      Book.svg('polyline', { points: s.slice(0, 80).map(function (p) { return X(Math.max(-1.25, Math.min(1.25, p[0]))) + ',' + Y(p[1]); }).join(' '), fill: 'none', stroke: C.red, 'stroke-width': 1.3 }, svg);
      Book.svg('polyline', { points: d.slice(0, 300).map(function (p) { return X(Math.max(-1.25, Math.min(1.25, p[0]))) + ',' + Y(p[1]); }).join(' '), fill: 'none', stroke: C.teal, 'stroke-width': 1.8 }, svg);
      U.logLines(b, [{ name: 'SGD', color: C.red, points: fs, marker: 'none' }, { name: 'Adadelta', color: C.teal, points: fd, marker: 'none' }], { ymin: 1e-12, ymax: 1e3, xticks: [0, 100, 200, 300], xlabel: 'step', height: 230 });
      out.innerHTML = 'After 300 steps: SGD f = ' + fs[N - 1][1].toExponential(1) + ', Adadelta f = ' + fd[N - 1][1].toExponential(1) + '. Adadelta needs no learning rate, but ε sets how small its first steps are: √ε / √(E[g²] + ε).';
    }
    draw();
  };

  // Ch. 37: Adadelta vs Adam on the toy (stored race)
  W.adadeltaRace = function (host) {
    Book.head(host, 'Adadelta and Adam on the toy translator', 'The same toy RNNsearch (trained on up to 12 words, batches of 16, clip 1) trained twice from the same start: once with the paper’s Adadelta (ρ = 0.95, ε = 10⁻⁶), once with Adam (rate 0.01). Dev NLL per sentence, log scale.');
    const ch = el('div', null, host), out = U.out(host);
    const ad = BA_R.race.adadelta, am = BA_R.race.adam;
    U.logLines(ch, [{ name: 'Adadelta (paper’s settings)', color: C.orange, points: ad.map(function (c) { return [c.seen, Math.max(1e-3, c.dev)]; }), marker: 'none' }, { name: 'Adam', color: C.teal, points: am.map(function (c) { return [c.seen, Math.max(1e-3, c.dev)]; }), marker: 'none' }], { ymin: 1e-3, ymax: 100, xticks: [0, 10000, 20000, 30000], xfmt: function (v) { return v / 1000 + 'k'; }, xlabel: 'sentences seen', height: 230 });
    out.innerHTML = 'After ' + U.int(ad[ad.length - 1].seen) + ' sentences: Adadelta ' + U.f(ad[ad.length - 1].dev, 2) + ', Adam ' + U.f(am[am.length - 1].dev, 3) + ' (toy). On this tiny model Adadelta starts very slowly, which is why this book’s toys are trained with Adam (<a href="../adam/">lesson 3</a>). The paper trained for days with millions of updates, where this slow start matters little.';
  };

  // Ch. 38: clipping the gradient norm at 1
  W.clipDemo = function (host) {
    Book.head(host, 'Rescale the gradient if it is too long', 'A 2-number gradient g (blue). If its length ‖g‖ exceeds the threshold (1 in App. B.2), it is shrunk to that length, keeping its direction (orange).');
    let gx = 2.4, gy = 1.2, th = 1;
    const ctr = el('div', { class: 'controls' }, host);
    Book.slider(ctr, 'g₁', -3, 3, 0.1, gx, function (v) { gx = v; draw(); }, function (v) { return v.toFixed(1); });
    Book.slider(ctr, 'g₂', -3, 3, 0.1, gy, function (v) { gy = v; draw(); }, function (v) { return v.toFixed(1); });
    Book.slider(ctr, 'threshold', 0.2, 3, 0.1, th, function (v) { th = v; draw(); }, function (v) { return v.toFixed(1); });
    const box = el('div', null, host), out = U.out(host);
    function draw() {
      const nrm = Math.hypot(gx, gy), f = nrm > th ? th / nrm : 1;
      box.innerHTML = ''; const svg = U.svg(box, 260, 260, 260), X = function (v) { return 130 + v * 38; }, Y = function (v) { return 130 - v * 38; };
      Book.svg('circle', { cx: 130, cy: 130, r: th * 38, fill: U.rgba(C.teal, 0.08), stroke: C.teal, 'stroke-dasharray': '4 3' }, svg);
      U.arrow(svg, 130, 130, X(gx), Y(gy), { color: C.blue, w: 2 }); U.arrow(svg, 130, 130, X(gx * f), Y(gy * f), { color: C.orange, w: 3 });
      out.innerHTML = '‖g‖ = √(' + U.f(gx, 1) + '² + ' + U.f(gy, 1) + '²) = ' + U.f(nrm) + '. ' + (f < 1 ? 'Too long: g ← g × ' + U.f(th) + ' / ' + U.f(nrm) + ' = (' + U.f(gx * f) + ', ' + U.f(gy * f) + ').' : 'Within the threshold: unchanged.') + ' In the real model g has tens of millions of numbers, but the rule is the same: one length for the whole gradient.';
    }
    draw();
  };

  // Ch. 39: sorting 1,600 sentence pairs into 20 minibatches
  W.sortBatches = function (host) {
    Book.head(host, 'Why sort by length before batching?', 'A minibatch costs time proportional to its longest sentence (App. B.2). Simulated lengths (a made-up distribution, not the paper’s data): 1,600 sentence pairs split into 20 minibatches of 80, either in random order or after sorting by length. Bars: longest sentence in each minibatch; grey: words actually used.');
    let sorted = true, seed = 1;
    const ctr = el('div', { class: 'controls' }, host);
    Book.select(ctr, 'order', [{ value: 'sorted', label: 'sorted (the paper’s way)' }, { value: 'random', label: 'random' }], 'sorted', function (v) { sorted = v === 'sorted'; draw(); });
    Book.button(ctr, 'New 1,600 pairs', function () { seed++; draw(); });
    const ch = el('div', null, host), out = U.out(host);
    function draw() {
      const r = ATT.rng(seed), L = []; for (let i = 0; i < 1600; i++) L.push(Math.max(3, Math.min(50, Math.round(Math.exp(3 + 0.45 * r.normal())))));
      const order = sorted ? L.slice().sort(function (a, b) { return a - b; }) : L.slice();
      const bars = []; let used = 0, paid = 0;
      for (let b = 0; b < 20; b++) { const g = order.slice(b * 80, b * 80 + 80), mx = Math.max.apply(null, g), s = g.reduce(function (a, v) { return a + v; }, 0); used += s; paid += mx * 80; bars.push({ label: String(b + 1), value: mx, note: String(mx), color: sorted ? C.teal : C.red }); }
      Book.chart.bars(ch, bars, { max: 55, height: 200, ylabel: 'longest in batch' });
      out.innerHTML = 'Words used: ' + U.int(used) + '; word slots computed (80 × longest, summed): ' + U.int(paid) + '. Wasted on padding: <b>' + U.f(100 * (1 - used / paid), 1) + '%</b>. The paper: “before every 20-th update, we retrieved 1600 sentence pairs, sorted them according to the lengths and split them into 20 minibatches” (App. B.2).';
    }
    draw();
  };

  // Ch. 40: beam search on the trained toy, GroundHog style
  W.beamViz = function (host) {
    Book.head(host, 'Beam search, step by step', 'The trained toy RNNsearch-20 decodes with a beam of B hypotheses, as GroundHog’s sample.py does: at each step every hypothesis is extended by every word, the B cheapest (lowest −log p) survive, and a hypothesis that writes &lt;end&gt; leaves the beam, which shrinks. The cheapest finished one wins.');
    let B = 3, sent = BA.EX.man;
    const ctr = el('div', { class: 'controls' }, host);
    Book.slider(ctr, 'beam size B', 1, 6, 1, B, function (v) { B = v; draw(); }, function (v) { return v; });
    Book.select(ctr, 'sentence', [BA.EX.man, BA.EX.cat, BA.EX.area, BA.EX.short], sent, function (v) { sent = v; draw(); });
    const box = el('div', { class: 'scroll-x' }, host), out = U.out(host);
    function draw() {
      const m = BA.model('search20'), src = TOY.src.enc(BA.split(sent)), T = new ATT.Tape(false), enc = m.encode(T, src, false);
      let beam = [{ ids: [], cost: 0, s: enc.s0 }], k = B; const fin = [], steps = [];
      for (let t = 0; t < 3 * src.length && k > 0 && beam.length; t++) {
        const cand = [];
        beam.forEach(function (h, b) { const st = m.step(T, enc, h.s, h.ids.length ? h.ids[h.ids.length - 1] : -1, -1); for (let v = 0; v < st.p.length; v++) cand.push({ b: b, v: v, cost: h.cost - Math.log(Math.max(st.p[v], 1e-300)), st: st }); });
        cand.sort(function (a, b) { return a.cost - b.cost; });
        const next = [], row = [];
        cand.slice(0, k).forEach(function (c) { const h = beam[c.b], w = TOY.tgt.words[c.v]; if (c.v === 0) { fin.push({ ids: h.ids, cost: c.cost }); k--; row.push('<span style="color:' + C.green + '">' + U.esc(TOY.tgt.dec(h.ids).join(' ')) + ' &lt;end&gt;</span> <small>' + U.f(c.cost, 2) + '</small>'); } else { next.push({ ids: h.ids.concat([c.v]), cost: c.cost, s: m.advance(T, h.s, c.v, c.st.c) }); row.push(U.esc(TOY.tgt.dec(h.ids.concat([c.v])).join(' ')) + ' <small>' + U.f(c.cost, 2) + '</small>'); } });
        steps.push(row); beam = next;
      }
      fin.sort(function (a, b) { return a.cost - b.cost; });
      box.innerHTML = '<table class="mtab"><tr><th>step</th><th>surviving hypotheses (cost = −log p)</th></tr>' + steps.map(function (r, i) { return '<tr><td>' + (i + 1) + '</td><td>' + r.join('<br>') + '</td></tr>'; }).join('') + '</table>';
      out.innerHTML = 'Winner: <b>' + U.esc(TOY.tgt.dec(fin[0].ids).join(' ')) + '</b>, cost ' + U.f(fin[0].cost, 3) + ' (p = ' + U.f(Math.exp(-fin[0].cost), 3) + ', toy). B = 1 is greedy decoding.';
    }
    draw();
  };
})();
