/* Widgets for Part IV (training and decoding) of the Seq2Seq book. */
(function () {
  'use strict';
  const Book = window.Book, W = Book.widgets, el = Book.el, S = Book.svg, ML = window.ML, T = window.S2S, U = window.SU, C = U.C;
  const f2 = function (v) { return U.f(v); }, RES = function () { return window.S2S_RESULTS; };
  const ENS = function (k) { return ['e1', 'e2', 'e3', 'e4', 'e5'].slice(0, k).map(function (n) { return T.pretrained(n); }); };

  // ---------------------------------------------------------------- ch-data
  W.dataCalc = function (host) {
    Book.head(host, 'How much text is that?', 'The paper’s training set, turned into things you can picture. Change the reading speed.');
    const ctl = el('div', { class: 'controls' }, host); let wpm = 250; Book.slider(ctl, 'words read per minute', 100, 600, 50, wpm, function (v) { wpm = v; draw(); }); const view = el('div', null, host), out = U.out(host);
    function draw() {
      const tot = 348e6 + 304e6, yrs = tot / wpm / 60 / 24 / 365; view.innerHTML = '';
      U.table(view, ['', 'English', 'French'], [['words', '304 million', '348 million'], ['per sentence (12M pairs)', U.f(304 / 12, 1), U.f(348 / 12, 1)], ['vocabulary kept', '160,000', '80,000']]);
      out.innerHTML = 'Reading both sides once, day and night, would take you <b>' + U.f(yrs, 1) + ' years</b>. The network read them 7.5 times in about ten days.';
    }
    draw();
  };
  W.zipfCover = function (host) {
    Book.head(host, 'How much does a vocabulary cover?', 'Word frequencies roughly follow Zipf’s law: the word ranked r appears about 1/r as often as the first. With that idealised law (a stand-in, not the paper’s data), choose how many words to keep out of 1,000,000.');
    const ctl = el('div', { class: 'controls' }, host); let k = 4.9; Book.slider(ctl, 'words kept', 2, 6, 0.1, k, function (v) { k = v; draw(); }, function (v) { return U.int(Math.pow(10, v)); }); const view = el('div', null, host), out = U.out(host);
    const H = function (n) { return Math.log(n) + 0.5772 + 1 / (2 * n); }, cov = function (n) { return H(n) / H(1e6); };
    function draw() {
      const n = Math.pow(10, k), c = cov(n); const r = U.lines(view, [{ name: 'share of running text covered', color: 'var(--accent)', marker: 'none', points: ML.linspace(2, 6, 60).map(function (v) { return [v, 100 * cov(Math.pow(10, v))]; }) }], { xmin: 2, xmax: 6, ymin: 0, ymax: 100, xticks: [2, 3, 4, 5, 6], xfmt: function (v) { return U.int(Math.pow(10, v)); }, xlabel: 'vocabulary size (log scale)', ylabel: 'covered (%)', height: 200 });
      S('circle', { cx: r.X(k), cy: r.Y(100 * c), r: 6, fill: C.orange }, r.svg);
      out.innerHTML = U.int(n) + ' words cover <b>' + U.pct(c, 1) + '</b> of the text under this law. At 25 words per sentence, that leaves about <b>' + U.f(25 * (1 - c), 1) + '</b> UNK per sentence. (Real corpora are kinder than this pure law: rare words are rarer.)';
    }
    draw();
  };

  // ---------------------------------------------------------------- ch-objective
  W.teacherForce = function (host) {
    Book.head(host, 'What goes in, what should come out', 'During training the decoder is fed the <em>correct</em> previous word, whatever it would have guessed. Compare a barely-trained toy with the fully trained one.');
    const P = T.petit(), ctl = el('div', { class: 'controls' }, host); let which = 'e5', s = 'the girl sees the happy cat'; Book.select(ctl, 'network', [{ value: 'e5', label: 'small, briefly trained' }, { value: 'main', label: 'fully trained' }], which, function (v) { which = v; draw(); });
    const L = ['the girl sees the happy cat', 'the happy boy is admired by Mary', 'in the house , John respects the dog']; Book.select(ctl, 'pair', L, s, function (v) { s = v; draw(); }); const view = el('div', null, host), out = U.out(host);
    function draw() {
      const q = P.rows.find(function (r) { return r.en === s; }), m = T.pretrained(which), r = m.score(q.s, q.t), w = ['⟨EOS⟩'].concat(P.tgt.decode(q.t)); view.innerHTML = '';
      U.table(view, ['fed in (correct previous word)', 'should predict', 'probability given to it', 'its own best guess'], r.steps.map(function (z, t) { const g = ML.argmax(Array.from(z.probs)), nm = function (i) { return i === 0 ? '⟨EOS⟩' : P.tgt.words[i]; }; return [w[t], '<b>' + nm(z.id) + '</b>', U.f(z.p, 3), g === z.id ? '<span class="ok">' + nm(g) + '</span>' : '<span class="bad">' + nm(g) + '</span>']; }));
      out.innerHTML = 'log p(T | S) = <b>' + f2(r.logp) + '</b> · per word ' + f2(r.logp / r.n) + ' · perplexity on this sentence <b>' + f2(Math.exp(-r.logp / r.n)) + '</b> (toy).';
    }
    draw();
  };
  W.objective = function (host) {
    Book.head(host, 'The number being maximised', 'Five training pairs. The objective is the average of their log-probabilities. Switch the network and watch it rise towards 0.');
    const P = T.petit(), ctl = el('div', { class: 'controls' }, host); let which = 'new'; Book.select(ctl, 'network', [{ value: 'new', label: 'untrained (±0.08)' }, { value: 'e5', label: 'briefly trained' }, { value: 'main', label: 'fully trained' }], which, function (v) { which = v; draw(); }); const view = el('div', null, host), out = U.out(host);
    const fresh = new T.Model({ Vs: P.src.size, Vt: P.tgt.size, seed: 1 });
    function draw() {
      const m = which === 'new' ? fresh : T.pretrained(which), L = [7, 300, 900, 1500, 2400].map(function (i) { return P.train[i]; }), lp = L.map(function (q) { return m.score(q.s, q.t).logp; }); view.innerHTML = '';
      U.table(view, ['S', 'T', 'log p(T | S)'], L.map(function (q, i) { return [q.en, q.fr, '<b>' + f2(lp[i]) + '</b>']; })); const u = ML.mean(lp);
      out.innerHTML = 'objective (average over the set) = <b>' + f2(u) + '</b>' + (which === 'new' ? ' · an untrained network gives every one of ' + P.tgt.size + ' words about 1/' + P.tgt.size + ', i.e. ln = ' + f2(-Math.log(P.tgt.size)) + ' per word.' : ' · the maximum possible is 0 (probability 1 for every translation).');
    }
    draw();
  };

  // ---------------------------------------------------------------- ch-recipe
  W.lrSched = function (host) {
    Book.head(host, 'The learning-rate schedule', 'Fixed at 0.7 for five epochs, then halved every half epoch until 7.5. Move along training.');
    const ctl = el('div', { class: 'controls' }, host); let e = 6.2; const lr = function (x) { return x < 5 ? 0.7 : 0.7 / Math.pow(2, 1 + Math.floor((x - 5) / 0.5 + 1e-9)); };
    Book.slider(ctl, 'epoch', 0, 7.4, 0.1, e, function (v) { e = v; draw(); }, function (v) { return U.f(v, 1); }); const view = el('div', null, host), out = U.out(host);
    function draw() {
      const pts = []; for (let x = 0; x < 7.5; x += 0.01) pts.push([x, lr(x)]); const r = U.lines(view, [{ name: 'learning rate', color: 'var(--accent)', marker: 'none', points: pts }], { xmin: 0, xmax: 7.5, ymin: 0, ymax: 0.8, xticks: [0, 1, 2, 3, 4, 5, 6, 7], xlabel: 'epochs', ylabel: 'learning rate', height: 190, ydec: 2 });
      S('circle', { cx: r.X(e), cy: r.Y(lr(e)), r: 6, fill: C.orange }, r.svg);
      out.innerHTML = 'epoch ' + U.f(e, 1) + ': rate <b>' + (+lr(e).toFixed(4)) + '</b>. If the first halving happens exactly at epoch 5 (the paper says “after 5 epochs”), there are five halvings and training ends at 0.7/32 ≈ 0.022.';
    }
    draw();
  };
  W.stepsCalc = function (host) {
    Book.head(host, 'How many steps is 7.5 epochs?', 'Steps = sentences ÷ batch size × epochs. Defaults are the paper’s.');
    const ctl = el('div', { class: 'controls' }, host); let b = 128, e = 7.5; Book.slider(ctl, 'batch size', 16, 512, 16, b, function (v) { b = v; draw(); }); Book.slider(ctl, 'epochs', 0.5, 12, 0.5, e, function (v) { e = v; draw(); }); const out = U.out(host);
    function draw() { out.innerHTML = '12,000,000 ÷ ' + b + ' = ' + U.int(12e6 / b) + ' steps per epoch; × ' + e + ' = <b>' + U.int(12e6 / b * e) + '</b> steps, reading ' + U.f(652e6 * e / 1e9, 2) + ' billion words.'; }
    draw();
  };
  W.initHist = function (host) {
    Book.head(host, 'Starting small: uniform between −0.08 and 0.08', 'A fresh toy network’s weights, and what its first predictions look like. Widen the range and look at the gates and the loss.');
    const P = T.petit(), ctl = el('div', { class: 'controls' }, host); let a = 0.08; Book.slider(ctl, 'range ±', 0.02, 3, 0.02, a, function (v) { a = v; draw(); }, f2); const view = el('div', null, host), out = U.out(host);
    function draw() {
      const m = new T.Model({ Vs: P.src.size, Vt: P.tgt.size, seed: 1, init: a }), bins = ML.zeros(20); for (let i = 0; i < 4000; i++) bins[Math.min(19, Math.floor((m.p[i] + a) / (2 * a) * 20))]++;
      Book.chart.bars(view, bins.map(function (v, i) { return { label: i % 5 === 0 ? f2(-a + i * a / 10) : '', value: v, note: '', color: 'var(--accent)' }; }), { height: 150, ylabel: 'weights', tickFmt: function (v) { return v.toFixed(0); } });
      const e = m.encode(P.train[0].s, true), gates = []; e.caches.forEach(function (row) { for (let j = 0; j < 32; j++) { gates.push(row[0].a[j], row[0].a[64 + j], row[0].a[96 + j]); } });
      const lo = Math.min.apply(null, gates), hi = Math.max.apply(null, gates);
      out.innerHTML = 'gates range from ' + f2(lo) + ' to ' + f2(hi) + (hi - lo < 0.15 ? ' (all about half open)' : hi - lo > 0.9 ? ' (many stuck open or shut)' : '') + ' · perplexity before training: <b>' + U.f(m.perplexity(P.test.slice(0, 20)), 1) + '</b> (uniform guessing over ' + P.tgt.size + ' words is ' + P.tgt.size + '; toy).';
    }
    draw();
  };
  W.trainLive = function (host) {
    Book.head(host, 'Train the toy translator with the paper’s recipe', 'Weights ±0.08, plain SGD at rate 0.7 halved near the end, gradient of the summed log-probability divided by the batch size, clipped at norm 5. 32 LSTM cells, reversed source, 1,200 steps of 16 sentences (about 20 s, toy).');
    const P = T.petit(), ctl = el('div', { class: 'controls' }, host); Book.button(ctl, 'Train ▶', go, 'primary'); const plot = el('div', null, host), tr = el('div', { class: 'out' }, host), out = U.out(host); let run = null;
    const S0 = ['John admires Mary', 'the happy dog sees the girl', 'she gave me a card in the garden'], N = 1200;
    function go() {
      if (run) run.stop(); const m = new T.Model({ Vs: P.src.size, Vt: P.tgt.size, seed: 1 }), r = ML.rng(78), h = [], nm = []; let k = 0, clip = 0, t = [];
      const data = P.train.concat(P.give, P.give, P.give, P.give, P.give, P.give);
      run = U.run(function () {
        if (k % 50 === 0) { h.push([k, m.perplexity(P.test.slice(0, 30))]); t = S0.map(function (s) { return P.tgt.decode(T.greedy(m, P.src.encode(s)).best).join(' ') || '(empty)'; }); }
        const q = m.step(Array.from({ length: 16 }, function () { return data[r.int(data.length)]; }), { lr: k < 800 ? 0.7 : 0.7 / Math.pow(2, 1 + Math.floor((k - 800) / 100)), clip: 5 }); if (q.clipped) clip++; if (k % 5 === 0) nm.push([k, q.norm]); return ++k <= N;
      }, function () {
        U.lines(plot, [{ name: 'held-out perplexity', color: C.dec, marker: 'none', points: h }, { name: 'gradient norm before clipping', color: C.grey, marker: 'none', width: 1.2, points: nm.map(function (p) { return [p[0], Math.min(12, p[1])]; }) }], { xmin: 0, xmax: N, ymin: 0, ymax: 12, xticks: [0, 400, 800, 1200], xlabel: 'training steps', height: 210 });
        tr.innerHTML = S0.map(function (s, i) { return U.esc(s) + ' → <b>' + U.esc(t[i]) + '</b>'; }).join('<br>');
        out.innerHTML = 'step ' + Math.min(k, N) + ' · perplexity <b>' + f2(h[h.length - 1][1]) + '</b> · steps clipped so far: ' + clip + ' (toy).';
      });
    }
    go();
  };

  // ---------------------------------------------------------------- ch-clip
  W.clip2d = function (host) {
    Book.head(host, 'Shorten the arrow, keep its direction', 'A gradient with two numbers. If its length s is above the threshold 5, it is scaled back to length 5.');
    const ctl = el('div', { class: 'controls' }, host); let a = 6, b = 8, th = 5; Book.slider(ctl, 'g₁', -10, 10, 0.5, a, function (v) { a = v; draw(); }); Book.slider(ctl, 'g₂', -10, 10, 0.5, b, function (v) { b = v; draw(); }); Book.slider(ctl, 'threshold', 1, 12, 0.5, th, function (v) { th = v; draw(); }); const view = el('div', null, host), out = U.out(host);
    function draw() {
      const s = Math.hypot(a, b), k = s > th ? th / s : 1; view.innerHTML = ''; const svg = S('svg', { viewBox: '0 0 320 300', style: 'width:100%;max-width:340px' }, view), X = function (v) { return 160 + v * 12; }, Y = function (v) { return 150 - v * 12; };
      S('line', { x1: 20, x2: 300, y1: 150, y2: 150, stroke: 'var(--line)' }, svg); S('line', { x1: 160, x2: 160, y1: 10, y2: 290, stroke: 'var(--line)' }, svg); S('circle', { cx: 160, cy: 150, r: th * 12, fill: 'none', stroke: C.enc, 'stroke-dasharray': '5 4' }, svg);
      U.arrow(svg, 160, 150, X(a), Y(b), { color: C.red, w: 2.4, head: 9 }); U.arrow(svg, 160, 150, X(a * k), Y(b * k), { color: C.blue, w: 3.4, head: 10 });
      out.innerHTML = 's = √(' + U.f(a, 1) + '² + ' + U.f(b, 1) + '²) = <b>' + f2(s) + '</b>. ' + (k < 1 ? 's > ' + th + ', so g ← ' + th + 'g/s = (' + f2(a * k) + ', ' + f2(b * k) + '), length ' + f2(th) + '.' : 's ≤ ' + th + ': unchanged.') + ' Red: before, blue: after.';
    }
    draw();
  };
  W.clipRun = function (host) {
    Book.head(host, 'With and without the seat belt', 'The made-up language again, reversed source, but a reckless learning rate. One copy clips at 5, the other does not (toy, live).');
    const ctl = el('div', { class: 'controls' }, host); let lr = 4; Book.slider(ctl, 'learning rate', 0.5, 4, 0.5, lr, function (v) { lr = v; }, function (v) { return U.f(v, 1); }); let seed = 1; Book.select(ctl, 'random start', [1, 2, 3], 1, function (v) { seed = +v; }); Book.button(ctl, 'Run ▶', go, 'primary'); const plot = el('div', null, host), p2 = el('div', null, host), out = U.out(host); let run = null; const N = 900;
    function go() {
      if (run) run.stop(); const D = T.dictTask({ words: 8, min: 3, max: 6, train: 3000, test: 40 }), ms = [0, 1].map(function () { return new T.Model({ Vs: 10, Vt: 10, E: 16, H: 32, L: 1, seed: seed }); }), r = ML.rng(seed + 50), h = [[], []], g = [[], []], mx = [0, 0]; let k = 0;
      run = U.run(function () {
        if (k % 30 === 0) ms.forEach(function (m, i) { h[i].push([k, Math.min(1000, m.perplexity(D.test))]); });
        const b = Array.from({ length: 16 }, function () { return D.train[r.int(3000)]; }); ms.forEach(function (m, i) { const q = m.step(b, { lr: lr, clip: i ? 5 : 0 }); mx[i] = Math.max(mx[i], q.norm); if (k % 5 === 0) g[i].push([k, q.norm]); }); return ++k <= N;
      }, function () {
        U.logLines(plot, [{ name: 'no clipping', color: C.red, marker: 'none', points: h[0] }, { name: 'clipped at 5', color: C.blue, marker: 'none', points: h[1] }], { xmin: 0, xmax: N, ymin: 1, ymax: 1000, xticks: [0, 300, 600, 900], ylabel: 'held-out perplexity', height: 190 });
        U.logLines(p2, [{ name: 'gradient norm, no clipping', color: C.red, marker: 'none', width: 1.2, points: g[0] }, { name: 'gradient norm before clipping, clipped run', color: C.blue, marker: 'none', width: 1.2, points: g[1] }, { name: 'threshold 5', color: C.grey, dash: '5 4', marker: 'none', points: [[0, 5], [N, 5]] }], { xmin: 0, xmax: N, ymin: 0.1, ymax: 1000, xticks: [0, 300, 600, 900], xlabel: 'training steps', ylabel: 'norm', height: 180 });
        out.innerHTML = 'rate ' + U.f(lr, 1) + ' · step ' + Math.min(k, N) + ': largest norm seen ' + U.f(mx[0], 1) + ' (no clipping) and ' + U.f(mx[1], 1) + ' (clipped run) · perplexity <b style="color:' + C.red + '">' + (h[0][h[0].length - 1][1] >= 1000 ? '1,000 or more' : f2(h[0][h[0].length - 1][1])) + '</b> vs <b style="color:' + C.blue + '">' + f2(h[1][h[1].length - 1][1]) + '</b> (toy).';
      });
    }
    go();
  };

  // ---------------------------------------------------------------- ch-bucket
  W.bucketSim = function (host) {
    Book.head(host, 'Padding is wasted work', 'Each row is a sentence in a minibatch, padded to the longest one. Grey cells are computed for nothing. Compare random batches with batches of similar lengths.');
    const ctl = el('div', { class: 'controls' }, host); let mode = 'rand', seed = 1; Book.select(ctl, 'minibatch', [{ value: 'rand', label: 'random sentences' }, { value: 'len', label: 'similar lengths' }], mode, function (v) { mode = v; draw(); }); Book.button(ctl, 'Another corpus', function () { seed++; draw(); }); const view = el('div', null, host), out = U.out(host);
    function draw() {
      const r = ML.rng(seed * 17), len = Array.from({ length: 24 * 40 }, function () { const u = r.next(); return Math.max(3, Math.min(110, Math.round(u < 0.05 ? r.uniform(50, 110) : r.normal(25, 7)))); });
      const waste = function (sorted) { const L = sorted ? len.slice().sort(function (a, b) { return a - b; }) : len; let used = 0, all = 0; const bt = []; for (let i = 0; i < 40; i++) { const b = L.slice(i * 24, i * 24 + 24), m = Math.max.apply(null, b); used += ML.sum(b); all += m * 24; bt.push(b); } return { w: 1 - used / all, all: all, bt: bt }; };
      const A = waste(false), B = waste(true), q = mode === 'rand' ? A : B, b = q.bt[mode === 'rand' ? 2 : 20], m = Math.max.apply(null, b); view.innerHTML = ''; const svg = U.svg(view, 620, 24 * 8 + 4, 460);
      b.forEach(function (n, i) { S('rect', { x: 0, y: i * 8, width: 600 * n / m, height: 7, fill: C.enc }, svg); S('rect', { x: 600 * n / m, y: i * 8, width: 600 * (m - n) / m, height: 7, fill: 'var(--line)' }, svg); });
      out.innerHTML = 'this batch: longest ' + m + ' words, wasted <b>' + U.pct(1 - ML.sum(b) / (24 * m)) + '</b> · whole toy corpus: random ' + U.pct(A.w) + ' wasted, similar lengths ' + U.pct(B.w) + ', a speed-up of <b>' + U.f(A.all / B.all, 2) + '×</b>. (Made-up lengths, 24 sentences per batch; the paper reports 2× with its 128.)';
    }
    draw();
  };

  // ---------------------------------------------------------------- ch-gpu
  W.gpuPipe = function (host) {
    Book.head(host, 'An assembly line of layers', 'Each row is a GPU, each column a moment. Layer 2 can start on a word as soon as layer 1 has finished it. Compare one GPU with one GPU per layer.');
    const ctl = el('div', { class: 'controls' }, host); let n = 6, par = true; Book.slider(ctl, 'words', 2, 10, 1, n, function (v) { n = v; draw(); }); Book.select(ctl, '', [{ value: 1, label: 'one GPU per layer (4)' }, { value: 0, label: 'one GPU for all layers' }], 1, function (v) { par = v === '1'; draw(); }); const view = el('div', null, host), out = U.out(host);
    function draw() {
      view.innerHTML = ''; const tot = par ? n + 3 : 4 * n, cw = Math.min(40, 560 / tot), rows = par ? 4 : 1, svg = U.svg(view, 640, rows * 34 + 24, 480);
      for (let g = 0; g < rows; g++) U.text(svg, 60, g * 34 + 24, par ? 'GPU ' + (g + 1) + ' = layer ' + (g + 1) : 'GPU 1', { a: 'middle', s: 10.5 });
      for (let w = 0; w < n; w++) for (let l = 0; l < 4; l++) { const t = par ? w + l : 4 * w + l, g = par ? l : 0; S('rect', { x: 120 + t * cw * 0.9, y: g * 34 + 6, width: cw * 0.86, height: 26, rx: 3, fill: U.rgba(Book.palette[w % 8], 0.75) }, svg); if (cw > 14) U.text(svg, 120 + t * cw * 0.9 + cw * 0.43, g * 34 + 23, par ? w + 1 : 'L' + (l + 1), { s: 10, c: '#fff' }); }
      out.innerHTML = n + ' words take <b>' + tot + '</b> layer-times' + (par ? ' (one extra tick per layer to fill the line), against ' + 4 * n + ' on one GPU: ' + U.f(4 * n / tot, 2) + '× faster, approaching 4× for long text. The other four GPUs of the paper’s machine each computed a quarter of the softmax: a 1,000 × 20,000 matrix.' : '. Colours are words; L1–L4 are layers.');
    }
    draw();
  };
  W.timeCalc = function (host) {
    Book.head(host, 'Does “ten days” add up?', 'Words per epoch × epochs ÷ speed. The defaults are the paper’s numbers.');
    const ctl = el('div', { class: 'controls' }, host); let sp = 6300; Book.slider(ctl, 'words per second', 500, 10000, 100, sp, function (v) { sp = v; draw(); }, U.int); const view = el('div', null, host), out = U.out(host);
    function draw() {
      const w = 652e6 * 7.5, d = function (s) { return w / s / 86400; }; U.hbars(view, [{ label: '1 GPU: 1,700 words/s', value: d(1700), color: C.red, note: U.f(d(1700), 1) + ' days' }, { label: '8 GPUs: 6,300 words/s', value: d(6300), color: C.blue, note: U.f(d(6300), 1) + ' days' }, { label: 'your speed', value: d(sp), color: C.grey, note: U.f(d(sp), 1) + ' days' }], { labelW: 170, max: Math.max(38, d(sp) * 1.2) });
      out.innerHTML = '652 million words × 7.5 epochs = ' + U.f(w / 1e9, 2) + ' billion words; at 6,300 per second that is <b>' + U.f(d(6300), 1) + ' days</b>, which fits the paper’s “about a ten days”. Speed-up: 6,300 / 1,700 = ' + U.f(6300 / 1700, 1) + '× on 8 GPUs.';
    }
    draw();
  };

  // ---------------------------------------------------------------- ch-search: a hand-made next-word table
  const TOY = { '': { 'le': 0.5, 'un': 0.4, '⟨EOS⟩': 0.1 }, 'le': { 'chat': 0.4, 'chien': 0.35, '⟨EOS⟩': 0.25 }, 'un': { 'chat': 0.9, 'chien': 0.05, '⟨EOS⟩': 0.05 }, 'le chat': { '⟨EOS⟩': 0.5, 'noir': 0.5 }, 'le chien': { '⟨EOS⟩': 0.55, 'noir': 0.45 }, 'un chat': { '⟨EOS⟩': 0.8, 'noir': 0.2 }, 'un chien': { '⟨EOS⟩': 0.5, 'noir': 0.5 } };
  const toyNext = function (k) { return TOY[k] || { '⟨EOS⟩': 1 }; };
  W.searchSize = function (host) {
    Book.head(host, 'How many sentences are there?', 'Count the possible translations of a given length, and how long it would take to score them all at a billion per second.');
    const ctl = el('div', { class: 'controls' }, host); let n = 5, V = 80; Book.slider(ctl, 'words', 1, 30, 1, n, function (v) { n = v; draw(); }); Book.slider(ctl, 'vocabulary (thousands)', 1, 80, 1, V, function (v) { V = v; draw(); }, function (v) { return v + 'k'; }); const out = U.out(host);
    function draw() { const lg = n * Math.log10(V * 1000), yr = lg - 9 - Math.log10(3.156e7); out.innerHTML = U.int(V * 1000) + (n > 1 ? '<sup>' + n + '</sup>' : '') + ' ≈ <b>10<sup>' + U.f(lg, 1) + '</sup></b> sentences of ' + n + ' word' + (n > 1 ? 's' : '') + '. Scoring them all: ' + (yr < 0 ? (lg - 9 < 1.8 ? U.f(Math.pow(10, lg - 9), lg - 9 < 0 ? 4 : 1) + ' seconds' : 'about ' + U.f(Math.pow(10, yr) * 365, 1) + ' days') : 'about 10<sup>' + U.f(yr, 1) + '</sup> years') + '. (The universe is about 10<sup>10.1</sup> years old.)'; }
    draw();
  };
  W.greedyTrap = function (host) {
    Book.head(host, 'The greedy trap', 'Pick words yourself on a tiny hand-made language model and try to find the most probable complete sentence. Then see what greedy does.');
    let path = [], ctl = el('div', { class: 'controls' }, host); const view = el('div', null, host), out = U.out(host);
    Book.button(ctl, 'Start again', function () { path = []; draw(); }); Book.button(ctl, 'Greedy', function () { path = []; while (path[path.length - 1] !== '⟨EOS⟩') { const o = toyNext(path.join(' ')); path.push(Object.keys(o).sort(function (a, b) { return o[b] - o[a]; })[0]); } draw(); }); Book.button(ctl, 'Show the best', function () { path = ['un', 'chat', '⟨EOS⟩']; draw(); });
    function draw() {
      view.innerHTML = ''; let p = 1; const items = path.map(function (w, i) { const q = toyNext(path.slice(0, i).join(' '))[w]; p *= q; return { w: w + '  ' + f2(q), cls: 'ok' }; }); U.words(view, items.length ? items : [{ w: '(empty)', cls: 'mask' }], 'sentence');
      const end = path[path.length - 1] === '⟨EOS⟩'; if (!end) { const o = toyNext(path.join(' ')); U.words(view, Object.keys(o).map(function (w) { return { w: w + '  ' + f2(o[w]), on: function () { path.push(w); draw(); } }; }), 'next?'); }
      out.innerHTML = 'probability so far = <b>' + U.f(p, 4) + '</b>' + (end ? '. Complete. ' + (Math.abs(p - 0.288) < 1e-6 ? 'This is the most probable complete sentence: 0.4 × 0.9 × 0.8 = 0.288.' : 'The best possible is 0.288 (“un chat”); can you find it?') : '');
    }
    draw();
  };

  // ---------------------------------------------------------------- ch-beam
  W.beamTree = function (host) {
    Book.head(host, 'Beam search, drawn', 'The same hand-made model. At each step every kept prefix is extended with every word; only the B best survive. Green = complete, blue = kept, grey = discarded. Change B and step.');
    const ctl = el('div', { class: 'controls' }, host); let B = 2, k = 3; Book.slider(ctl, 'beam size B', 1, 4, 1, B, function (v) { B = v; k = 3; draw(); }); Book.button(ctl, 'Step ▶', function () { k = k >= 4 ? 1 : k + 1; draw(); }, 'primary'); const view = el('div', null, host), out = U.out(host);
    function draw() {
      const lev = []; let beam = [{ w: [], p: 1 }]; const done = [];
      for (let t = 0; t < 4 && beam.length; t++) { const cand = []; beam.forEach(function (b, bi) { const o = toyNext(b.w.join(' ')); Object.keys(o).forEach(function (w) { cand.push({ w: b.w.concat([w]), p: b.p * o[w], par: b }); }); }); cand.sort(function (a, b) { return b.p - a.p; }); cand.forEach(function (c, i) { c.keep = i < B; c.done = c.keep && c.w[c.w.length - 1] === '⟨EOS⟩'; if (c.done) done.push(Object.assign({ t: t }, c)); }); lev.push(cand); beam = cand.filter(function (c) { return c.keep && !c.done; }); }
      view.innerHTML = ''; const n = Math.max.apply(null, lev.map(function (l) { return l.length; })), svg = U.svg(view, 700, Math.max(90, n * 34 + 20), 560); const root = { x: 36, y: n * 17 + 10 }; U.text(svg, root.x, root.y + 4, 'start', { b: 1 });
      lev.slice(0, k).forEach(function (l, t) { l.forEach(function (c, i) { const x = 110 + t * 165, y = 24 + i * 34 + (n - l.length) * 17; c.x = x; c.y = y; const a = t === 0 ? { x: 56, y: root.y } : { x: c.par.x + 108, y: c.par.y }, col = c.done ? C.enc : c.keep ? C.blue : '#8a94a6'; S('line', { x1: a.x, y1: a.y, x2: x, y2: y, stroke: col, 'stroke-width': c.keep ? 2 : 1, 'stroke-opacity': c.keep ? 1 : 0.5 }, svg); U.box(svg, x, y - 13, 108, 26, { fill: c.keep ? U.rgba(col, 0.16) : 'var(--panel)', stroke: col }); U.text(svg, x + 54, y + 4, c.w[c.w.length - 1] + '  ' + U.f(c.p, 3), { s: 11.5, b: c.keep }); }); });
      const dn = done.filter(function (d) { return d.t < k; }).sort(function (a, b) { return b.p - a.p; }), ext = lev.slice(0, k).reduce(function (s, l) { return s + l.length; }, 0);
      out.innerHTML = 'B = ' + B + ', after ' + Math.min(k, lev.length) + ' steps: ' + ext + ' extensions scored. Complete: ' + (dn.length ? dn.map(function (d) { return '“' + d.w.slice(0, -1).join(' ') + '” ' + U.f(d.p, 3); }).join(', ') : 'none yet') + '. ' + (k >= lev.length && dn.length ? 'Answer: <b>“' + dn[0].w.slice(0, -1).join(' ') + '”</b>' + (dn[0].p > 0.287 ? ', the true best.' : ', not the true best (0.288).') : '');
    }
    draw();
  };
  W.beamToy = function (host) {
    Book.head(host, 'Beam search on a network that is unsure', 'A briefly-trained toy translator, so the choices are hard. Each column is a beam slot. Change B and the sentence.');
    const P = T.petit(), ctl = el('div', { class: 'controls' }, host); let B = 4, k = 0; const L = [3, 0, 6, 8, 9, 12, 47, 90].map(function (i) { return P.test[i]; }); Book.select(ctl, '', L.map(function (q, i) { return { value: i, label: q.en }; }), k, function (v) { k = +v; draw(); }); Book.slider(ctl, 'beam size B', 1, 12, 1, B, function (v) { B = v; draw(); }); const view = el('div', null, host), out = U.out(host);
    function draw() {
      const q = L[k], m = ENS(1), r = T.beam(m, q.s, B, { trace: true }); view.innerHTML = ''; const show = Math.min(B, 4), nm = function (i) { return i === 0 ? '⟨EOS⟩' : P.tgt.words[i]; };
      U.table(view, ['step'].concat(ML.range(show).map(function (i) { return 'kept ' + (i + 1); })), r.trace.map(function (s, t) { return [String(t + 1)].concat(ML.range(show).map(function (i) { const c = s.kept[i]; return c ? (c.ids[c.ids.length - 1] === 0 ? '<b class="ok">done</b>' : '<span style="color:var(--muted)">…' + (c.ids.length > 1 ? nm(c.ids[c.ids.length - 2]) : '') + '</span> <b>' + nm(c.ids[c.ids.length - 1]) + '</b>') + ' <span style="color:var(--muted)">' + U.f(c.logp, 1) + '</span>' : ''; })); }));
      const g = T.greedy(m, q.s), txt = function (ids) { return U.esc(P.tgt.decode(ids).join(' ')); };
      out.innerHTML = 'B = ' + B + ': <b>' + txt(r.best) + '</b> (log p ' + f2(r.logp) + ')<br>B = 1: ' + txt(g.best) + ' (log p ' + f2(g.logp) + ')<br>reference: ' + q.fr + ' (the network gives it log p ' + f2(m[0].score(q.s, q.t).logp) + ', toy).';
    }
    draw();
  };

  // ---------------------------------------------------------------- ch-ensemble
  W.ensAvg = function (host) {
    Book.head(host, 'Five opinions, averaged', 'Five small translators, trained the same way from different random starts. They see the same prefix of the correct translation; bars are their probabilities for the next word, then the average.');
    const P = T.petit(), ctl = el('div', { class: 'controls' }, host), q = P.test[19]; let t = 2, K = 5; Book.slider(ctl, 'position', 1, q.t.length + 1, 1, t, function (v) { t = v; draw(); }); Book.slider(ctl, 'models', 1, 5, 1, K, function (v) { K = v; draw(); }); const view = el('div', null, host), out = U.out(host);
    function draw() {
      const ms = ENS(K), ps = ms.map(function (m) { return Array.from(m.score(q.s, q.t).steps[t - 1].probs); }), av = ps[0].map(function (_, v) { return ML.mean(ps.map(function (p) { return p[v]; })); }), top = ML.topk(av, 4), right = q.t.concat([0])[t - 1], nm = function (i) { return i === 0 ? '⟨EOS⟩' : P.tgt.words[i]; }; view.innerHTML = '';
      U.table(view, ['word'].concat(ML.range(K).map(function (i) { return 'model ' + (i + 1); }), ['<b>average</b>']), top.map(function (v) { return ['<b' + (v === right ? ' class="ok"' : '') + '>' + nm(v) + '</b>'].concat(ps.map(function (p) { return f2(p[v]); }), ['<b>' + U.f(av[v], 3) + '</b>']); }));
      out.innerHTML = 'source: “' + q.en + '” · so far: “' + (P.tgt.decode(q.t.slice(0, t - 1)).join(' ') || '(nothing)') + '” · correct next word: <b>' + nm(right) + '</b>. Single models give it ' + ps.map(function (p) { return f2(p[right]); }).join(', ') + '; the average gives ' + U.f(av[right], 3) + ' (toy).';
    }
    draw();
  };
  W.ensToy = function (host) {
    Book.head(host, 'Ensemble size and beam size on the toy', 'BLEU of the toy’s held-out sentences for ensembles of the five small translators (stored runs). Compare with the paper’s Table 1 pattern.');
    const R = RES().ens, ctl = el('div', { class: 'controls' }, host); let K = 5; Book.slider(ctl, 'models', 1, 5, 1, K, function (v) { K = v; draw(); }); const view = el('div', null, host), out = U.out(host);
    function draw() { Book.chart.bars(view, R.filter(function (r) { return r.K === K; }).map(function (r) { return { label: 'beam ' + r.B, value: r.bleu, note: r.bleu.toFixed(1) }; }), { max: 100, height: 190, ylabel: 'toy BLEU' }); const a = R.find(function (r) { return r.K === 1 && r.B === 1; }), b = R.find(function (r) { return r.K === 5 && r.B === 12; }); out.innerHTML = 'one model, greedy: <b>' + a.bleu.toFixed(1) + '</b> · five models, beam 12: <b>' + b.bleu.toFixed(1) + '</b> (toy BLEU on 100 sentences; not comparable with the paper’s numbers).'; }
    draw();
  };

  // ---------------------------------------------------------------- ch-rescore
  W.rescore = function (host) {
    Book.head(host, 'Two judges, one n-best list', 'A miniature statistical translator (word-translation table + bigram model) proposes 20 candidates. The toy LSTMs score each one. The weight mixes the two log-scores; ½ is the paper’s “even average”.');
    const P = T.petit(), ctl = el('div', { class: 'controls' }, host); let lam = 0.5, k = 0; const L = [0, 1, 2, 5, 9, 14, 22, 30].map(function (i) { return P.test[i]; }); Book.select(ctl, '', L.map(function (q, i) { return { value: i, label: q.en }; }), k, function (v) { k = +v; draw(); }); Book.slider(ctl, 'weight of the LSTM', 0, 1, 0.05, lam, function (v) { lam = v; draw(); }, f2); const view = el('div', null, host), out = U.out(host), memo = {};
    function draw() {
      const q = L[k], N = memo[k] || (memo[k] = (function () { const ms = ENS(5); return T.smt().nbest(q.s, 20).map(function (x) { return { ids: x.ids, s: x.s, l: ML.mean(ms.map(function (m) { return m.score(q.s, x.ids).logp; })) }; }); })());
      const rows = N.map(function (x, i) { return { x: x, i: i, f: lam * x.l + (1 - lam) * x.s }; }).sort(function (a, b) { return b.f - a.f; }), ref = P.tgt.decode(q.t).join(' '); view.innerHTML = '';
      U.table(view, ['candidate', 'baseline rank', 'baseline score', 'LSTM log p', 'mixed'], rows.slice(0, 6).map(function (r, i) { const t = P.tgt.decode(r.x.ids).join(' '); return [(i === 0 ? '<b>' : '') + (t === ref ? '<span class="ok">' + U.esc(t) + ' ✓</span>' : U.esc(t)) + (i === 0 ? '</b>' : ''), String(r.i + 1), f2(r.x.s), f2(r.x.l), '<b>' + f2(r.f) + '</b>']; }));
      const has = N.findIndex(function (x) { return P.tgt.decode(x.ids).join(' ') === ref; });
      out.innerHTML = 'reference: <b>' + ref + '</b>. ' + (has < 0 ? 'It is not in the list at all, so no rescoring can produce it (the same ceiling the paper calls the oracle).' : 'It sits at baseline rank ' + (has + 1) + '.') + ' Scores are unnormalised logs; toy.';
    }
    draw();
  };
  W.rescoreCurve = function (host) {
    Book.head(host, 'How much should we listen to the LSTM?', 'Toy BLEU of rescoring 100 held-out sentences’ 30-best lists, as the LSTM’s weight grows (stored runs).');
    const R = RES().rescore, view = el('div', null, host), out = U.out(host), at = function (K, l) { return R.curve.find(function (r) { return r.K === K && r.lam === l; }).bleu; };
    U.lines(view, [{ name: 'one LSTM', color: C.orange, points: R.curve.filter(function (r) { return r.K === 1; }).map(function (r) { return [r.lam, r.bleu]; }) }, { name: 'five LSTMs', color: C.blue, points: R.curve.filter(function (r) { return r.K === 5; }).map(function (r) { return [r.lam, r.bleu]; }) }, { name: 'oracle (best possible pick)', color: C.grey, dash: '5 4', marker: 'none', points: [[0, R.oracle], [1, R.oracle]] }], { xmin: 0, xmax: 1, ymin: 0, ymax: 100, xticks: [0, 0.25, 0.5, 0.75, 1], xlabel: 'weight of the LSTM score', ylabel: 'toy BLEU', height: 230, ydec: 0 });
    out.innerHTML = 'baseline alone <b>' + at(5, 0).toFixed(1) + '</b> · even average, 1 LSTM <b>' + at(1, 0.5).toFixed(1) + '</b>, 5 LSTMs <b>' + at(5, 0.5).toFixed(1) + '</b> · oracle <b>' + R.oracle.toFixed(1) + '</b> (toy). The paper used the even average and did not report tuning the weight.';
  };
})();
