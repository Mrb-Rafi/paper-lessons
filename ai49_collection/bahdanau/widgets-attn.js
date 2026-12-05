/* Part IV widgets (learning to align and translate) and the hero demo:
   heroDemo, fig1, contextPerWord, scoreStepper, scoreCurves, attnSoftmax, weightedSum, attnStepper, expectedAnnot, softGrad,
   decGru, s0Demo, maxoutDemo, fullTrace, twoModels, costCalc, paramCount. */
(function () {
  'use strict';
  const Book = window.Book, W = Book.widgets, el = Book.el, U = window.BU, C = U.C;
  const refFr = function (en) { return TOY.translate(en).fr; };
  const traceOf = function (name, s) { const en = BA.split(s); return BA.trace(BA.model(name), en, refFr(en)); };
  const norm = function (v) { let s = 0; for (let i = 0; i < v.length; i++) s += v[i] * v[i]; return Math.sqrt(s); };
  const sentPick = function (ctr, val, cb, list) {
    list = list || [BA.EX.area, BA.EX.man, BA.EX.short, BA.EX.cat, BA.EX.long];
    return Book.select(ctr, 'sentence', list.map(function (s) { return { value: s, label: s.length > 46 ? s.slice(0, 44) + '…' : s }; }), val, cb);
  };

  // ---------- hero: the alignment of a toy translation appears row by row ----------
  W.heroDemo = function (host) {
    Book.head(host, 'Watch a translator decide where to look', 'A tiny RNNsearch, trained in this page’s toy world, translates an English sentence. Each new French word lights up the English words it looked at (white = all attention, black = none), like the paper’s Fig. 3. Note how “zone économique européenne” reads the English adjectives backwards.');
    const ctr = el('div', { class: 'controls' }, host), box = el('div', null, host), out = U.out(host);
    let sent = BA.EX.area, k = 0, timer = null;
    sentPick(ctr, sent, function (v) { sent = v; k = 0; play(); }, [BA.EX.area, BA.EX.man, BA.EX.short, BA.EX.long]);
    Book.button(ctr, 'Replay', function () { k = 0; play(); });
    function play() {
      clearInterval(timer);
      const en = BA.split(sent), r = BA.say(BA.model('search20'), en, 5), fr = r.fr.concat(['<end>']);
      const tick = function () {
        k = Math.min(k + 1, fr.length);
        box.innerHTML = ''; U.heatmap(box, fr.map(function (_, i) { return i < k ? Array.from(r.A[i]) : en.map(function () { return 0; }); }), en, fr.map(function (w, i) { return i < k ? w : '·'; }), { cell: en.length > 12 ? 20 : 28, maxw: 560 });
        out.innerHTML = k < fr.length ? 'Writing word ' + k + ' of ' + fr.length + '…' : 'Done: <b>' + U.esc(r.fr.join(' ')) + '</b> (toy model, 31,109 numbers; the paper’s has tens of millions).';
        if (k >= fr.length) clearInterval(timer);
      };
      tick(); timer = setInterval(tick, 650);
    }
    play();
  };

  // ---------- Ch. 20: Fig. 1 redrawn, driven by the toy ----------
  W.fig1 = function (host) {
    Book.head(host, 'Fig. 1, live', 'After Paper Fig. 1: the decoder is about to write y<sub>t</sub>. Every annotation h<sub>j</sub> (forward and backward state of word j) sends a share α<sub>t,j</sub> to the sum ⊕; line thickness is that share in the trained toy. Move t.');
    const en = BA.split(BA.EX.area), tr = traceOf('search20', BA.EX.area), fr = tr.fr;
    let t = 4;
    const ctr = el('div', { class: 'controls' }, host);
    Book.slider(ctr, 'target position t', 1, fr.length, 1, t, function (v) { t = v; draw(); }, function (v) { return v + ' (' + fr[v - 1] + ')'; });
    const box = el('div', null, host), out = U.out(host);
    function draw() {
      const n = en.length, cw = 70, Wd = n * cw + 40, a = tr.A[t - 1];
      box.innerHTML = ''; const svg = U.svg(box, Wd, 330, 560);
      const sx = Wd / 2;
      U.box(svg, sx - 120, 14, 70, 28, { t: 's(t−1)', s: 12, fill: U.rgba(C.purple, 0.15) }); U.box(svg, sx + 50, 14, 70, 28, { t: 's(t)', s: 12, fill: U.rgba(C.purple, 0.15) });
      U.arrow(svg, sx - 50, 28, sx + 50, 28, { color: C.purple });
      U.text(svg, sx - 85, 60, 'y(t−1) = ' + (t > 1 ? fr[t - 2] : 'start'), { s: 11 }); U.text(svg, sx + 85, 60, 'y(t) = ' + fr[t - 1], { s: 12, b: true, c: C.teal });
      Book.svg('circle', { cx: sx, cy: 100, r: 15, fill: U.rgba(C.orange, 0.2), stroke: C.orange }, svg); U.text(svg, sx, 105, '+', { s: 16, b: true });
      U.arrow(svg, sx, 85, sx + 10, 44, { color: C.orange });
      for (let j = 0; j < n; j++) {
        const x = 20 + j * cw + cw / 2;
        Book.svg('line', { x1: x, y1: 180, x2: sx, y2: 115, stroke: C.orange, 'stroke-width': 0.4 + 12 * a[j], opacity: 0.25 + 0.75 * a[j] }, svg);
        U.text(svg, x, 172, a[j] >= 0.01 ? a[j].toFixed(2) : '', { s: 10 });
        U.box(svg, x - 26, 182, 52, 22, { t: '→h' + (j + 1), s: 10, fill: U.rgba(C.blue, 0.15) }); U.box(svg, x - 26, 210, 52, 22, { t: '←h' + (j + 1), s: 10, fill: U.rgba(C.red, 0.15) });
        U.box(svg, x - 30, 292, 60, 24, { t: en[j], s: 11, b: a[j] > 0.3 });
        U.arrow(svg, x, 292, x, 234, { color: 'var(--line)' });
      }
      out.innerHTML = 'For y<sub>' + t + '</sub> = “' + fr[t - 1] + '” the largest share goes to “' + en[a.indexOf(Math.max.apply(null, a))] + '” (α = ' + U.f(Math.max.apply(null, a)) + '). The shares always add to 1 (toy RNNsearch-20).';
    }
    draw();
  };

  // ---------- Ch. 21: one context per target word ----------
  W.contextPerWord = function (host) {
    Book.head(host, 'A different context for every word', 'The context vectors the two trained toys hand to their decoders, one row per French word. RNNencdec repeats the same c on every row; RNNsearch builds a new c<sub>i</sub> for each word.');
    const ctr = el('div', { class: 'controls' }, host); let sent = BA.EX.short;
    sentPick(ctr, sent, function (v) { sent = v; draw(); });
    const g = el('div', { class: 'grid2' }, host), a = el('div', null, g), b = el('div', null, g), out = U.out(host);
    function rows(parent, name, title) {
      parent.innerHTML = ''; el('div', { class: 'small', html: '<b>' + title + '</b>' }, parent);
      const tr = traceOf(name, sent), cs = tr.steps.map(function (st) { return BA.v(st.c); });
      tr.fr.forEach(function (w, i) { const r = el('div', { style: 'display:flex;gap:6px;align-items:center' }, parent); el('span', { text: w, style: 'min-width:78px;text-align:right;font:12px var(--font-mono)' }, r); U.strip(el('div', { style: 'flex:1;min-width:0' }, r), cs[i], { cell: 5, max: 1, maxw: 340 }); });
      let s = 0, k = 0; for (let i = 0; i < cs.length; i++) for (let j = i + 1; j < cs.length; j++) { let d = 0; for (let q = 0; q < cs[i].length; q++) d += Math.pow(cs[i][q] - cs[j][q], 2); s += Math.sqrt(d); k++; }
      return k ? s / k : 0;
    }
    function draw() {
      const de = rows(a, 'encdec20', 'toy RNNencdec-20: c (32 numbers)'), ds = rows(b, 'search20', 'toy RNNsearch-20: c_i (64 numbers)');
      out.innerHTML = 'Average distance between two rows: RNNencdec ' + U.f(de) + ', RNNsearch ' + U.f(ds) + ' (toy). The paper: “unlike the existing encoder–decoder approach, here the probability is conditioned on a distinct context vector c<sub>i</sub> for each target word y<sub>i</sub>” (§3.1).';
    }
    draw();
  };

  // ---------- a hand-made, 2-D alignment model for Chs. 22–26 ----------
  // n = 1 (scalar decoder state s), annotations h_j = [→h_j ; ←h_j] in R², n′ = 2.
  const MINI = { words: ['the', 'man', 'sees'], H: [[0.9, 0.2], [-0.3, 0.9], [-0.8, -0.6]], Wa: [[1.5], [-1.0]], Ua: [[1.0, 0.4], [-0.5, 1.2]], va: [1.6, 1.4] };
  MINI.run = function (s, va) {
    va = va || MINI.va;
    const ws = MINI.Wa.map(function (r) { return r[0] * s; });
    const uh = MINI.H.map(function (h) { return MINI.Ua.map(function (r) { return r[0] * h[0] + r[1] * h[1]; }); });
    const pre = uh.map(function (u) { return [u[0] + ws[0], u[1] + ws[1]]; }), th = pre.map(function (p) { return p.map(Math.tanh); });
    const e = th.map(function (q) { return va[0] * q[0] + va[1] * q[1]; }), a = ATT.softmax(e);
    const c = [0, 1].map(function (k) { return MINI.H.reduce(function (z, h, j) { return z + a[j] * h[k]; }, 0); });
    return { ws: ws, uh: uh, pre: pre, th: th, e: Array.from(e), a: Array.from(a), c: c };
  };
  const vec = function (v) { return '(' + v.map(function (x) { return U.f(x); }).join(', ') + ')'; };

  // Ch. 22: the additive score, stage by stage
  W.scoreStepper = function (host) {
    Book.head(host, 'Additive attention, one stage at a time', 'A hand-made alignment model small enough to see: the decoder state s is one number, each annotation h<sub>j</sub> has two (a forward and a backward number), and n′ = 2. Press “Next stage” to compute e<sub>j</sub> = v<sub>a</sub>ᵀ tanh(W<sub>a</sub> s + U<sub>a</sub> h<sub>j</sub>), then the weights and the context. Move s and start again.');
    let s = 0.5, stage = 0;
    const ctr = el('div', { class: 'controls' }, host);
    Book.slider(ctr, 'decoder state s(i−1)', -2, 2, 0.05, s, function (v) { s = v; draw(); }, function (v) { return v.toFixed(2); });
    Book.button(ctr, 'Next stage ▸', function () { stage = Math.min(stage + 1, 6); draw(); });
    Book.button(ctr, 'Show all', function () { stage = 6; draw(); });
    Book.button(ctr, 'Restart', function () { stage = 0; draw(); });
    const box = el('div', null, host), out = U.out(host);
    const names = ['Start: W_a = [[1.5], [−1.0]], U_a = [[1.0, 0.4], [−0.5, 1.2]], v_a = (1.6, 1.4).', '① W_a s(i−1): the decoder state, projected to n′ = 2 numbers. Computed once per target word.', '② U_a h_j: each annotation, projected to n′ = 2 numbers. Does not depend on i, so it is computed once per sentence.', '③ add them: W_a s + U_a h_j.', '④ tanh, number by number: a one-hidden-layer network.', '⑤ e_j = v_aᵀ tanh(…): one score (energy) per source word.', '⑥ α_j = softmax(e)_j (Eq. 6) and c = Σ α_j h_j (Eq. 5).'];
    function draw() {
      const r = MINI.run(s), rows = MINI.words.map(function (w, j) {
        return [w, vec(MINI.H[j]), stage >= 1 ? vec(r.ws) : '', stage >= 2 ? vec(r.uh[j]) : '', stage >= 3 ? vec(r.pre[j]) : '', stage >= 4 ? vec(r.th[j]) : '', stage >= 5 ? '<b>' + U.f(r.e[j]) + '</b>' : '', stage >= 6 ? '<b>' + U.f(r.a[j], 3) + '</b>' : ''];
      });
      box.innerHTML = ''; U.table(box, ['x<sub>j</sub>', 'h<sub>j</sub>', '① W<sub>a</sub>s', '② U<sub>a</sub>h<sub>j</sub>', '③ sum', '④ tanh', '⑤ e<sub>j</sub>', '⑥ α<sub>j</sub>'], rows);
      out.innerHTML = names[stage] + (stage >= 6 ? ' &nbsp; c = ' + vec(r.c) + ': mostly the annotation of “' + MINI.words[r.a.indexOf(Math.max.apply(null, r.a))] + '”.' : '');
    }
    draw();
  };

  // Ch. 22: how the decoder state steers the scores
  W.scoreCurves = function (host) {
    Book.head(host, 'The decoder state steers the search', 'The same hand-made model. As the decoder state s sweeps from −2 to 2, each source word’s energy e<sub>j</sub> (top) and weight α<sub>j</sub> (bottom) change. Different states “ask for” different words. Change v<sub>a</sub> to reshape the curves.');
    let a0 = 1.6, a1 = 1.4, s = 0.5;
    const ctr = el('div', { class: 'controls' }, host);
    Book.slider(ctr, 'v_a[1]', -3, 3, 0.1, a0, function (v) { a0 = v; draw(); }, function (v) { return v.toFixed(1); });
    Book.slider(ctr, 'v_a[2]', -3, 3, 0.1, a1, function (v) { a1 = v; draw(); }, function (v) { return v.toFixed(1); });
    Book.slider(ctr, 'marker s', -2, 2, 0.05, s, function (v) { s = v; draw(); }, function (v) { return v.toFixed(2); });
    const c1 = el('div', null, host), c2 = el('div', null, host), out = U.out(host);
    const cols = [C.blue, C.green, C.purple];
    function draw() {
      const xs = []; for (let v = -2; v <= 2.001; v += 0.05) xs.push(v);
      const R = xs.map(function (v) { return MINI.run(v, [a0, a1]); }), here = MINI.run(s, [a0, a1]);
      U.lines(c1, MINI.words.map(function (w, j) { return { name: 'e for “' + w + '”', color: cols[j], marker: 'none', points: xs.map(function (v, i) { return [v, R[i].e[j]]; }) }; }).concat([{ color: C.orange, points: here.e.map(function (e) { return [s, e]; }), noline: true }]), { xticks: [-2, -1, 0, 1, 2], xlabel: 's(i−1)', height: 180, ymin: -4.5, ymax: 4.5 });
      U.lines(c2, MINI.words.map(function (w, j) { return { name: 'α for “' + w + '”', color: cols[j], marker: 'none', points: xs.map(function (v, i) { return [v, R[i].a[j]]; }) }; }).concat([{ color: C.orange, points: here.a.map(function (a) { return [s, a]; }), noline: true }]), { xticks: [-2, -1, 0, 1, 2], xlabel: 's(i−1)', height: 180, ymin: 0, ymax: 1 });
      out.innerHTML = 'At s = ' + U.f(s) + ': α = ' + vec(here.a) + '. In the real model s has 1,000 numbers and is updated after every French word, so each step can point somewhere new.';
    }
    draw();
  };

  // Ch. 23: energies to weights on the trained toy
  W.attnSoftmax = function (host) {
    Book.head(host, 'Energies into weights, in the trained toy', 'Click a French word (a row). Top: the energies e<sub>ij</sub> of the trained toy RNNsearch-20 for every English word. Bottom: the weights α<sub>ij</sub> after Eq. (6). Small differences in energy become large differences in weight.');
    const ctr = el('div', { class: 'controls' }, host); let sent = BA.EX.area, i = 4;
    sentPick(ctr, sent, function (v) { sent = v; i = 0; draw(); });
    const hm = el('div', null, host), e1 = el('div', null, host), e2 = el('div', null, host), out = U.out(host);
    function draw() {
      const tr = traceOf('search20', sent), en = tr.en; i = Math.min(i, tr.fr.length - 1);
      hm.innerHTML = ''; U.heatmap(hm, tr.A.map(function (r) { return Array.from(r); }), en, tr.fr, { row: i, onCell: function (q) { i = q; draw(); }, cell: en.length > 12 ? 18 : 24, maxw: 520 });
      const e = Array.from(tr.steps[i].e), a = Array.from(tr.A[i]), mn = Math.min.apply(null, e);
      e1.innerHTML = ''; el('div', { class: 'small', text: 'energies e_ij (shifted so the smallest is 0; softmax ignores shifts)' }, e1); U.alphaBars(e1, en, e.map(function (v) { return v - mn; }), { max: Math.max.apply(null, e) - mn || 1, color: C.purple, cw: en.length > 12 ? 40 : 56 });
      e2.innerHTML = ''; el('div', { class: 'small', text: 'weights α_ij = exp(e_ij) / Σ_k exp(e_ik)' }, e2); U.alphaBars(e2, en, a, { max: 1, cw: en.length > 12 ? 40 : 56 });
      out.innerHTML = 'Row “' + tr.fr[i] + '”: largest energy ' + U.f(Math.max.apply(null, e)) + ', next ' + U.f(e.slice().sort(function (p, q) { return q - p; })[1]) + '; weights ' + U.f(Math.max.apply(null, a), 3) + ' and ' + U.f(a.slice().sort(function (p, q) { return q - p; })[1], 3) + ' (toy).';
    }
    draw();
  };

  // Ch. 24: the weighted sum in two dimensions
  W.weightedSum = function (host) {
    Book.head(host, 'The context is a weighted average', 'The three 2-number annotations of the hand-made model, drawn as points. Set three raw weights; they are rescaled to add to 1, and c = Σ α<sub>j</sub> h<sub>j</sub> (orange) moves inside the triangle they span.');
    let w = [1, 3, 0.5];
    const ctr = el('div', { class: 'controls' }, host);
    MINI.words.forEach(function (n, j) { Book.slider(ctr, 'weight for “' + n + '”', 0, 5, 0.1, w[j], function (v) { w[j] = v; draw(); }, function (v) { return v.toFixed(1); }); });
    const box = el('div', null, host), out = U.out(host);
    const cols = [C.blue, C.green, C.purple];
    function draw() {
      const S = w[0] + w[1] + w[2] || 1, a = w.map(function (v) { return v / S; });
      const c = [0, 1].map(function (k) { return MINI.H.reduce(function (z, h, j) { return z + a[j] * h[k]; }, 0); });
      box.innerHTML = ''; const svg = U.svg(box, 280, 260, 280), X = function (v) { return 140 + v * 110; }, Y = function (v) { return 130 - v * 110; };
      Book.svg('line', { x1: 10, x2: 270, y1: 130, y2: 130, stroke: 'var(--line)' }, svg); Book.svg('line', { x1: 140, x2: 140, y1: 10, y2: 250, stroke: 'var(--line)' }, svg);
      Book.svg('polygon', { points: MINI.H.map(function (h) { return X(h[0]) + ',' + Y(h[1]); }).join(' '), fill: U.rgba(C.teal, 0.08), stroke: 'var(--line)' }, svg);
      MINI.H.forEach(function (h, j) { Book.svg('circle', { cx: X(h[0]), cy: Y(h[1]), r: 5 + 10 * a[j], fill: U.rgba(cols[j], 0.6) }, svg); U.text(svg, X(h[0]) + 4, Y(h[1]) - 14, 'h(' + MINI.words[j] + ')', { s: 11, c: cols[j], b: true }); });
      Book.svg('circle', { cx: X(c[0]), cy: Y(c[1]), r: 6, fill: C.orange }, svg); U.text(svg, X(c[0]) + 10, Y(c[1]) + 14, 'c', { s: 13, b: true, c: C.orange, a: 'start' });
      out.innerHTML = 'α = ' + vec(a) + ' → c = ' + a.map(function (q, j) { return U.f(q) + '·' + vec(MINI.H[j]); }).join(' + ') + ' = <b>' + vec(c) + '</b>. One weight near 1 copies one annotation; spread weights blend them.';
    }
    draw();
  };

  // Ch. 25: a full attention step on the trained toy, all 32/64-number vectors visible
  W.attnStepper = function (host) {
    Book.head(host, 'One real attention step', 'The trained toy RNNsearch-20, about to write French word i. Every vector is drawn as a strip of cells (orange positive, blue negative). Read top to bottom: the decoder state is projected, added to each projected annotation, squashed, scored, normalised, and averaged.');
    const ctr = el('div', { class: 'controls' }, host); let sent = BA.EX.area, i = 5;
    sentPick(ctr, sent, function (v) { sent = v; i = 1; slider.max = refFr(BA.split(v)).length + 1; draw(); });
    const slider = Book.slider(ctr, 'French word i', 1, refFr(BA.split(sent)).length + 1, 1, i, function (v) { i = v; draw(); }, function (v) { return v; });
    const box = el('div', null, host), out = U.out(host);
    function draw() {
      const m = BA.model('search20'), tr = traceOf('search20', sent), st = tr.steps[i - 1], en = tr.en, P = m.P, T = new ATT.Tape(false);
      const ws = ATT.lin(T, P, [[m.Wa, st.s]], null).v;
      box.innerHTML = '';
      const line = function (label, v, mx, extra) { const r = el('div', { style: 'display:flex;gap:8px;align-items:center;margin:2px 0' }, box); el('span', { html: label, style: 'min-width:150px;text-align:right;font:12px var(--font-ui)' }, r); U.strip(el('div', { style: 'flex:1;min-width:0' }, r), Array.from(v), { cell: 8, max: mx || 1, maxw: 520 }); if (extra) el('span', { html: extra, style: 'font:12px var(--font-mono);min-width:96px' }, r); };
      line('s<sub>i−1</sub> (32)', st.s.v, 1); line('W<sub>a</sub> s<sub>i−1</sub> (32)', ws, 2);
      el('div', { class: 'small', html: 'for each English word j: tanh(W<sub>a</sub>s<sub>i−1</sub> + U<sub>a</sub>h<sub>j</sub>) (32 numbers), then e<sub>ij</sub> = v<sub>a</sub>ᵀ(…) and α<sub>ij</sub>', style: 'margin-top:6px' }, box);
      en.forEach(function (w, j) { const th = Array.from(tr.enc.uh[j].v).map(function (u, k) { return Math.tanh(u + ws[k]); }); line('“' + U.esc(w) + '”', th, 1, 'e = ' + U.f(st.e[j]) + '<br>α = <b>' + U.f(st.alpha[j], 3) + '</b>'); });
      line('c<sub>i</sub> = Σ α<sub>ij</sub>h<sub>j</sub> (64)', st.c.v, 1);
      const top = Array.from(st.p).map(function (p, k) { return [p, k]; }).sort(function (a, b) { return b[0] - a[0]; }).slice(0, 3);
      out.innerHTML = 'Predicted word ' + i + ': ' + top.map(function (q) { return '“' + TOY.tgt.words[q[1]] + '” ' + U.f(q[0], 3); }).join(', ') + ' (correct: “' + tr.fr[i - 1] + '”). Rows with similar tanh patterns get similar energies; v<sub>a</sub> decides which pattern scores high (toy).';
    }
    draw();
  };

  // Ch. 26: the context as an expectation, estimated by sampling
  W.expectedAnnot = function (host) {
    Book.head(host, 'An average over possible alignments', 'Treat α as probabilities: “target word i comes from source word j with probability α<sub>j</sub>”. Draw a source word at random with those probabilities, many times, and average the annotations you drew. The running average (purple) approaches c = Σ α<sub>j</sub> h<sub>j</sub> (orange).');
    let s = -0.4, n = 0, sum = [0, 0], path = [], timer = null;
    const ctr = el('div', { class: 'controls' }, host);
    Book.slider(ctr, 'decoder state s (sets α)', -2, 2, 0.05, s, function (v) { s = v; reset(); }, function (v) { return v.toFixed(2); });
    Book.button(ctr, 'Draw 1', function () { draw1(1); }); Book.button(ctr, 'Draw 100', function () { draw1(100); }); Book.button(ctr, 'Reset', reset);
    const g = el('div', { class: 'grid2' }, host), a = el('div', null, g), b = el('div', null, g), out = U.out(host);
    const r = ATT.rng(8), cols = [C.blue, C.green, C.purple];
    let counts = [0, 0, 0];
    function reset() { n = 0; sum = [0, 0]; path = []; counts = [0, 0, 0]; draw(); }
    function draw1(k) { const R = MINI.run(s); for (let q = 0; q < k; q++) { let u = r(), j = 0; while (j < 2 && u > R.a[j]) { u -= R.a[j]; j++; } counts[j]++; n++; sum[0] += MINI.H[j][0]; sum[1] += MINI.H[j][1]; path.push([sum[0] / n, sum[1] / n]); } draw(); }
    function draw() {
      const R = MINI.run(s);
      a.innerHTML = ''; const svg = U.svg(a, 260, 240, 260), X = function (v) { return 130 + v * 105; }, Y = function (v) { return 120 - v * 105; };
      MINI.H.forEach(function (h, j) { Book.svg('circle', { cx: X(h[0]), cy: Y(h[1]), r: 6, fill: cols[j] }, svg); U.text(svg, X(h[0]), Y(h[1]) - 10, MINI.words[j] + ' (α ' + R.a[j].toFixed(2) + ')', { s: 10.5, c: cols[j] }); });
      if (path.length) Book.svg('polyline', { points: path.map(function (p) { return X(p[0]) + ',' + Y(p[1]); }).join(' '), fill: 'none', stroke: C.purple, 'stroke-width': 1.2, opacity: 0.8 }, svg);
      Book.svg('circle', { cx: X(R.c[0]), cy: Y(R.c[1]), r: 7, fill: 'none', stroke: C.orange, 'stroke-width': 3 }, svg);
      const err = n ? Math.hypot(sum[0] / n - R.c[0], sum[1] / n - R.c[1]) : null;
      b.innerHTML = ''; Book.chart.bars(b, MINI.words.map(function (w, j) { return { label: w, value: n ? counts[j] / n : 0, note: n ? U.f(counts[j] / n, 2) + ' (α ' + U.f(R.a[j], 2) + ')' : '', color: cols[j] }; }), { max: 1, height: 200 });
      out.innerHTML = n ? n + ' draws. Running average ' + vec([sum[0] / n, sum[1] / n]) + ', exact expectation c = ' + vec(R.c) + ', distance ' + U.f(err, 3) + '. The model never samples: it computes the expectation directly, which is cheaper and smooth.' : 'No draws yet. c = ' + vec(R.c) + '.';
    }
    draw();
  };

  // Ch. 27: soft attention has a gradient, hard attention does not
  W.softGrad = function (host) {
    Book.head(host, 'Why soft search can be trained', 'Two source annotations with values h₁ = 1 and h₂ = −1 (one number each); the correct context is 0.6. A score difference θ decides the attention. Soft: c = σ(θ)·h₁ + (1 − σ(θ))·h₂. Hard: c = h₁ if θ > 0, else h₂. Loss = (c − 0.6)². Drag θ and compare the slopes that gradient descent would follow.');
    let th = -1.5;
    const ctr = el('div', { class: 'controls' }, host);
    Book.slider(ctr, 'θ = e₁ − e₂', -5, 5, 0.05, th, function (v) { th = v; draw(); }, function (v) { return v.toFixed(2); });
    Book.button(ctr, 'Take 10 soft gradient steps', function () { for (let k = 0; k < 10; k++) { const a = sg(th), c = 2 * a - 1; th -= 1.5 * 2 * (c - 0.6) * 2 * a * (1 - a); } draw(); });
    const ch = el('div', null, host), out = U.out(host);
    function sg(x) { return 1 / (1 + Math.exp(-x)); }
    function draw() {
      const xs = []; for (let v = -5; v <= 5.001; v += 0.05) xs.push(v);
      const soft = function (v) { return Math.pow(2 * sg(v) - 1 - 0.6, 2); }, hard = function (v) { return Math.pow((v > 0 ? 1 : -1) - 0.6, 2); };
      U.lines(ch, [{ name: 'soft attention loss', color: C.teal, marker: 'none', points: xs.map(function (v) { return [v, soft(v)]; }) }, { name: 'hard attention loss', color: C.red, marker: 'none', dash: '5 4', points: xs.map(function (v) { return [v, hard(v)]; }) }, { color: C.orange, points: [[th, soft(th)], [th, hard(th)]], noline: true, r: 5 }], { ymin: 0, ymax: 2.7, xticks: [-4, -2, 0, 2, 4], xlabel: 'θ', height: 220 });
      const a = sg(th), gs = 2 * (2 * a - 1 - 0.6) * 2 * a * (1 - a);
      out.innerHTML = 'Soft: α₁ = ' + U.f(a, 3) + ', c = ' + U.f(2 * a - 1, 3) + ', slope dLoss/dθ = <b>' + U.f(gs, 4) + '</b>. Hard: slope 0 everywhere (except a jump at 0), so gradient descent gets no hint which way to move. The best soft setting, α₁ = 0.8, even blends the two words.';
    }
    draw();
  };

  // Ch. 28: the decoder's gated unit with the context
  W.decGru = function (host) {
    Book.head(host, 'Where the context enters the decoder', 'The trained toy decoder after writing French word i. Its update gate z<sub>i</sub> and reset gate r<sub>i</sub> (32 numbers each), and the size of the three inputs to its candidate state: the previous word W E y, the old state U[r ∘ s], and the context C c<sub>i</sub>.');
    const ctr = el('div', { class: 'controls' }, host); let sent = BA.EX.area, i = 3;
    sentPick(ctr, sent, function (v) { sent = v; i = 1; sl.max = refFr(BA.split(v)).length; draw(); });
    const sl = Book.slider(ctr, 'after French word i', 1, refFr(BA.split(sent)).length, 1, i, function (v) { i = v; draw(); }, function (v) { return v; });
    const box = el('div', null, host), bars = el('div', null, host), out = U.out(host);
    function draw() {
      const m = BA.model('search20'), tr = traceOf('search20', sent), st = tr.steps[i - 1], g = st.next, D = m.D, P = m.P, T = new ATT.Tape(false);
      const ey = ATT.emb(T, P, m.Et, TOY.tgt.idx[tr.fr[i - 1]]);
      const pw = norm(ATT.lin(T, P, [[D.W, ey]], null).v), ps = norm(ATT.lin(T, P, [[D.U, ATT.mul(T, g.r, st.s)]], null).v), pc = norm(ATT.lin(T, P, [[D.C, st.c]], null).v);
      box.innerHTML = '';
      [['update gate z', g.z.v], ['reset gate r', g.r.v], ['candidate s̃', g.hc.v], ['new state s', g.h.v]].forEach(function (q) { const r = el('div', { style: 'display:flex;gap:8px;align-items:center' }, box); el('span', { text: q[0], style: 'min-width:110px;text-align:right;font:12px var(--font-ui)' }, r); U.strip(el('div', { style: 'flex:1;min-width:0' }, r), Array.from(q[1]), { cell: 11, max: 1, maxw: 380 }); });
      U.hbars(bars, [{ label: '‖W E y_i‖ (the word)', value: pw, note: U.f(pw), color: C.blue }, { label: '‖U [r ∘ s]‖ (the past)', value: ps, note: U.f(ps), color: C.purple }, { label: '‖C c_i‖ (the context)', value: pc, note: U.f(pc), color: C.orange }], { labelW: 200, width: 560 });
      const zm = Array.from(g.z.v).reduce(function (a, b) { return a + b; }, 0) / 32;
      out.innerHTML = 'After “' + tr.fr[i - 1] + '”: average update gate ' + U.f(zm) + '. All three inputs feed the candidate s̃<sub>i</sub>, and C<sub>z</sub>c<sub>i</sub>, C<sub>r</sub>c<sub>i</sub> also feed the two gates (toy).';
    }
    draw();
  };

  // Ch. 28: the decoder's first state
  W.s0Demo = function (host) {
    Book.head(host, 'Where the decoder starts', 'RNNsearch starts its decoder at s₀ = tanh(W<sub>s</sub> ←h₁): the backward reader’s state at the first word, which has read the whole sentence from the end. The first attention row α₁ is computed from s₀. Change the last English word and watch ←h₁ (and so s₀) change.');
    const inp = el('input', { type: 'text', value: BA.EX.man, style: 'width:100%;max-width:460px;font:14px var(--font-mono)' }, host);
    const box = el('div', null, host), out = U.out(host);
    inp.addEventListener('input', draw);
    function draw() {
      const en = BA.split(inp.value), ref = TOY.translate(en); box.innerHTML = '';
      if (ref.error) { out.innerHTML = U.esc(ref.error) + '.'; return; }
      const m = BA.model('search20'), tr = BA.trace(m, en, ref.fr);
      [['←h₁ (32)', tr.enc.bw[0].v], ['s₀ = tanh(W_s ←h₁)', tr.enc.s0.v]].forEach(function (q) { const r = el('div', { style: 'display:flex;gap:8px;align-items:center' }, box); el('span', { text: q[0], style: 'min-width:150px;text-align:right;font:12px var(--font-ui)' }, r); U.strip(el('div', { style: 'flex:1;min-width:0' }, r), Array.from(q[1]), { cell: 11, max: 1, maxw: 380 }); });
      el('div', { class: 'small', text: 'first attention row α₁ (for “' + tr.fr[0] + '”):' }, box);
      U.alphaBars(box, en, Array.from(tr.A[0]), { max: 1, cw: en.length > 12 ? 40 : 56 });
      out.innerHTML = 'The paper: “The initial hidden state s₀ is computed by s₀ = tanh(W<sub>s</sub>←h₁)” (App. A.2.2). GroundHog takes the last n numbers of the first annotation, which are exactly ←h₁ (encdec.py L1064).';
    }
    draw();
  };

  // Ch. 29: the maxout deep output
  W.maxoutDemo = function (host) {
    Book.head(host, 'The deep output: maxout, then softmax', 'At French word i the trained toy forms t̃<sub>i</sub> = U<sub>o</sub>s<sub>i−1</sub> + V<sub>o</sub>E y<sub>i−1</sub> + C<sub>o</sub>c<sub>i</sub> (2l = 32 numbers). Maxout keeps the larger of each pair (l = 16 numbers), and W<sub>o</sub> turns them into one score per French word.');
    const ctr = el('div', { class: 'controls' }, host); let sent = BA.EX.man, i = 1;
    sentPick(ctr, sent, function (v) { sent = v; i = 1; sl.max = refFr(BA.split(v)).length + 1; draw(); });
    const sl = Book.slider(ctr, 'French word i', 1, refFr(BA.split(sent)).length + 1, 1, i, function (v) { i = v; draw(); }, function (v) { return v; });
    const box = el('div', { class: 'scroll-x' }, host), bars = el('div', null, host), out = U.out(host);
    function draw() {
      const tr = traceOf('search20', sent), st = tr.steps[i - 1], tt = st.tt.v, t = st.t.v;
      const S = function (a, b, c) { return Book.svg(a, b, c); };
      box.innerHTML = ''; const cw = 26, svg = S('svg', { viewBox: '0 0 ' + (16 * 2 * cw + 20) + ' 120', style: 'width:100%;min-width:560px' }, box);
      for (let j = 0; j < 16; j++) {
        for (let q = 0; q < 2; q++) { const k = 2 * j + q, x = 10 + k * cw, win = st.t.win[j] === k; S('rect', { x: x + 1, y: 10, width: cw - 2, height: 30, rx: 3, fill: U.heat(Math.max(-1, Math.min(1, tt[k] / 3))), stroke: win ? C.orange : 'var(--line)', 'stroke-width': win ? 2.5 : 0.6 }, svg); U.text(svg, x + cw / 2, 30, tt[k].toFixed(1), { s: 8.5 }); }
        const x = 10 + 2 * j * cw + cw; S('rect', { x: x - cw / 2 + 1, y: 70, width: cw - 2, height: 30, rx: 3, fill: U.heat(Math.max(-1, Math.min(1, t[j] / 3))), stroke: C.orange }, svg); U.text(svg, x, 90, t[j].toFixed(1), { s: 8.5 });
        U.arrow(svg, x, 42, x, 68, { color: 'var(--muted)', head: 4 });
      }
      U.text(svg, 4, 8, '', {});
      const top = Array.from(st.p).map(function (p, k) { return [p, k]; }).sort(function (a, b) { return b[0] - a[0]; }).slice(0, 5);
      U.hbars(bars, top.map(function (q) { return { label: TOY.tgt.words[q[1]], value: q[0], note: U.f(q[0], 3), color: TOY.tgt.words[q[1]] === tr.fr[i - 1] ? C.teal : C.grey }; }), { labelW: 110, max: 1.1, width: 520 });
      out.innerHTML = 'Top row: t̃ (32). Orange frames mark each pair’s winner; bottom row: t = maxout(t̃) (16). Bars: the 5 most probable words after softmax(W<sub>o</sub>t). Correct word: “' + tr.fr[i - 1] + '” (toy).';
    }
    draw();
  };

  // Ch. 30: the whole model on one sentence
  W.fullTrace = function (host) {
    Book.head(host, 'The whole RNNsearch, traced', 'Type a toy sentence. The trained toy RNNsearch-20 translates it with beam search (5). For every French word: the source word it attended to most, the attention share, and its probability. Click a row of the matrix to see the whole α row.');
    const inp = el('input', { type: 'text', value: BA.EX.area, style: 'width:100%;max-width:520px;font:14px var(--font-mono)' }, host);
    const g = el('div', { class: 'grid2' }, host), a = el('div', null, g), b = el('div', null, g), out = U.out(host);
    inp.addEventListener('input', draw);
    function draw() {
      a.innerHTML = ''; b.innerHTML = '';
      const en = BA.split(inp.value), ref = TOY.translate(en);
      if (ref.error) { out.innerHTML = U.esc(ref.error) + '.'; return; }
      const m = BA.model('search20'), r = BA.say(m, en, 5), fr = r.fr.concat(['<end>']), pr = BA.wordProbs(m, en, r.fr);
      U.heatmap(a, r.A.map(function (q) { return Array.from(q); }), en, fr, { cell: en.length > 12 ? 17 : 24, maxw: 480 });
      U.table(b, ['i', 'French', 'looks at', 'α', 'p'], fr.map(function (w, i) { const q = Array.from(r.A[i]), j = q.indexOf(Math.max.apply(null, q)); return [i + 1, '<b>' + U.esc(w) + '</b>', U.esc(en[j]), U.f(q[j], 2), U.f(pr[i], 3)]; }));
      const ok = r.fr.join(' ') === ref.fr.join(' ');
      out.innerHTML = (ok ? '✓ matches the toy language’s French.' : '✗ differs from the toy language’s French: <b>' + U.esc(ref.fr.join(' ')) + '</b>.') + ' −log p of the whole translation = ' + U.f(r.cost, 3) + ' (toy). Try more than 20 words, beyond what the toy was trained on.';
    }
    draw();
  };

  // Ch. 31: RNNencdec vs RNNsearch, block by block
  W.twoModels = function (host) {
    Book.head(host, 'Two models, one recipe', 'The weight blocks of the two toy models, with their shapes. RNNsearch adds a backward encoder and an alignment model, and its context is twice as long (2n). Fixing c<sub>i</sub> = →h<sub>Tx</sub> turns it into RNNencdec (App. A.2.2).');
    const box = el('div', null, host), out = U.out(host);
    const e = BA.fresh('encdec'), s = BA.fresh('search');
    const group = function (name) { return /^f\./.test(name) ? 'forward encoder GRU' : /^b\./.test(name) ? 'backward encoder GRU' : /^d\./.test(name) ? 'decoder GRU' : /^(Wa|Ua|va)$/.test(name) ? 'alignment model' : /^(Es|Et)$/.test(name) ? 'word embeddings' : /^(Ws|bs)$/.test(name) ? 'initial state' : 'deep output'; };
    const sum = function (m) { const g = {}; m.P.list.forEach(function (b) { const k = group(b.name); g[k] = (g[k] || 0) + b.r * b.c; }); return g; };
    const ge = sum(e), gs = sum(s), keys = ['word embeddings', 'forward encoder GRU', 'backward encoder GRU', 'initial state', 'alignment model', 'decoder GRU', 'deep output'];
    U.table(box, ['part', 'toy RNNencdec', 'toy RNNsearch', 'what changes'], keys.map(function (k) {
      const why = { 'backward encoder GRU': 'new: reads right to left', 'alignment model': 'new: W_a (n′×n), U_a (n′×2n), v_a (n′)', 'decoder GRU': 'C, C_z, C_r read a 2n-long c_i instead of n', 'deep output': 'C_o reads 2n instead of n', 'initial state': 'from ←h₁ instead of →h_Tx' }[k] || 'same';
      return [k, ge[k] ? U.int(ge[k]) : '—', U.int(gs[k]), why];
    }).concat([['<b>total</b>', '<b>' + U.int(e.count()) + '</b>', '<b>' + U.int(s.count()) + '</b>', '']]));
    out.innerHTML = 'Toy sizes: m = 16, n = n′ = 32, l = 16, ' + TOY.src.size + ' English and ' + TOY.tgt.size + ' French words; counts include biases. Both are trained with the same procedure and data, as in the paper (§4).';
  };

  // Ch. 32: what attention costs
  W.costCalc = function (host) {
    Book.head(host, 'Counting the work', 'Multiply–adds for translating one sentence pair, computed from the shapes in App. A.2. The alignment model runs T<sub>x</sub> × T<sub>y</sub> times; precomputing U<sub>a</sub>h<sub>j</sub> once per sentence removes most of its cost.');
    const o = { Tx: 30, Ty: 30, n: 1000, m: 620, l: 500, na: 1000, K: 30000 };
    const ctr = el('div', { class: 'controls' }, host);
    Book.slider(ctr, 'T_x (source words)', 5, 100, 1, o.Tx, function (v) { o.Tx = v; draw(); }, function (v) { return v; });
    Book.slider(ctr, 'T_y (target words)', 5, 100, 1, o.Ty, function (v) { o.Ty = v; draw(); }, function (v) { return v; });
    Book.select(ctr, 'size', [{ value: 'paper', label: 'paper (n = 1000)' }, { value: 'toy', label: 'toy (n = 32)' }], 'paper', function (v) { Object.assign(o, v === 'toy' ? { n: 32, m: 16, l: 16, na: 32, K: 69 } : { n: 1000, m: 620, l: 500, na: 1000, K: 30000 }); draw(); });
    const ch = el('div', null, host), out = U.out(host);
    function draw() {
      const n = o.n, m = o.m, l = o.l, na = o.na, Tx = o.Tx, Ty = o.Ty;
      const enc = 2 * Tx * 3 * (n * m + n * n), dec = Ty * 3 * (n * m + n * n + n * 2 * n), out_ = Ty * (2 * l * (n + m + 2 * n) + o.K * l);
      const attPre = Tx * na * 2 * n + Ty * (na * n + Tx * na + Tx * 2 * n), attNo = Ty * (na * n + Tx * na * 2 * n + Tx * na + Tx * 2 * n);
      const rows = [['encoder (both directions)', enc, C.blue], ['decoder GRU', dec, C.purple], ['deep output + softmax', out_, C.grey], ['attention, U_a h_j precomputed', attPre, C.teal], ['attention, recomputed every step', attNo, C.red]];
      U.hbars(ch, rows.map(function (r) { return { label: r[0], value: r[1] / 1e6, note: U.f(r[1] / 1e6, 1) + ' M', color: r[2] }; }), { labelW: 230, width: 640 });
      out.innerHTML = 'α is computed for ' + U.int(Tx * Ty) + ' (i, j) pairs. Precomputing saves ' + U.f(100 * (1 - attPre / attNo), 1) + '% of the attention work. Doubling both lengths multiplies the attention work by about 4 but the rest by 2: the drawback the paper names in §6.1.';
    }
    draw();
  };

  // Ch. 33: parameter count of the paper's model from App. A.2's shapes
  W.paramCount = function (host) {
    Book.head(host, 'How many numbers in the paper’s RNNsearch?', 'Our count from the matrix shapes of App. A.2 (biases omitted, as in the paper). The paper does not state a total. Change the sizes to see what dominates.');
    const o = { n: 1000, m: 620, l: 500, na: 1000, K: 30000 };
    const ctr = el('div', { class: 'controls' }, host);
    [['n', 'hidden units n', 100, 2000, 100], ['m', 'embedding m', 100, 1000, 20], ['l', 'maxout units l', 100, 1000, 50], ['na', 'alignment units n′', 100, 2000, 100], ['K', 'vocabulary K (each side)', 5000, 100000, 5000]].forEach(function (q) { Book.slider(ctr, q[1], q[2], q[3], q[4], o[q[0]], function (v) { o[q[0]] = v; draw(); }, function (v) { return U.int(v); }); });
    const ch = el('div', null, host), out = U.out(host);
    function draw() {
      const n = o.n, m = o.m, l = o.l, na = o.na, K = o.K;
      const rows = [['source embeddings Ē (m×K_x)', m * K], ['forward + backward encoder GRUs', 2 * (3 * n * m + 3 * n * n)], ['target embeddings E (m×K_y)', m * K], ['decoder GRU (W, U, C and gates)', 3 * n * m + 3 * n * n + 3 * n * 2 * n], ['initial state W_s', n * n], ['alignment W_a, U_a, v_a', na * n + na * 2 * n + na], ['deep output U_o, V_o, C_o', 2 * l * n + 2 * l * m + 2 * l * 2 * n], ['output W_o (K_y×l)', K * l]];
      const tot = rows.reduce(function (a, r) { return a + r[1]; }, 0);
      U.hbars(ch, rows.map(function (r) { return { label: r[0], value: r[1] / 1e6, note: U.f(r[1] / 1e6, 2) + ' M', color: /alignment/.test(r[0]) ? C.orange : C.teal }; }), { labelW: 260, width: 660 });
      out.innerHTML = 'Total ≈ <b>' + U.f(tot / 1e6, 1) + ' million</b> numbers (our count; paper sizes n = 1000, m = 620, l = 500, n′ = 1000, K = 30,000, App. A.2.3 and §4.1). The alignment model itself is only ' + U.f(100 * (na * 3 * n + na) / tot, 1) + '% of it.';
    }
    draw();
  };
})();
