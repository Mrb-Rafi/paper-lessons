/* Part II widgets (reading a sentence): rnnStepper, vanish, gateIdea, gruStepper, resetDemo, gruGrad, birnnDiagram, birnnViewer, annotProbe. */
(function () {
  'use strict';
  const Book = window.Book, W = Book.widgets, el = Book.el, U = window.BU, C = U.C;
  const sg = function (x) { return 1 / (1 + Math.exp(-x)); };

  // Ch. 9: a 2-unit tanh RNN reading a sentence
  W.rnnStepper = function (host) {
    Book.head(host, 'An RNN reads one word at a time', 'A recurrent network with a 2-number state h. At each word it mixes the word’s vector x<sub>t</sub> with its own previous state h<sub>t−1</sub>, using the same weights every time: h<sub>t</sub> = tanh(W x<sub>t</sub> + U h<sub>t−1</sub>). Step through; the dot traces the state.');
    const vec = { the: [0.2, 0.1], cat: [1.2, -0.4], dog: [-0.9, 1.0], sees: [0.3, 0.9], green: [-0.8, -0.6], tree: [0.9, 1.1], '.': [0, -1] };
    const sents = ['the cat sees the dog .', 'the dog sees the cat .', 'the green tree sees the cat .'];
    const Wm = [[1.1, 0.2], [-0.3, 1.0]], Um = [[0.6, -0.5], [0.5, 0.6]];
    let sent = sents[0], t = 0;
    const ctr = el('div', { class: 'controls' }, host);
    Book.select(ctr, 'sentence', sents, sent, function (v) { sent = v; t = 0; draw(); });
    Book.button(ctr, 'Step ▸', function () { t = Math.min(t + 1, BA.split(sent).length); draw(); });
    Book.button(ctr, 'Reset', function () { t = 0; draw(); });
    const g = el('div', { class: 'grid2' }, host), a = el('div', null, g), b = el('div', null, g), out = U.out(host);
    function run(s) { const ws = BA.split(s); let h = [0, 0]; const H = [h]; ws.forEach(function (w) { const x = vec[w]; h = [0, 1].map(function (i) { return Math.tanh(Wm[i][0] * x[0] + Wm[i][1] * x[1] + Um[i][0] * h[0] + Um[i][1] * h[1]); }); H.push(h); }); return H; }
    function draw() {
      const ws = BA.split(sent), H = run(sent);
      a.innerHTML = ''; U.words(a, ws.map(function (w, i) { return { w: w, style: i < t ? 'background:var(--accent-soft)' : i === t ? 'outline:2px solid var(--accent)' : 'opacity:.5' }; }), 'read');
      const svg = U.svg(a, 260, 230), X = function (v) { return 130 + v * 100; }, Y = function (v) { return 115 - v * 100; };
      Book.svg('rect', { x: 30, y: 15, width: 200, height: 200, fill: 'none', stroke: 'var(--line)' }, svg);
      U.text(svg, 130, 228, 'h[1]', { s: 11 }); U.text(svg, 14, 118, 'h[2]', { s: 11 });
      const other = run(sents[(sents.indexOf(sent) + 1) % sents.length]);
      Book.svg('polyline', { points: other.map(function (h) { return X(h[0]) + ',' + Y(h[1]); }).join(' '), fill: 'none', stroke: 'var(--line)', 'stroke-dasharray': '4 3' }, svg);
      Book.svg('polyline', { points: H.slice(0, t + 1).map(function (h) { return X(h[0]) + ',' + Y(h[1]); }).join(' '), fill: 'none', stroke: C.teal, 'stroke-width': 2 }, svg);
      H.slice(0, t + 1).forEach(function (h, i) { Book.svg('circle', { cx: X(h[0]), cy: Y(h[1]), r: i === t ? 6 : 3.5, fill: i === t ? C.orange : C.teal }, svg); if (i) U.text(svg, X(h[0]) + 8, Y(h[1]) - 6, ws[i - 1], { s: 10, a: 'start' }); });
      b.innerHTML = ''; const rows = [];
      for (let i = 1; i <= t; i++) rows.push(['t = ' + i, ws[i - 1], '(' + vec[ws[i - 1]].map(function (v) { return U.f(v, 1); }).join(', ') + ')', '(' + H[i].map(function (v) { return U.f(v); }).join(', ') + ')']);
      U.table(b, ['step', 'word', 'x<sub>t</sub>', 'h<sub>t</sub>'], rows.length ? rows : [['—', '', '', '(0, 0)']]);
      out.innerHTML = t === ws.length ? 'The final state (' + H[t].map(function (v) { return U.f(v); }).join(', ') + ') depends on every word <em>and their order</em>: the dashed path is a different sentence. The same two small matrices W and U, reused at every step, handle a sentence of any length.' : 'h starts at (0, 0). Step ' + t + ' of ' + ws.length + '.';
    }
    draw();
  };

  // Ch. 10: vanishing / exploding gradient in a 1-unit tanh RNN
  W.vanish = function (host) {
    Book.head(host, 'How much does the last state feel the first word?', 'A 1-unit tanh RNN, h<sub>t</sub> = tanh(u·h<sub>t−1</sub> + x<sub>t</sub>), reads 60 random inputs. The curve is |∂h<sub>t</sub>/∂h<sub>1</sub>|: how strongly a nudge at step 1 still moves the state at step t (log scale). It is a product of one factor per step.');
    let u = 0.9, amp = 0.5, seed = 1;
    const ctr = el('div', { class: 'controls' }, host);
    Book.slider(ctr, 'recurrent weight u', 0.2, 3, 0.05, u, function (v) { u = v; draw(); }, function (v) { return v.toFixed(2); });
    Book.slider(ctr, 'input size', 0, 2, 0.1, amp, function (v) { amp = v; draw(); }, function (v) { return v.toFixed(1); });
    Book.button(ctr, 'New inputs', function () { seed++; draw(); });
    const ch = el('div', null, host), out = U.out(host);
    function draw() {
      const r = ATT.rng(seed), pts = []; let h = 0, d = 1;
      for (let t = 1; t <= 60; t++) { const pre = u * h + amp * (2 * r() - 1); const hn = Math.tanh(pre); if (t > 1) d *= u * (1 - hn * hn); h = hn; pts.push([t, Math.max(1e-30, Math.abs(d))]); }
      U.logLines(ch, [{ name: '|∂h_t / ∂h_1|', color: C.purple, points: pts, marker: 'none' }], { ymin: 1e-20, ymax: 1e4, xticks: [1, 10, 20, 30, 40, 50, 60], xlabel: 'step t', height: 230 });
      out.innerHTML = 'Each step multiplies by u · tanh′ = u·(1 − h²). After 59 steps: ' + (d < 1e-30 ? '< 10⁻³⁰' : d.toExponential(1)) + '. ' + (u < 1.2 ? 'Factors below 1: the signal <b>vanishes</b>, so the first word cannot teach the network anything about step 60.' : 'With large u the state saturates (h ≈ ±1, slope ≈ 0) or, briefly, factors exceed 1: unstable.');
    }
    draw();
  };

  // Ch. 11: a gate interpolates between keeping and overwriting
  W.gateIdea = function (host) {
    Book.head(host, 'A gate decides how much to overwrite', 'A memory m is updated at every step with a new random proposal p: m ← (1 − z)·m + z·p. The gate z is between 0 and 1. The orange line is how much of the very first value is still in the memory.');
    let z = 0.1;
    const ctr = el('div', { class: 'controls' }, host);
    Book.slider(ctr, 'gate z', 0, 1, 0.01, z, function (v) { z = v; draw(); }, function (v) { return v.toFixed(2); });
    const ch = el('div', null, host), out = U.out(host);
    function draw() {
      const r = ATT.rng(3), mem = [], keep = []; let m = 1, k = 1;
      for (let t = 0; t <= 40; t++) { mem.push([t, m]); keep.push([t, k]); const p = 2 * r() - 1; m = (1 - z) * m + z * p; k *= (1 - z); }
      U.lines(ch, [{ name: 'memory m', color: C.teal, points: mem, marker: 'none' }, { name: 'share of the first value, (1 − z)^t', color: C.orange, points: keep, marker: 'none', dash: '5 4' }], { ymin: -1, ymax: 1.05, xticks: [0, 10, 20, 30, 40], xlabel: 'step', height: 220 });
      out.innerHTML = 'After 20 steps, (1 − z)²⁰ = ' + U.f(Math.pow(1 - z, 20), 4) + ' of the first value survives. z near 0 keeps the past; z near 1 follows the newest input. A real gate computes its own z at every step, for every number in the state.';
    }
    draw();
  };

  // Ch. 12: a one-unit GRU, fully exposed
  W.gruStepper = function (host) {
    Book.head(host, 'The gated hidden unit, step by step', 'A one-number GRU with the equations of App. A.1.1. Inputs arrive one per step. Adjust the six weights; the table shows the update gate z, the reset gate r, the candidate h̃ and the new state h at every step.');
    const P = { w: 1.5, u: 1.0, wz: 2.0, uz: 0, bz: -1.5, wr: 0, ur: 0, br: 2 };
    const xs = [1, 0, 0, 0, -1, 0, 0, 0];
    const ctr = el('div', { class: 'controls' }, host);
    [['w', 'W (input → h̃)'], ['u', 'U (old h → h̃)'], ['wz', 'W_z (input → z)'], ['bz', 'b_z (bias of z)'], ['wr', 'W_r (input → r)'], ['br', 'b_r (bias of r)']].forEach(function (k) { Book.slider(ctr, k[1], -4, 4, 0.1, P[k[0]], function (v) { P[k[0]] = v; draw(); }, function (v) { return v.toFixed(1); }); });
    const box = el('div', null, host), ch = el('div', null, host), out = U.out(host);
    function draw() {
      let h = 0; const rows = [], hs = [[0, 0]], zs = [];
      xs.forEach(function (x, i) {
        const z = sg(P.wz * x + P.uz * h + P.bz), r = sg(P.wr * x + P.ur * h + P.br), hc = Math.tanh(P.w * x + P.u * r * h), hn = (1 - z) * h + z * hc;
        rows.push([i + 1, U.f(x, 1), U.f(z), U.f(r), U.f(hc), U.f(h), '<b>' + U.f(hn) + '</b>']); h = hn; hs.push([i + 1, h]); zs.push([i + 1, z]);
      });
      box.innerHTML = ''; U.table(box, ['step', 'x', 'z = σ(W<sub>z</sub>x + U<sub>z</sub>h + b<sub>z</sub>)', 'r = σ(W<sub>r</sub>x + U<sub>r</sub>h + b<sub>r</sub>)', 'h̃ = tanh(Wx + U(r·h))', 'old h', 'new h = (1−z)h + z h̃'], rows);
      U.lines(ch, [{ name: 'state h', color: C.teal, points: hs }, { name: 'update gate z', color: C.orange, points: zs, dash: '5 4' }], { ymin: -1, ymax: 1, xticks: [0, 1, 2, 3, 4, 5, 6, 7, 8], xlabel: 'step', height: 200 });
      out.innerHTML = 'With these settings the gate opens (z large) only when an input arrives, and stays almost shut on zeros, so the state <em>holds</em> what it saw. Set b<sub>z</sub> to +3: the unit overwrites itself at every step and forgets.';
    }
    draw();
  };

  // Ch. 13: the reset gate
  W.resetDemo = function (host) {
    Book.head(host, 'The reset gate: start the proposal afresh', 'The candidate h̃ = tanh(W x + U (r ∘ h)) mixes the new input with the old state, but only through r ∘ h. Turn r down to 0 and the proposal ignores the past completely; the update gate z still decides whether the proposal is used.');
    let r = 1, z = 0.5, h = 0.8, x = -0.6;
    const ctr = el('div', { class: 'controls' }, host);
    Book.slider(ctr, 'reset gate r', 0, 1, 0.01, r, function (v) { r = v; draw(); }, function (v) { return v.toFixed(2); });
    Book.slider(ctr, 'update gate z', 0, 1, 0.01, z, function (v) { z = v; draw(); }, function (v) { return v.toFixed(2); });
    Book.slider(ctr, 'old state h', -1, 1, 0.05, h, function (v) { h = v; draw(); }, function (v) { return v.toFixed(2); });
    Book.slider(ctr, 'input x', -1, 1, 0.05, x, function (v) { x = v; draw(); }, function (v) { return v.toFixed(2); });
    const svgBox = el('div', null, host), out = U.out(host);
    const Wx = 1.2, Uh = 1.5;
    function draw() {
      const hc = Math.tanh(Wx * x + Uh * r * h), hn = (1 - z) * h + z * hc;
      svgBox.innerHTML = ''; const svg = U.svg(svgBox, 640, 150, 520);
      const bar = function (x0, label, v, col) { U.text(svg, x0 + 45, 20, label, { s: 12, b: true }); Book.svg('line', { x1: x0, x2: x0 + 90, y1: 80, y2: 80, stroke: 'var(--line)' }, svg); Book.svg('rect', { x: x0 + 30, y: v >= 0 ? 80 - 50 * v : 80, width: 30, height: Math.abs(50 * v), fill: col, rx: 3 }, svg); U.text(svg, x0 + 45, 145, U.f(v), { s: 12 }); };
      bar(10, 'old h', h, C.grey); bar(135, 'r ∘ h', r * h, C.purple); bar(260, 'input W x', Wx * x, C.blue); bar(385, 'proposal h̃', hc, C.orange); bar(510, 'new h', hn, C.teal);
      out.innerHTML = 'h̃ = tanh(' + U.f(Wx * x) + ' + ' + Uh + ' × ' + U.f(r * h) + ') = ' + U.f(hc) + '; new h = (1 − ' + U.f(z) + ') × ' + U.f(h) + ' + ' + U.f(z) + ' × ' + U.f(hc) + ' = <b>' + U.f(hn) + '</b>. ' + (r < 0.1 ? 'With r ≈ 0 the proposal depends on the input alone.' : 'With r near 1 the proposal builds on the old state.');
    }
    draw();
  };

  // Ch. 14: gradient through many steps: tanh RNN vs GRU (finite differences on 1-unit models)
  W.gruGrad = function (host) {
    Book.head(host, 'Why a gated unit keeps the learning signal', 'Two one-number networks read the same 80 random inputs. The curves show |∂h<sub>t</sub>/∂h<sub>0</sub>|, measured by nudging h<sub>0</sub>. The plain tanh unit multiplies by u·tanh′ each step; the gated unit mostly by (1 − z), which stays close to 1 while the update gate is nearly shut.');
    let bz = -3, u = 0.8;
    const ctr = el('div', { class: 'controls' }, host);
    Book.slider(ctr, 'update-gate bias b_z (GRU)', -6, 2, 0.1, bz, function (v) { bz = v; draw(); }, function (v) { return v.toFixed(1) + '  (z ≈ ' + sg(v).toFixed(3) + ')'; });
    Book.slider(ctr, 'recurrent weight u (both)', 0.2, 1.5, 0.05, u, function (v) { u = v; draw(); }, function (v) { return v.toFixed(2); });
    const ch = el('div', null, host), out = U.out(host);
    function run(kind, h0, xs) { let h = h0; const H = []; xs.forEach(function (x) { if (kind === 'rnn') h = Math.tanh(u * h + x); else { const z = sg(0.5 * x + bz), hc = Math.tanh(x + u * h); h = (1 - z) * h + z * hc; } H.push(h); }); return H; }
    function draw() {
      const r = ATT.rng(4), xs = []; for (let t = 0; t < 80; t++) xs.push(1.2 * (2 * r() - 1));
      const eps = 1e-6, ser = [['rnn', 'plain tanh RNN', C.purple], ['gru', 'gated unit (GRU)', C.teal]].map(function (k) {
        const a = run(k[0], 0.1 + eps, xs), b = run(k[0], 0.1 - eps, xs);
        return { name: k[1], color: k[2], marker: 'none', points: a.map(function (v, t) { return [t + 1, Math.max(1e-30, Math.abs((v - b[t]) / (2 * eps)))]; }) };
      });
      U.logLines(ch, ser, { ymin: 1e-24, ymax: 10, xticks: [1, 20, 40, 60, 80], xlabel: 'step t', height: 230 });
      const g = ser[1].points[79][1], p = ser[0].points[79][1];
      out.innerHTML = 'After 80 steps: plain ' + (p <= 1e-30 ? '< 10⁻³⁰' : p.toExponential(1)) + ', gated ' + g.toExponential(1) + '. The paper: gated units have “computation paths in the unfolded RNN for which the product of derivatives is close to 1” (App. A.1.1).';
    }
    draw();
  };

  // Ch. 15: which words each half of the annotation has read
  W.birnnDiagram = function (host) {
    Book.head(host, 'Two readers, one annotation per word', 'The forward RNN reads left to right, the backward RNN right to left. Click a word: its forward state →h<sub>j</sub> has read the words up to it (blue), its backward state ←h<sub>j</sub> the words from it to the end (red). Their concatenation h<sub>j</sub> has read everything.');
    const ws = BA.split(BA.EX.man); let j = 1;
    const box = el('div', null, host), out = U.out(host);
    function draw() {
      box.innerHTML = ''; const n = ws.length, cw = 78, svg = U.svg(box, n * cw + 20, 220, 560);
      for (let k = 0; k < n; k++) {
        const x = 10 + k * cw + cw / 2;
        U.box(svg, x - 30, 178, 60, 26, { t: ws[k], fill: k === j ? 'var(--accent-soft)' : 'var(--panel)', s: 12 });
        U.box(svg, x - 24, 120, 48, 26, { t: '→h' + (k + 1), fill: k <= j ? U.rgba(C.blue, 0.25) : 'var(--panel)', s: 11 });
        U.box(svg, x - 24, 70, 48, 26, { t: '←h' + (k + 1), fill: k >= j ? U.rgba(C.red, 0.25) : 'var(--panel)', s: 11 });
        U.arrow(svg, x, 178, x, 148, { color: 'var(--muted)' }); U.arrow(svg, x - 6, 178, x - 6, 98, { color: 'var(--line)' });
        if (k < n - 1) U.arrow(svg, x + 24, 133, x + cw - 24, 133, { color: C.blue });
        if (k > 0) U.arrow(svg, x - 24, 83, x - cw + 24, 83, { color: C.red });
        Book.svg('rect', { x: x - 30, y: 168, width: 60, height: 44, fill: 'transparent', style: 'cursor:pointer' }, svg).addEventListener('click', (function (q) { return function () { j = q; draw(); }; })(k));
      }
      const x = 10 + j * cw + cw / 2;
      U.box(svg, x - 34, 14, 68, 30, { t: 'h' + (j + 1) + ' = [→;←]', fill: U.rgba(C.orange, 0.2), stroke: C.orange, s: 11, b: true });
      U.arrow(svg, x, 70, x, 46, { color: C.orange }); U.arrow(svg, x + 18, 120, x + 18, 46, { color: C.orange });
      out.innerHTML = 'h<sub>' + (j + 1) + '</sub> for “' + ws[j] + '”: forward half has read “' + ws.slice(0, j + 1).join(' ') + '”, backward half has read “' + ws.slice(j).join(' ') + '”.';
    }
    draw();
  };

  // Ch. 15: the trained toy encoder's annotation vectors
  W.birnnViewer = function (host) {
    Book.head(host, 'The trained toy’s annotations', 'The encoder of the trained toy RNNsearch-20 (32 forward + 32 backward numbers per word). Each row is one annotation h<sub>j</sub> = [→h<sub>j</sub> ; ←h<sub>j</sub>]; orange positive, blue negative. Change one word and see which rows move.');
    const inp = el('input', { type: 'text', value: BA.EX.man, style: 'width:100%;max-width:460px;font:14px var(--font-mono)' }, host);
    const box = el('div', null, host), out = U.out(host);
    let prev = null;
    inp.addEventListener('input', draw);
    function draw() {
      const en = BA.split(inp.value), bad = en.filter(function (w) { return TOY.src.idx[w] == null; });
      if (!en.length || bad.length) { out.innerHTML = bad.length ? '“' + U.esc(bad[0]) + '” is not a toy English word (try: the man woman cat sees likes white green house tree and .).' : ''; return; }
      const m = BA.model('search20'), T = new ATT.Tape(false), enc = m.encode(T, TOY.src.enc(en), false);
      box.innerHTML = ''; const cur = [];
      en.forEach(function (w, j) {
        const row = el('div', { style: 'display:flex;align-items:center;gap:8px;margin:2px 0' }, box);
        el('span', { text: w, style: 'min-width:80px;text-align:right;font:13px var(--font-mono)' }, row);
        const f = BA.v(enc.fw[j]), b = BA.v(enc.bw[j]); cur.push(f.concat(b));
        const d = el('div', { style: 'flex:1;min-width:0' }, row); U.strip(d, f.concat(b), { cell: 9, max: 1, maxw: 600 });
        if (prev && prev.length === en.length) { let s = 0; for (let k = 0; k < 64; k++) s += Math.pow(cur[j][k] - prev[j][k], 2); el('span', { text: 'Δ ' + Math.sqrt(s).toFixed(2), style: 'font:12px var(--font-mono);color:' + (Math.sqrt(s) > 0.3 ? C.orange : 'var(--muted)') }, row); }
      });
      out.innerHTML = 'Left 32 cells: forward state →h<sub>j</sub>. Right 32: backward state ←h<sub>j</sub>. Δ is how far each row moved after your last edit (same length only). Edit a word in the middle: rows before it change only in the right half, rows after it only in the left half (toy).';
      prev = cur;
    }
    draw();
  };

  // Ch. 16: influence of every word on every annotation (substitution probe)
  W.annotProbe = function (host) {
    Book.head(host, 'Which words does an annotation listen to?', 'For the trained toy encoder: replace source word k by other words of the same kind and measure how much annotation h<sub>j</sub> moves. Bright = strong influence. Columns: the word changed; rows: the annotation.');
    const ctr = el('div', { class: 'controls' }, host);
    const sents = [BA.EX.long, BA.EX.area, BA.EX.man];
    let sent = sents[0], half = 'both';
    Book.select(ctr, 'sentence', sents.map(function (s) { return { value: s, label: s.length > 50 ? s.slice(0, 48) + '…' : s }; }), sent, function (v) { sent = v; draw(); });
    Book.select(ctr, 'part of h_j', [{ value: 'both', label: 'whole h_j' }, { value: 'f', label: 'forward half →h_j' }, { value: 'b', label: 'backward half ←h_j' }], half, function (v) { half = v; draw(); });
    const box = el('div', null, host), ch = el('div', null, host), out = U.out(host);
    const nounEn = TOY.NOUNS.map(function (n) { return n[0]; }), adjEn = Object.keys(TOY.ADJ);
    function subs(w) { if (nounEn.indexOf(w) >= 0) return nounEn.filter(function (q) { return q !== w; }).slice(0, 5); if (adjEn.indexOf(w) >= 0) return adjEn.filter(function (q) { return q !== w; }).slice(0, 4); if (/^(sees|likes|finds|wants)$/.test(w)) return ['sees', 'likes', 'finds', 'wants'].filter(function (q) { return q !== w; }); if (/^(see|like|find|want)$/.test(w)) return ['see', 'like', 'find', 'want'].filter(function (q) { return q !== w; }); if (w === 'with') return ['in']; if (w === 'in') return ['with']; return []; }
    function draw() {
      const m = BA.model('search20'), en = BA.split(sent), n = en.length;
      const ann = function (ws) { const e = m.encode(new ATT.Tape(false), TOY.src.enc(ws), false); return ws.map(function (_, j) { return half === 'f' ? BA.v(e.fw[j]) : half === 'b' ? BA.v(e.bw[j]) : BA.v(e.fw[j]).concat(BA.v(e.bw[j])); }); };
      const base = ann(en), M = []; for (let j = 0; j < n; j++) M.push(new Array(n).fill(0));
      for (let k = 0; k < n; k++) {
        const ss = subs(en[k]); if (!ss.length) continue;
        ss.forEach(function (s) { const w2 = en.slice(); w2[k] = s; const a = ann(w2); for (let j = 0; j < n; j++) { let d = 0; for (let q = 0; q < a[j].length; q++) d += Math.pow(a[j][q] - base[j][q], 2); M[j][k] += Math.sqrt(d) / ss.length; } });
      }
      let mx = 0; M.forEach(function (r) { r.forEach(function (v) { mx = Math.max(mx, v); }); });
      box.innerHTML = ''; U.heatmap(box, M.map(function (r) { return r.map(function (v) { return v / mx; }); }), en, en.map(function (w, j) { return 'h' + (j + 1) + ' ' + w; }), { gray: false, color: C.orange, cell: n > 20 ? 16 : 22, maxw: 760 });
      const dist = []; for (let d = 0; d <= 8; d++) { let s = 0, c = 0; for (let j = 0; j < n; j++) for (let k = 0; k < n; k++) if (Math.abs(j - k) === d && M[0] && subs(en[k]).length) { s += M[j][k]; c++; } dist.push([d, c ? s / c / mx : 0]); }
      U.lines(ch, [{ name: 'average influence vs distance |j − k|', color: C.orange, points: dist }], { ymin: 0, ymax: 1, xticks: [0, 1, 2, 3, 4, 5, 6, 7, 8], xlabel: 'distance in words', height: 170 });
      out.innerHTML = 'The bright band near the diagonal is what the paper predicts: “due to the tendency of RNNs to better represent recent inputs, the annotation h<sub>j</sub> will be focused on the words around x<sub>j</sub>” (§3.2). Columns for “the”, “and” and “.” are empty because the probe has nothing of the same kind to swap in (toy).';
    }
    draw();
  };
})();
