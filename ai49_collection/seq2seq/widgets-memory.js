/* Widgets for Part II (networks with memory) of the Seq2Seq book. */
(function () {
  'use strict';
  const Book = window.Book, W = Book.widgets, el = Book.el, S = Book.svg, ML = window.ML, T = window.S2S, U = window.SU, C = U.C;
  const f2 = function (v) { return U.f(v); };

  // ---------------------------------------------------------------- ch-rnn
  W.rnnStepper = function (host) {
    Book.head(host, 'Run the paper’s RNN by hand', 'Two memory cells, one-number inputs. Press “Next word” and follow the equation hₜ = sigm(Wʰˣxₜ + Wʰʰhₜ₋₁) with real numbers.');
    const Wx = [1.5, -2], Wh = [[2, -1], [1, 1.5]], xs = [1, 0, -1, 2, 0.5]; let t = 1;
    const ctl = el('div', { class: 'controls' }, host);
    Book.button(ctl, 'Next word ▶', function () { t = Math.min(xs.length, t + 1); draw(); }, 'primary');
    Book.button(ctl, 'Restart', function () { t = 0; draw(); });
    const view = el('div', null, host), out = U.out(host);
    function draw() {
      let h = [0, 0], last = ''; const rows = [['0', '', '', '(0, 0)', '']];
      for (let k = 0; k < t; k++) {
        const z = [0, 1].map(function (i) { return Wx[i] * xs[k] + ML.dot(Wh[i], h); }), nh = z.map(ML.sigmoid), y = 2 * nh[0] - nh[1];
        last = 'cell 1: sigm(1.5·(' + U.f(xs[k], 1) + ') + 2·' + f2(h[0]) + ' − 1·' + f2(h[1]) + ') = sigm(' + f2(z[0]) + ') = <b>' + f2(nh[0]) + '</b><br>cell 2: sigm(−2·(' + U.f(xs[k], 1) + ') + 1·' + f2(h[0]) + ' + 1.5·' + f2(h[1]) + ') = sigm(' + f2(z[1]) + ') = <b>' + f2(nh[1]) + '</b><br>output: y = 2·' + f2(nh[0]) + ' − 1·' + f2(nh[1]) + ' = <b>' + f2(y) + '</b>';
        rows.push([String(k + 1), U.f(xs[k], 1), '(' + z.map(f2).join(', ') + ')', '<b>(' + nh.map(f2).join(', ') + ')</b>', f2(y)]); h = nh;
      }
      view.innerHTML = ''; U.table(view, ['t', 'xₜ', 'Wʰˣxₜ + Wʰʰhₜ₋₁', 'hₜ', 'yₜ'], rows);
      out.innerHTML = last || 'Wʰˣ = (1.5, −2) · Wʰʰ has rows (2, −1) and (1, 1.5) · Wʸʰ = (2, −1). The state h starts at (0, 0).';
    }
    draw();
  };
  W.orderBag = function (host) {
    Book.head(host, 'Does it notice the order?', 'Type two sentences with the same words in different orders. Left: add up the word vectors (a “bag of words”). Right: read them with the trained toy encoder and keep its final state.');
    const P = T.petit(), m = T.pretrained('main'), ctl = el('div', { class: 'controls' }, host);
    const a = el('input', { type: 'text', value: 'John admires Mary', style: 'width:220px' }, ctl), b = el('input', { type: 'text', value: 'Mary admires John', style: 'width:220px' }, ctl);
    const view = el('div', { class: 'grid2' }, host), out = U.out(host);
    function bag(s) { const v = ML.zeros(m.o.E); P.src.encode(s).forEach(function (i) { const e = m.embS(i); for (let j = 0; j < v.length; j++) v[j] += e[j]; }); return v; }
    function fin(s) { return Array.from(m.encode(P.src.encode(s)).final[0].h); }
    function draw() {
      view.innerHTML = '';
      const L = el('div', null, view), R = el('div', null, view), A = [bag(a.value), bag(b.value)], B = [fin(a.value), fin(b.value)], nm = [a.value, b.value];
      A.forEach(function (v, i) { U.strip(L, v, { cell: 16, cols: 16, max: 3, maxw: 260, label: 'bag of words: ' + nm[i].slice(0, 24) }); });
      B.forEach(function (v, i) { U.strip(R, v, { cell: 16, cols: 16, max: 1, maxw: 260, label: 'final state: ' + nm[i].slice(0, 24) }); });
      const d1 = Math.sqrt(ML.dist2(A[0], A[1])), d2 = Math.sqrt(ML.dist2(B[0], B[1]));
      out.innerHTML = 'distance between the two sums: <b>' + U.f(d1, 3) + '</b> · distance between the two states: <b>' + U.f(d2, 3) + '</b> (toy). ' + (d1 < 1e-9 && d2 > 0.01 ? 'Adding loses the order; reading keeps it.' : '');
    }
    a.addEventListener('input', draw); b.addEventListener('input', draw); draw();
  };

  // ---------------------------------------------------------------- ch-rnnlm
  W.rnnLM = function (host) {
    Book.head(host, 'Train a recurrent language model, live', 'It reads this book’s toy French one word at a time and learns to predict the next word. Watch the perplexity fall and the samples turn into French (toy, trained in your browser).');
    const P = T.petit(), B = T.bigram(), ctl = el('div', { class: 'controls' }, host);
    Book.button(ctl, 'Train again ▶', go, 'primary');
    const plot = el('div', null, host), sam = el('div', { class: 'out' }, host), out = U.out(host); let run = null;
    let biL = 0, biN = 0;
    P.test.forEach(function (q) { let p = 0; q.t.concat([0]).forEach(function (w) { biL -= Math.log(B.p[p][w]); biN++; p = w; }); });
    const bi = Math.exp(biL / biN), N = 400;
    function go() {
      if (run) run.stop();
      const m = new T.Model({ Vs: 2, Vt: P.tgt.size, E: 12, H: 24, L: 1, cell: 'lstm', seed: 3 }), r = ML.rng(9), hist = []; let k = 0, smp = [];
      const sample = function () { let st = m.zeroState(), p = 0; const w = []; for (let i = 0; i < 14; i++) { const q = m.decStep(p, st); st = q.state; p = r.choice(Array.from(q.probs)); if (p === 0) break; w.push(P.tgt.words[p]); } return w.join(' ') || '(empty)'; };
      run = U.run(function () {
        if (k % 25 === 0) { hist.push([k, m.perplexity(P.test.slice(0, 40).map(function (q) { return { s: [], t: q.t }; }))]); smp = [sample(), sample(), sample()]; }
        m.step(Array.from({ length: 16 }, function () { return { s: [], t: P.train[r.int(P.train.length)].t }; }), { lr: 0.01, clip: 5, opt: 'adam' });
        return ++k <= N;
      }, function () {
        U.lines(plot, [{ name: 'recurrent language model', color: C.dec, marker: 'none', points: hist }, { name: 'counting pairs of words (bigram)', color: C.grey, dash: '5 4', marker: 'none', points: [[0, bi], [N, bi]] }], { xmin: 0, xmax: N, ymin: 0, ymax: 12, xticks: [0, 100, 200, 300, 400], xlabel: 'training steps', ylabel: 'perplexity', height: 190 });
        sam.innerHTML = 'samples now:<br>' + smp.map(function (s) { return '• ' + U.esc(s); }).join('<br>');
        out.innerHTML = 'step ' + Math.min(k, N) + ' · held-out perplexity <b>' + f2(hist[hist.length - 1][1]) + '</b> (bigram model: ' + f2(bi) + ', toy). The bigram sees one word back; the recurrent state can remember more.';
      });
    }
    go();
  };

  // ---------------------------------------------------------------- ch-bptt
  W.bpttPaths = function (host) {
    Book.head(host, 'One weight, used many times', 'A one-cell RNN without squashing: hₜ = w·hₜ₋₁ + xₜ, inputs 1, 0.5, −1, 2, and loss ½(h₄ − 3)². The weight w is used at every step, so its gradient is a sum of one term per use.');
    const ctl = el('div', { class: 'controls' }, host); let w = 0.8;
    Book.slider(ctl, 'w', -1.5, 1.5, 0.05, w, function (v) { w = v; draw(); }, f2);
    const view = el('div', null, host), out = U.out(host), xs = [1, 0.5, -1, 2];
    const fwd = function (w) { const h = [0]; xs.forEach(function (x) { h.push(w * h[h.length - 1] + x); }); return h; };
    const loss = function (w) { return 0.5 * Math.pow(fwd(w)[4] - 3, 2); };
    function draw() {
      const h = fwd(w), e = h[4] - 3, rows = []; let tot = 0; view.innerHTML = '';
      for (let t = 4; t >= 1; t--) {
        const back = Math.pow(w, 4 - t), g = e * back * h[t - 1]; tot += g;
        rows.push(['step ' + t, f2(e), 'w' + ['⁰', '¹', '²', '³'][4 - t] + ' = ' + f2(back), 'h' + '₀₁₂₃'[t - 1] + ' = ' + f2(h[t - 1]), '<b>' + U.f(g, 3) + '</b>']);
      }
      U.table(view, ['w used at', 'error at the end', '× travel back', '× what w multiplied', '= term'], rows);
      const num = (loss(w + 1e-5) - loss(w - 1e-5)) / 2e-5;
      out.innerHTML = 'states: ' + h.map(f2).join(' → ') + ' · loss ' + U.f(loss(w), 3) + '<br>sum of the terms = <b>' + U.f(tot, 4) + '</b> · measured by nudging w: <b>' + U.f(num, 4) + '</b>. They agree.';
    }
    draw();
  };

  // ---------------------------------------------------------------- ch-vanish
  W.vanishPlot = function (host) {
    Book.head(host, 'A product of many factors', 'Each step back in time multiplies the gradient by (slope of the squash) × (recurrent weight). Choose both and watch what is left after many steps.');
    const ctl = el('div', { class: 'controls' }, host); let w = 2, s = 0.25;
    Book.slider(ctl, 'recurrent weight', 0.2, 6, 0.1, w, function (v) { w = v; draw(); }, function (v) { return U.f(v, 1); });
    Book.slider(ctl, 'slope of the squash', 0.05, 1, 0.05, s, function (v) { s = v; draw(); }, f2);
    const view = el('div', null, host), out = U.out(host);
    function draw() {
      const k = w * s;
      U.logLines(view, [{ name: 'factor per step = ' + f2(k), color: k > 1.0001 ? C.red : C.blue, marker: 'none', points: ML.range(41).map(function (n) { return [n, Math.max(1e-30, Math.pow(k, n))]; }) }, { name: 'factor exactly 1', color: C.grey, dash: '5 4', marker: 'none', points: [[0, 1], [40, 1]] }], { xmin: 0, xmax: 40, ymin: 1e-8, ymax: 1e8, yticks: 8, xticks: [0, 10, 20, 30, 40], xlabel: 'steps back in time', ylabel: 'gradient left', height: 230 });
      out.innerHTML = 'factor ' + U.f(w, 1) + ' × ' + f2(s) + ' = <b>' + f2(k) + '</b> · after 25 steps: <b>' + Math.pow(k, 25).toExponential(1).replace('-', '−') + '</b>. ' + (k < 0.99 ? 'The signal <b>vanishes</b>.' : k > 1.01 ? 'The signal <b>explodes</b>.' : 'Right on the edge.') + ' The sigmoid’s slope is at most 0.25.';
    }
    draw();
  };
  function lagNorms(cell, init, n, reps) {
    const acc = ML.zeros(n);
    for (let s = 1; s <= reps; s++) {
      const m = new T.Model({ Vs: 10, Vt: 10, E: 16, H: 32, L: 1, cell: cell, seed: s, init: init, reverse: false }), r = ML.rng(s * 7), src = Array.from({ length: n }, function () { return 2 + r.int(8); });
      m.zeroGrad(); const q = m.accumulate(src, [src[0]], 1, { trace: true, onlyStep: 0 });
      q.trace.forEach(function (v, i) { acc[n - 1 - i] += ML.norm(Array.from(v)) / reps; });
    }
    return acc;
  }
  W.gradLag = function (host) {
    Book.head(host, 'Measure it on real networks', 'Fresh, untrained networks with 32 cells read 20 symbols and then predict one. How strongly does that one prediction’s loss “feel” each earlier input? (Size of the gradient, averaged over 6 random networks.)');
    const ctl = el('div', { class: 'controls' }, host); let init = 0.08;
    Book.slider(ctl, 'weights drawn from ±', 0.04, 1, 0.04, init, function (v) { init = v; draw(); }, f2);
    const view = el('div', null, host), out = U.out(host);
    function draw() {
      const c = [['rnn', 'RNN with sigmoid (the paper’s equation)', C.fwd], ['tanh', 'RNN with tanh', C.orange], ['lstm', 'LSTM', C.rev]], d = c.map(function (q) { return lagNorms(q[0], init, 20, 6); });
      U.logLines(view, c.map(function (q, i) { return { name: q[1], color: q[2], marker: 'none', points: d[i].map(function (v, k) { return [k + 1, Math.max(v, 1e-30)]; }) }; }), { xmin: 1, xmax: 20, ymin: 1e-20, ymax: 1, yticks: 5, xticks: [1, 5, 10, 15, 20], xlabel: 'how many steps back the input is', ylabel: 'gradient size', height: 240 });
      out.innerHTML = 'From 1 to 20 steps back the gradient shrinks by a factor of about: ' + c.map(function (q, i) { return q[1].replace(' (the paper’s equation)', '') + ' <b>' + U.sci(d[i][0] / d[i][19]) + '</b>'; }).join(' · ') + ' (toy, before any training).';
    }
    draw();
  };
  U.sci = function (x) { const e = Math.floor(Math.log10(x)); return x < 1000 && x >= 0.1 ? U.f(x, x < 10 ? 1 : 0) : U.f(x / Math.pow(10, e), 0) + '×' + U.p10(e); };

  // ---------------------------------------------------------------- ch-lstm
  W.gatePlay = function (host) {
    Book.head(host, 'Three gates and a memory', 'One LSTM cell. Set the gates (0 = closed, 1 = open) and the new candidate value, and read the new memory c and output h.');
    const st = { c: 0.8, f: 1, i: 0, g: -0.6, o: 1 }, ctl = el('div', { class: 'controls' }, host);
    const sl = function (n, k, a, b, s) { Book.slider(ctl, n, a, b, s, st[k], function (v) { st[k] = v; draw(); }, f2); };
    sl('old memory c', 'c', -2, 2, 0.1); sl('forget gate f', 'f', 0, 1, 0.05); sl('input gate i', 'i', 0, 1, 0.05); sl('candidate g', 'g', -1, 1, 0.1); sl('output gate o', 'o', 0, 1, 0.05);
    const view = el('div', null, host), out = U.out(host);
    function draw() {
      const c = st.f * st.c + st.i * st.g, h = st.o * Math.tanh(c); view.innerHTML = '';
      const svg = U.svg(view, 620, 170, 460);
      U.arrow(svg, 20, 46, 600, 46, { w: 3, color: 'var(--accent)' });
      U.text(svg, 48, 34, 'c = ' + f2(st.c), { b: 1 }); U.text(svg, 558, 34, 'new c = ' + f2(c), { b: 1, c: 'var(--accent)' });
      [[170, '× f', st.f, 'forget'], [320, '+ i·g', st.i, 'input'], [470, '× o', st.o, 'output']].forEach(function (q) {
        S('circle', { cx: q[0], cy: 46, r: 18, fill: 'var(--panel)', stroke: 'var(--accent)', 'stroke-width': 1.5 }, svg); U.text(svg, q[0], 50, q[1], { s: 11, b: 1 });
        S('rect', { x: q[0] - 8, y: 86, width: 16, height: 44, fill: 'var(--panel)', stroke: 'var(--line)' }, svg);
        S('rect', { x: q[0] - 8, y: 86 + 44 * (1 - q[2]), width: 16, height: 44 * q[2], fill: C.enc }, svg);
        U.text(svg, q[0], 150, q[3] + ' gate ' + f2(q[2]), { s: 11 });
      });
      U.arrow(svg, 486, 58, 556, 104); U.text(svg, 566, 124, 'h = ' + f2(h), { b: 1 });
      out.innerHTML = 'new c = f·c + i·g = ' + f2(st.f) + '·(' + f2(st.c) + ') + ' + f2(st.i) + '·(' + f2(st.g) + ') = <b>' + f2(c) + '</b> · h = o·tanh(c) = ' + f2(st.o) + '·' + f2(Math.tanh(c)) + ' = <b>' + f2(h) + '</b>. ' + (st.f > 0.99 && st.i < 0.01 ? 'Forget gate open, input gate closed: the memory is kept exactly.' : st.f < 0.01 && st.i > 0.99 ? 'Forget gate closed, input gate open: the memory is overwritten.' : '');
    }
    draw();
  };
  W.lstmTape = function (host) {
    Book.head(host, 'A hand-wired cell that remembers', 'This one-cell LSTM is wired by hand: STORE opens the input gate and closes the forget gate, any other command leaves the memory alone, and RECALL opens the output gate. Click a command to change it.');
    const cmd = ['STORE', 'skip', 'skip', 'skip', 'skip', 'skip', 'RECALL', 'skip', 'STORE', 'skip', 'RECALL'], val = [0.9, -0.4, 0.3, 0.8, -0.9, 0.5, 0.1, 0.6, -0.7, 0.2, 0.4], names = ['skip', 'STORE', 'RECALL'];
    const view = el('div', null, host), out = U.out(host);
    function draw() {
      let c = 0; const rows = []; view.innerHTML = '';
      U.words(view, cmd.map(function (k, i) { return { w: k, cls: k === 'STORE' ? 'ok' : k === 'RECALL' ? 'hl' : 'mask', on: function () { cmd[i] = names[(names.indexOf(k) + 1) % 3]; draw(); } }; }), 'commands');
      cmd.forEach(function (k, t) {
        const z = k === 'STORE' ? 5 : -5, i = ML.sigmoid(z), f = ML.sigmoid(-z), o = ML.sigmoid(k === 'RECALL' ? 5 : -5), g = Math.tanh(val[t] * 1.5); c = f * c + i * g;
        rows.push([String(t + 1), k, U.f(val[t], 1), f2(f), f2(i), f2(o), '<b>' + f2(c) + '</b>', f2(o * Math.tanh(c))]);
      });
      U.table(view, ['t', 'command', 'value', 'f', 'i', 'o', 'memory c', 'output h'], rows);
      out.innerHTML = 'The memory changes only at STORE, however many steps pass in between, and the output speaks only at RECALL. A trained LSTM finds wirings like this by itself, with soft gates.';
    }
    draw();
  };

  // ---------------------------------------------------------------- ch-lstmstep
  W.lstmStepper = function (host) {
    Book.head(host, 'Every line of the LSTM, with numbers', 'A two-cell LSTM reads a two-number input. Step through the six lines; the highlighted line is the one being computed. The weights are random but fixed.');
    const r = ML.rng(5), rnd = function () { return Math.round(r.normal(0, 1) * 10) / 10; }, M = {};
    ['i', 'g', 'f', 'o'].forEach(function (k) { M[k] = { x: [[rnd(), rnd()], [rnd(), rnd()]], h: [[rnd(), rnd()], [rnd(), rnd()]], b: [rnd(), rnd()] }; });
    const xs = [[1, -0.5], [0.5, 1], [-1, 0.5]]; let t = 0, k = 2;
    const ctl = el('div', { class: 'controls' }, host);
    Book.button(ctl, 'Next line ▶', function () { if (k < 6) k++; else if (t < 2) { t++; k = 1; } draw(); }, 'primary');
    Book.button(ctl, 'Restart', function () { t = 0; k = 0; draw(); });
    const view = el('div', null, host), out = U.out(host), v2 = function (v) { return '(' + f2(v[0]) + ', ' + f2(v[1]) + ')'; };
    const lin = function (q, x, h) { return [0, 1].map(function (j) { return ML.dot(q.x[j], x) + ML.dot(q.h[j], h) + q.b[j]; }); };
    function cell(x, h, c) {
      const z = {}; ['i', 'g', 'f', 'o'].forEach(function (n) { z[n] = lin(M[n], x, h); });
      const i = z.i.map(ML.sigmoid), f = z.f.map(ML.sigmoid), g = z.g.map(Math.tanh), o = z.o.map(ML.sigmoid), nc = [0, 1].map(function (j) { return f[j] * c[j] + i[j] * g[j]; });
      return { z: z, i: i, f: f, g: g, o: o, c: nc, h: [0, 1].map(function (j) { return o[j] * Math.tanh(nc[j]); }) };
    }
    function draw() {
      let h = [0, 0], c = [0, 0]; for (let s = 0; s < t; s++) { const q = cell(xs[s], h, c); h = q.h; c = q.c; }
      const q = cell(xs[t], h, c), L = [['forget gate', 'fₜ = σ(W_f [xₜ, hₜ₋₁] + b_f)', 'σ' + v2(q.z.f), v2(q.f)], ['input gate', 'iₜ = σ(W_i [xₜ, hₜ₋₁] + b_i)', 'σ' + v2(q.z.i), v2(q.i)], ['candidate', 'gₜ = tanh(W_g [xₜ, hₜ₋₁] + b_g)', 'tanh' + v2(q.z.g), v2(q.g)], ['memory', 'cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ gₜ', v2(q.f) + ' ⊙ ' + v2(c) + ' + ' + v2(q.i) + ' ⊙ ' + v2(q.g), v2(q.c)], ['output gate', 'oₜ = σ(W_o [xₜ, hₜ₋₁] + b_o)', 'σ' + v2(q.z.o), v2(q.o)], ['state', 'hₜ = oₜ ⊙ tanh(cₜ)', v2(q.o) + ' ⊙ tanh' + v2(q.c), v2(q.h)]];
      view.innerHTML = ''; el('div', { class: 'note', html: 'step t = ' + (t + 1) + ' · xₜ = ' + v2(xs[t]) + ' · hₜ₋₁ = ' + v2(h) + ' · cₜ₋₁ = ' + v2(c) }, view);
      U.table(view, ['', 'equation', 'numbers', 'result'], L.map(function (l, j) { const on = j < k, cur = j === k - 1; return [cur ? '<b style="color:var(--accent)">' + l[0] + '</b>' : l[0], '<span style="white-space:nowrap">' + l[1] + '</span>', on ? l[2] : '', on ? '<b>' + l[3] + '</b>' : '…']; }));
      out.innerHTML = k === 0 ? 'Press “Next line”.' : k < 6 ? '⊙ means: multiply entry by entry. σ is the sigmoid.' : 'Step ' + (t + 1) + ' finished: c = <b>' + v2(q.c) + '</b> and h = <b>' + v2(q.h) + '</b> are handed to the next word.';
    }
    draw();
  };
  W.peepholes = function (host) {
    Book.head(host, 'Which LSTM? Counting the variants', 'Graves’ version adds “peephole” weights that let the gates look at the memory. They barely change the size; the four big blocks set it.');
    const ctl = el('div', { class: 'controls' }, host); let H = 1000, pe = true;
    Book.slider(ctl, 'cells per layer', 100, 2000, 100, H, function (v) { H = v; draw(); });
    const lab = el('label', null, ctl), cb = el('input', { type: 'checkbox' }, lab); cb.checked = true; lab.appendChild(document.createTextNode(' peepholes')); cb.addEventListener('change', function () { pe = cb.checked; draw(); });
    const view = el('div', null, host), out = U.out(host);
    function draw() {
      const rows = [['input and state weights', 4 * H * 2 * H, '4 blocks × ' + U.int(H) + ' × (' + U.int(H) + ' + ' + U.int(H) + ')'], ['biases', 4 * H, '4 × ' + U.int(H)], ['peepholes (one per cell and gate)', pe ? 3 * H : 0, pe ? '3 × ' + U.int(H) : 'off']];
      view.innerHTML = ''; U.table(view, ['part', 'how many', 'number'], rows.map(function (r) { return [r[0], r[2], '<b>' + U.int(r[1]) + '</b>']; }));
      const tot = ML.sum(rows.map(function (r) { return r[1]; }));
      out.innerHTML = 'one layer: <b>' + U.int(tot) + '</b> · four layers: <b>' + U.int(4 * tot) + '</b>. ' + (H === 1000 ? 'The paper reports 32M recurrent connections per 4-layer LSTM. That fits 4 × 8,000,000 with or without peepholes, so the count cannot tell us which variant was used.' : '');
    }
    draw();
  };

  // ---------------------------------------------------------------- ch-carousel
  W.carousel = function (host) {
    Book.head(host, 'The memory lane', 'Along the memory, each step back multiplies the gradient by the forget gate f. In a plain RNN it is slope × weight. Compare them over a 30-word sentence.');
    const ctl = el('div', { class: 'controls' }, host); let f = 0.98, k = 0.5;
    Book.slider(ctl, 'forget gate f', 0.5, 1, 0.01, f, function (v) { f = v; draw(); }, f2);
    Book.slider(ctl, 'RNN factor (slope × weight)', 0.1, 1.2, 0.05, k, function (v) { k = v; draw(); }, f2);
    const view = el('div', null, host), out = U.out(host);
    function draw() {
      U.lines(view, [{ name: 'LSTM memory: f per step', color: C.rev, marker: 'none', points: ML.range(31).map(function (n) { return [n, Math.pow(f, n)]; }) }, { name: 'plain RNN', color: C.fwd, marker: 'none', points: ML.range(31).map(function (n) { return [n, Math.pow(k, n)]; }) }], { xmin: 0, xmax: 30, ymin: 0, ymax: 1.1, xticks: [0, 10, 20, 30], xlabel: 'steps back in time', ylabel: 'gradient left', height: 200 });
      out.innerHTML = 'after 30 steps: LSTM memory <b>' + U.sci(Math.pow(f, 30)) + '</b> · plain RNN <b>' + U.sci(Math.pow(k, 30)) + '</b>. With f = 1 the memory lane passes the gradient back unchanged: the “constant error carousel”.';
    }
    draw();
  };
  W.memoryRace = function (host) {
    Book.head(host, 'Remember the first symbol', 'Both networks see one of 4 symbols, then a run of distracting ones, and must name the first. Choose how long they must remember, then race (toy, live, Adam, 24 cells).');
    const ctl = el('div', { class: 'controls' }, host); let lag = 6;
    Book.slider(ctl, 'distractors', 2, 30, 1, lag, function (v) { lag = v; });
    Book.button(ctl, 'Race ▶', go, 'primary');
    const plot = el('div', null, host), out = U.out(host); let run = null;
    function go() {
      if (run) run.stop();
      const n = lag, N = 500, ms = ['lstm', 'rnn'].map(function (c) { return new T.Model({ Vs: 10, Vt: 6, E: 8, H: 24, L: 1, cell: c, seed: 2, reverse: false }); }), r = ML.rng(4), hist = [[], []]; let k = 0;
      const ex = function () { const a = 2 + r.int(4); return { s: [a].concat(Array.from({ length: n }, function () { return 6 + r.int(4); })), t: [a] }; };
      run = U.run(function () {
        const b = Array.from({ length: 16 }, ex); ms.forEach(function (m) { m.step(b, { lr: 0.01, clip: 5, opt: 'adam' }); });
        if (k % 20 === 0) { const te = Array.from({ length: 60 }, ex); ms.forEach(function (m, i) { let ok = 0; te.forEach(function (q) { if (ML.argmax(Array.from(m.score(q.s, q.t).steps[0].probs)) === q.t[0]) ok++; }); hist[i].push([k, 100 * ok / 60]); }); }
        return ++k <= N;
      }, function () {
        U.lines(plot, [{ name: 'LSTM', color: C.rev, marker: 'none', points: hist[0] }, { name: 'plain RNN (sigmoid)', color: C.fwd, marker: 'none', points: hist[1] }, { name: 'guessing', color: C.grey, dash: '4 4', marker: 'none', points: [[0, 25], [N, 25]] }], { xmin: 0, xmax: N, ymin: 0, ymax: 100, xticks: [0, 100, 200, 300, 400, 500], xlabel: 'training steps', ylabel: 'correct (%)', height: 200 });
        out.innerHTML = n + ' distractors · step ' + Math.min(k, N) + ': LSTM <b>' + hist[0][hist[0].length - 1][1].toFixed(0) + '%</b>, plain RNN <b>' + hist[1][hist[1].length - 1][1].toFixed(0) + '%</b> (toy; guessing gives 25%).';
      });
    }
    go();
  };

  // ---------------------------------------------------------------- ch-deep
  W.deepStack = function (host) {
    Book.head(host, 'A stack of LSTMs', 'Each layer’s output h is the next layer’s input. Every layer carries its own memory to the next word. Click a layer, and change the depth.');
    const ctl = el('div', { class: 'controls' }, host); let L = 4, sel = 1;
    Book.slider(ctl, 'layers', 1, 6, 1, L, function (v) { L = v; sel = Math.min(sel, L); draw(); });
    const view = el('div', null, host), out = U.out(host);
    function draw() {
      view.innerHTML = ''; const H = 60 + L * 46, svg = U.svg(view, 620, H, 460);
      ['Mary', 'admires', 'John'].forEach(function (w, t) {
        const x = 130 + t * 180; U.text(svg, x, H - 6, w, { b: 1 }); U.arrow(svg, x, H - 20, x, H - 36);
        for (let l = 1; l <= L; l++) {
          const y = H - 20 - l * 46 , b = U.box(svg, x - 52, y, 104, 30, { fill: l === sel ? 'var(--accent-soft)' : 'var(--panel)', stroke: l === sel ? 'var(--accent)' : 'var(--line)' });
          U.text(svg, x, y + 19, 'LSTM layer ' + l).style.pointerEvents = 'none'; b.style.cursor = 'pointer'; b.addEventListener('click', function () { sel = l; draw(); });
          if (l < L) U.arrow(svg, x, y, x, y - 16); if (t < 2) U.arrow(svg, x + 52, y + 15, x + 128, y + 15, { color: 'var(--accent)' });
        }
      });
      out.innerHTML = (sel === 1 ? 'Layer 1 reads the word embeddings.' : 'Layer ' + sel + ' reads the h of layer ' + (sel - 1) + ' at the same word.') + ' Horizontal arrows carry h and c. With 1,000 cells per layer, the whole state is ' + L + ' layers × (1,000 h + 1,000 c) = <b>' + U.int(L * 2000) + '</b> numbers' + (L === 4 ? ', the paper’s 8,000.' : '.');
    }
    draw();
  };
  W.depthGain = function (host) {
    Book.head(host, 'Ten per cent, three times', '“Each additional layer reduced perplexity by nearly 10%.” Start from a one-layer perplexity and compound the rule.');
    const ctl = el('div', { class: 'controls' }, host); let p = 6.4, g = 10;
    Book.slider(ctl, 'one-layer perplexity (your guess)', 4, 10, 0.1, p, function (v) { p = v; draw(); }, function (v) { return U.f(v, 1); });
    Book.slider(ctl, 'reduction per layer (%)', 0, 20, 1, g, function (v) { g = v; draw(); });
    const view = el('div', null, host), out = U.out(host);
    function draw() {
      const d = ML.range(4).map(function (k) { return p * Math.pow(1 - g / 100, k); });
      Book.chart.bars(view, d.map(function (v, k) { return { label: (k + 1) + ' layer' + (k ? 's' : ''), value: v, note: f2(v) }; }), { max: 12, height: 190, ylabel: 'perplexity' });
      out.innerHTML = 'Three extra layers multiply the perplexity by ' + f2(1 - g / 100) + '³ = <b>' + U.f(Math.pow(1 - g / 100, 3), 3) + '</b>. The paper gives only the “nearly 10%” rule and the 4-layer result (4.7 with reversed sources); a one-layer number is not given, so this is arithmetic, not data.';
    }
    draw();
  };
  W.depthToy = function (host) {
    Book.head(host, 'Depth on the toy task (an honest counter-example)', 'The toy translator trained with 1, 2 and 3 layers of 32 cells: same recipe, same 4,000 steps (stored runs).');
    const R = window.S2S_RESULTS.depth, view = el('div', null, host), out = U.out(host);
    U.lines(view, R.map(function (d, i) { return { name: d.L + ' layer' + (d.L > 1 ? 's' : ''), color: Book.palette[i], points: d.log.map(function (v, k) { return [(k + 1) * 500, v]; }) }; }), { xmin: 500, xmax: 4000, ymin: 1, ymax: 3, xticks: [500, 1000, 2000, 3000, 4000], xlabel: 'training steps', ylabel: 'held-out perplexity', height: 210 });
    out.innerHTML = 'Final perplexity: ' + R.map(function (d) { return d.L + ' layer' + (d.L > 1 ? 's' : '') + ' <b>' + f2(d.log[d.log.length - 1]) + '</b>'; }).join(' · ') + ' (toy, 1 is perfect). Here depth does <b>not</b> help: the task is easy enough for one layer, and with this recipe deeper stacks learn more slowly. Depth paid off in the paper, with 12 million sentences and 1,000 cells per layer.';
  };
})();
