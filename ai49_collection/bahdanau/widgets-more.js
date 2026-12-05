/* Second widgets for chapters across the book, all computed from the stored toy models:
   wordNeighbours, encStates, gateTrace, resetTrace, memoryCount, peakedness, breakAttention, timing,
   gradNorms, beamSize, bpCurve, toyTable1, toyTable2, unkDemo. */
(function () {
  'use strict';
  const Book = window.Book, W = Book.widgets, el = Book.el, U = window.BU, C = U.C;
  const row = function (m, E, id) { const c = E.c, o = E.off + id * c; return Array.from(m.P.p.subarray(o, o + c)); };
  const cos = function (a, b) { let d = 0, x = 0, y = 0; for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; x += a[i] * a[i]; y += b[i] * b[i]; } return d / Math.sqrt(x * y + 1e-12); };
  const input = function (host, value) { return el('input', { type: 'text', value: value, style: 'width:100%;max-width:520px;font:14px var(--font-mono)' }, host); };

  // Ch. 6: the trained toy's word vectors, nearest neighbours by cosine
  W.wordNeighbours = function (host) {
    Book.head(host, 'Word vectors the toy learned', 'The trained toy RNNsearch-20 learned a 16-number vector for every word, only from translating. Pick a word and see its nearest neighbours (cosine similarity: 1 = same direction).');
    const ctr = el('div', { class: 'controls' }, host); let side = 'en', w = 'cat';
    const box = el('div', null, host), out = U.out(host);
    const words = function () { return (side === 'en' ? TOY.src : TOY.tgt).words.slice(2); };
    let sel;
    Book.select(ctr, 'language', [{ value: 'en', label: 'English' }, { value: 'fr', label: 'French' }], side, function (v) { side = v; w = words()[v === 'en' ? 10 : 12]; mk(); draw(); });
    const slot = el('span', null, ctr);
    function mk() { slot.innerHTML = ''; sel = Book.select(slot, 'word', words(), w, function (v) { w = v; draw(); }); }
    function draw() {
      const m = BA.model('search20'), V = side === 'en' ? TOY.src : TOY.tgt, E = side === 'en' ? m.Es : m.Et, me = row(m, E, V.idx[w]);
      const sims = V.words.slice(2).filter(function (x) { return x !== w; }).map(function (x) { return { w: x, s: cos(me, row(m, E, V.idx[x])) }; }).sort(function (a, b) { return b.s - a.s; });
      U.hbars(box, sims.slice(0, 8).map(function (q) { return { label: q.w, value: Math.max(0, q.s), note: U.f(q.s), color: C.teal }; }), { labelW: 110, max: 1, width: 520 });
      out.innerHTML = 'Nearest to “' + U.esc(w) + '”: ' + sims.slice(0, 3).map(function (q) { return '“' + U.esc(q.w) + '”'; }).join(', ') + '. Some neighbours play the same role in a sentence (another noun, another adjective), others do not: with 16 numbers and a tiny language, the toy’s vectors are much less tidy than those of a model trained on real text (compare lesson 1, Word2Vec). Toy vectors; the paper’s have 620 numbers.';
    }
    mk(); draw();
  };

  // Ch. 9: the trained encoder's forward states, word by word
  W.encStates = function (host) {
    Book.head(host, 'A trained encoder reading', 'The forward RNN of the trained toy RNNsearch-20 reads a sentence. Each row is its 32-number state after one more word (orange positive, blue negative). Edit the sentence and watch which rows change.');
    const inp = input(host, 'the black cat sees the European area .');
    const box = el('div', null, host), out = U.out(host);
    inp.addEventListener('input', draw);
    function draw() {
      box.innerHTML = '';
      const en = BA.split(inp.value); if (!en.length) return;
      const m = BA.model('search20'), enc = m.encode(new ATT.Tape(false), TOY.src.enc(en), true);
      en.forEach(function (w, j) { const d = el('div', { style: 'display:flex;align-items:center;gap:8px' }, box); el('span', { text: 'after “' + w + '”', style: 'font:12px var(--font-mono);min-width:150px;text-align:right' }, d); const s = el('div', { style: 'flex:1;min-width:0' }, d); U.strip(s, BA.v(enc.fw[j]), { cell: 13, maxw: 420 }); });
      const unk = en.filter(function (w) { return TOY.src.idx[w] == null; });
      out.innerHTML = (unk.length ? 'Not toy words (read as [UNK]): ' + U.esc(unk.join(', ')) + '. ' : '') + 'The same weights are used at every step; only the state carries the past. Change one early word: every later row changes too. Toy weights.';
    }
    draw();
  };

  // Ch. 12 and 13: the trained encoder's gates on a real sentence
  function gates(host, which) {
    const name = which === 'z' ? 'update gate z' : 'reset gate r';
    Book.head(host, 'The trained ' + name + ', word by word', 'The trained toy RNNsearch-20’s forward encoder reads a sentence. The bars show the average of its 32 ' + (which === 'z' ? 'update gates z (0: keep the old state, 1: take the new candidate)' : 'reset gates r (0: ignore the previous state when building the candidate, 1: use it)') + ' at each word; the grid shows all 32.');
    const inp = input(host, 'the cat likes the red woman and the dog sees the white house .');
    const box = el('div', null, host), grid = el('div', null, host), out = U.out(host);
    inp.addEventListener('input', draw);
    function draw() {
      box.innerHTML = ''; grid.innerHTML = '';
      const en = BA.split(inp.value); if (!en.length) return;
      const enc = BA.model('search20').encode(new ATT.Tape(false), TOY.src.enc(en), true);
      const G = enc.fg.map(function (g) { return BA.v(g[which]); }), avg = G.map(function (v) { return v.reduce(function (a, b) { return a + b; }, 0) / v.length; });
      U.alphaBars(box, en, avg, { max: 1, cw: en.length > 10 ? 48 : 60, color: which === 'z' ? C.purple : C.orange });
      U.heatmap(grid, G, G[0].map(function (_, k) { return String(k + 1); }), en, { gray: false, color: which === 'z' ? '#6b46c1' : '#dd7a1f', cell: 12, maxw: 560 });
      const hi = en[avg.indexOf(Math.max.apply(null, avg))], lo = en[avg.indexOf(Math.min.apply(null, avg))];
      out.innerHTML = 'Highest average ' + which + ' at “' + U.esc(hi) + '”, lowest at “' + U.esc(lo) + '”. ' + (which === 'z' ? 'Units with z near 0 at a word keep what they held: those are the units that carry information across it.' : 'Units with r near 0 build their candidate almost from the current word alone, as if starting afresh.') + ' Each column of the grid is one unit; some units are nearly always open, others switch with the word. Toy weights.';
    }
    draw();
  }
  W.gateTrace = function (host) { gates(host, 'z'); };
  W.resetTrace = function (host) { gates(host, 'r'); };

  // Ch. 20: how many numbers the decoder can read
  W.memoryCount = function (host) {
    Book.head(host, 'How much the decoder can read', 'Count the numbers available to the decoder about the English sentence, at the paper’s sizes. The encoder–decoder gets one vector c; RNNsearch keeps every annotation h_j (2 × 1,000 numbers each).');
    const ctr = el('div', { class: 'controls' }, host); let L = 30;
    Book.slider(ctr, 'English words T_x', 1, 80, 1, L, function (v) { L = v; draw(); }, function (v) { return v; });
    const ch = el('div', null, host), out = U.out(host);
    function draw() {
      U.hbars(ch, [{ label: 'RNNencdec: c', value: 1000, note: '1,000 numbers', color: C.purple }, { label: 'RNNsearch: h₁…h_Tx', value: 2000 * L, note: U.int(2000 * L) + ' numbers', color: C.teal }], { labelW: 170, width: 600, max: 160000 });
      out.innerHTML = 'A ' + L + '-word sentence: ' + U.int(2000 * L) + ' numbers against 1,000, a factor of ' + U.int(2 * L) + '. The encoder–decoder’s memory is the same for 5 words and for 80; RNNsearch’s grows with the sentence. That is the paper’s point: “it does not attempt to encode a whole input sentence into a single fixed-length vector” (§1).';
    }
    draw();
  };

  // Ch. 23: how peaked the learned weights are
  W.peakedness = function (host) {
    Book.head(host, 'How sure is the trained attention?', 'For every French word of a toy sentence: the largest α (orange) and the effective number of English words looked at, e^(entropy) (teal; 1 = all weight on one word). Trained toy RNNsearch-20.');
    const inp = input(host, 'the agreement likes the European economic area .');
    const box = el('div', null, host), out = U.out(host);
    inp.addEventListener('input', draw);
    function draw() {
      box.innerHTML = '';
      const en = BA.split(inp.value), ref = TOY.translate(en);
      if (ref.error) { out.innerHTML = U.esc(ref.error) + '.'; return; }
      const tr = BA.trace(BA.model('search20'), en, ref.fr), A = tr.A.map(function (a) { return Array.from(a); });
      const mx = A.map(function (a) { return Math.max.apply(null, a); }), eff = A.map(function (a) { return Math.exp(-a.reduce(function (s, p) { return s + (p > 0 ? p * Math.log(p) : 0); }, 0)); });
      U.lines(box, [{ name: 'largest α', color: C.orange, points: mx.map(function (v, i) { return [i + 1, v]; }) }, { name: 'effective words ÷ 3', color: C.teal, points: eff.map(function (v, i) { return [i + 1, v / 3]; }) }], { ymin: 0, ymax: 1, xmin: 1, xmax: tr.fr.length, xticks: tr.fr.map(function (_, i) { return i + 1; }), xlabel: 'French word (' + tr.fr.join(' ') + ')', height: 200 });
      const mean = eff.reduce(function (a, b) { return a + b; }, 0) / eff.length;
      out.innerHTML = 'On average the toy looks at about ' + U.f(mean, 1) + ' English words per French word (e^entropy). Most rows are nearly one-hot; the spread ones are where it needs two words at once, for example an article and its noun. Toy numbers.';
    }
    draw();
  };

  // Ch. 31: decode with the attention replaced
  W.breakAttention = function (host) {
    Book.head(host, 'Break the attention', 'Decode with the trained toy RNNsearch-20, but replace its learned weights α by something fixed. “last word only” is closest to the encoder–decoder’s c (App. A.2.2 fixes c_i = →h_Tx; here it is the last annotation).');
    const ctr = el('div', { class: 'controls' }, host); let mode = 'learned';
    const inp = input(host, 'the cat sees the European economic area and the dog likes the white house .');
    Book.select(ctr, 'α', [{ value: 'learned', label: 'learned (normal)' }, { value: 'uniform', label: 'uniform 1/T_x' }, { value: 'last', label: 'last word only' }, { value: 'first', label: 'first word only' }, { value: 'shuffled', label: 'learned, but shuffled over positions' }], mode, function (v) { mode = v; draw(); });
    inp.addEventListener('input', draw);
    const box = el('div', null, host), out = U.out(host);
    function draw() {
      box.innerHTML = '';
      const en = BA.split(inp.value), ref = TOY.translate(en);
      if (ref.error) { out.innerHTML = U.esc(ref.error) + '.'; return; }
      const m = BA.model('search20'), T = new ATT.Tape(false), enc = m.encode(T, TOY.src.enc(en), false), Tx = en.length, r = ATT.rng(5);
      let s = enc.s0, prev = -1; const ids = [];
      for (let step = 0; step < 3 * Tx + 2; step++) {
        let a;
        if (mode === 'learned') a = Array.from(m.step(T, enc, s, prev, -1).alpha);
        else if (mode === 'shuffled') { a = Array.from(m.step(T, enc, s, prev, -1).alpha); r.shuffle(a); }
        else a = en.map(function (_, j) { return mode === 'uniform' ? 1 / Tx : (mode === 'last' ? j === Tx - 1 : j === 0) ? 1 : 0; });
        const st = m.stepAlpha(enc, s, prev, a); let best = 0; for (let v = 1; v < st.p.length; v++) if (st.p[v] > st.p[best]) best = v;
        if (best === 0) break; ids.push(best); s = m.advance(T, s, best, st.c); prev = best;
      }
      const fr = TOY.tgt.dec(ids);
      U.words(box, en, 'English'); BA.diff(box, fr, ref.fr, 'output'); U.words(box, ref.fr, 'correct');
      out.innerHTML = 'Sentence BLEU ' + U.f(ATT.bleu([{ hyp: fr, ref: ref.fr }]).bleu, 1) + ' (greedy). ' + (mode === 'learned' ? 'With its own attention the toy translates this well.' : 'The decoder was trained to expect a context that points at the right words; give it anything else and it loses track of what to say. The weights matter, not just the annotations.') + ' Toy result.';
    }
    draw();
  };

  // Ch. 32: measured time per sentence in this browser
  W.timing = function (host) {
    Book.head(host, 'Attention’s cost, measured', 'Time the two trained toys translating (greedy) sentences of growing length in your browser. Attention adds T_x scores per French word, so its extra time grows like T_x × T_y.');
    const ctr = el('div', { class: 'controls' }, host), ch = el('div', null, host), out = U.out(host);
    Book.button(ctr, 'Measure', go, 'primary');
    out.innerHTML = 'Press Measure (takes a few seconds).';
    function go() {
      out.innerHTML = 'Measuring…';
      U.later(function () {
        const Ls = [5, 10, 20, 30, 40, 60], res = { search20: [], encdec20: [] }, r = ATT.rng(11);
        const sents = Ls.map(function (L) { let p; do { p = TOY.pair(r, L); } while (Math.abs(p.en.length - L) > 2); return p; });
        Object.keys(res).forEach(function (k) {
          const m = BA.model(k);
          sents.forEach(function (p) { const ty = p.fr.length + 1, T = new ATT.Tape(false); let reps = 0; const t0 = performance.now(); do { const enc = m.encode(T, p.s, false); let s = enc.s0, prev = -1; for (let i = 0; i < ty; i++) { const st = m.step(T, enc, s, prev, -1); s = m.advance(T, s, p.t[i], st.c); prev = p.t[i]; } reps++; } while (performance.now() - t0 < 120); res[k].push([p.en.length, (performance.now() - t0) / reps]); });
        });
        U.lines(ch, [{ name: 'toy RNNsearch-20', color: C.teal, points: res.search20 }, { name: 'toy RNNencdec-20', color: C.purple, points: res.encdec20 }], { ymin: 0, xticks: [5, 10, 20, 30, 40, 60], xlabel: 'English words', ylabel: 'ms per sentence', ydec: 1, height: 220 });
        const last = res.search20.length - 1;
        out.innerHTML = 'At ' + res.search20[last][0] + ' words: ' + U.f(res.search20[last][1], 1) + ' ms with attention, ' + U.f(res.encdec20[last][1], 1) + ' ms without (your browser, teacher-forced decoding). The toy RNNsearch also has a second encoder RNN and a wider context, so part of the gap is not the scores themselves. The paper: at 15–40 words the cost “is not severe” (§6.1).';
      });
    }
  };

  // Ch. 38: gradient norms against the clipping threshold
  W.gradNorms = function (host) {
    Book.head(host, 'How often does clipping act?', 'The gradient norm ‖g‖ of single toy sentence pairs, for a freshly initialised toy RNNsearch and for the trained one. The paper clips at 1 (orange line).');
    const ctr = el('div', { class: 'controls' }, host), ch = el('div', null, host), out = U.out(host);
    Book.button(ctr, 'Compute 60 gradients', go, 'primary');
    out.innerHTML = 'Press the button (takes a second or two).';
    function norms(m, data) { return data.map(function (p) { m.P.g.fill(0); m.pair(p.s, p.t, true, 1, false); let s = 0; for (let k = 0; k < m.P.g.length; k++) s += m.P.g[k] * m.P.g[k]; return Math.sqrt(s); }); }
    function go() {
      out.innerHTML = 'Computing…';
      U.later(function () {
        const next = TOY.stream(77, 5, 20), data = []; for (let i = 0; i < 60; i++) data.push(next());
        const fresh = BA.fresh('search', 3), trained = BA.model('search20');
        const a = norms(fresh, data), b = norms(trained, data); trained.P.g.fill(0);
        const lg = function (x) { return Math.log10(Math.max(x, 1e-4)); };
        const r = U.lines(ch, [{ name: 'fresh toy (log₁₀ ‖g‖)', color: C.purple, marker: 'dot', points: a.map(function (v, i) { return [i + 1, lg(v)]; }) }, { name: 'trained toy (log₁₀ ‖g‖)', color: C.teal, marker: 'dot', points: b.map(function (v, i) { return [i + 1, lg(v)]; }) }], { xmin: 1, xmax: 60, ymin: -4, ymax: 3, xticks: [1, 20, 40, 60], xlabel: 'sentence pair', ylabel: 'log₁₀ ‖g‖', height: 230 });
        Book.svg('line', { x1: r.X(1), x2: r.X(60), y1: r.Y(0), y2: r.Y(0), stroke: C.orange, 'stroke-dasharray': '4 3' }, r.svg);
        const over = function (v) { return v.filter(function (x) { return x > 1; }).length; };
        out.innerHTML = 'Above the threshold 1: ' + over(a) + ' of 60 for the fresh toy, ' + over(b) + ' of 60 for the trained one. A fresh model’s per-sentence loss is large and so are its gradients; a trained model is mostly small, with occasional large spikes on sentences it gets wrong, which is when clipping protects the weights. (The paper clips the gradient of a minibatch of 80; this is one sentence at a time. Toy numbers.)';
      });
    }
  };

  // Ch. 40: BLEU against beam size, on the toy
  W.beamSize = function (host) {
    Book.head(host, 'Does a wider beam help the toy?', 'Toy corpus BLEU of the trained toy RNNsearch-20 on 24 test sentences of 20–30 words (beyond its comfort zone, so there are errors to fix), for beam sizes 1 to 8. The paper does not report its beam size.');
    const ctr = el('div', { class: 'controls' }, host), ch = el('div', null, host), out = U.out(host);
    Book.button(ctr, 'Run (a few seconds)', go, 'primary');
    out.innerHTML = 'Press Run.';
    function go() {
      out.innerHTML = 'Translating…';
      U.later(function () {
        const r = ATT.rng(21), data = []; while (data.length < 24) { const p = TOY.pair(r, 20 + r.int(11)); if (p.en.length >= 20 && p.en.length <= 30) data.push(p); }
        const m = BA.model('search20'), pts = [];
        [1, 2, 3, 5, 8].forEach(function (B) { pts.push([B, ATT.bleu(data.map(function (p) { return { hyp: TOY.tgt.dec(m.translate(p.s, B).ids), ref: p.fr }; })).bleu]); });
        U.lines(ch, [{ name: 'toy RNNsearch-20', color: C.teal, points: pts }], { ymin: 0, ymax: 100, xmin: 1, xmax: 8, xticks: [1, 2, 3, 5, 8], xlabel: 'beam size B', ylabel: 'toy BLEU', height: 210 });
        out.innerHTML = pts.map(function (q) { return 'B = ' + q[0] + ': ' + U.f(q[1], 1); }).join(' · ') + '. A beam finds translations the model itself scores higher; whether BLEU goes up depends on whether the model’s errors are search errors or model errors. Here they are mostly model errors, so the gain is small or none (toy numbers).';
      });
    }
  };

  // Ch. 41: the brevity penalty
  W.bpCurve = function (host) {
    Book.head(host, 'The brevity penalty', 'BP as a function of the output length c, for a reference of r = 20 words. A short output is penalised; a long one is not (its precision already suffers).');
    const ctr = el('div', { class: 'controls' }, host); let c = 15;
    Book.slider(ctr, 'output length c', 2, 30, 1, c, function (v) { c = v; draw(); }, function (v) { return v + ' words'; });
    const ch = el('div', null, host), out = U.out(host);
    const bp = function (x) { return x > 20 ? 1 : Math.exp(1 - 20 / x); };
    function draw() {
      const pts = []; for (let x = 2; x <= 30; x += 0.5) pts.push([x, bp(x)]);
      const r = U.lines(ch, [{ name: 'BP', color: C.teal, marker: 'none', points: pts }], { ymin: 0, ymax: 1.05, xmin: 2, xmax: 30, xticks: [2, 10, 15, 20, 25, 30], xlabel: 'output length c', ylabel: 'BP', height: 200 });
      Book.svg('circle', { cx: r.X(c), cy: r.Y(bp(c)), r: 5, fill: C.orange }, r.svg);
      out.innerHTML = 'c = ' + c + ', r = 20: BP = ' + (c > 20 ? '1' : 'e^(1 − 20/' + c + ') = ' + U.f(bp(c), 3)) + '. Leaving out a quarter of the words (c = 15) already costs ' + U.pct(1 - bp(15)) + ' of the score.';
    }
    draw();
  };

  // Ch. 42: the toy's own Table 1
  W.toyTable1 = function (host) {
    Book.head(host, 'The toy’s own Table 1', 'Toy corpus BLEU of the four stored toy models on toy test sentences of 6–40 words (about 360 sentences). Teal: attention; purple: none. Toy numbers, not the paper’s.');
    const ctr = el('div', { class: 'controls' }, host); let dec = 'greedy';
    Book.select(ctr, 'decoding', [{ value: 'greedy', label: 'greedy' }, { value: 'beam5', label: 'beam 5' }], dec, function (v) { dec = v; draw(); });
    const ch = el('div', null, host), out = U.out(host);
    const K = [['encdec12', 'toy RNNencdec-12'], ['search12', 'toy RNNsearch-12'], ['encdec20', 'toy RNNencdec-20'], ['search20', 'toy RNNsearch-20']];
    function draw() {
      U.hbars(ch, K.map(function (k) { const v = BA_R.models[k[0]][dec].all; return { label: k[1], value: v, note: U.f(v, 1), color: /search/.test(k[0]) ? C.teal : C.purple }; }), { labelW: 150, width: 600, max: 100, ticks: [0, 25, 50, 75, 100] });
      const g = function (k) { return BA_R.models[k][dec].all; };
      out.innerHTML = 'Attention helps at both training lengths: +' + U.f(g('search12') - g('encdec12'), 1) + ' (12) and +' + U.f(g('search20') - g('encdec20'), 1) + ' (20) toy BLEU. Unlike the paper, toy RNNsearch-12 does not beat toy RNNencdec-20 overall, because most of this test set is longer than 12 words ([[toyFig2]]).'.replace('[[toyFig2]]', 'see Chapter 43');
    }
    draw();
  };

  // Ch. 44: the toy's own Table 2
  W.toyTable2 = function (host) {
    Book.head(host, 'The toy’s own Table 2', 'How the four stored toys were trained (Node.js on one laptop CPU core). NLL per sentence on toy training and development sentences at the end. Toy numbers.');
    const box = el('div', null, host), out = U.out(host);
    const K = [['encdec12', 'toy RNNencdec-12'], ['encdec20', 'toy RNNencdec-20'], ['search12', 'toy RNNsearch-12'], ['search20', 'toy RNNsearch-20']];
    U.table(box, ['model', 'parameters', 'sentences seen', 'updates (batch ' + BA_R.models.search20.bs + ')', 'minutes', 'train NLL', 'dev NLL'], K.map(function (k) { const m = BA_R.models[k[0]], c = m.curve[m.curve.length - 1]; return [k[1], U.int(m.params), U.int(m.N), U.int(m.N / m.bs), U.f(m.seconds / 60, 1), U.f(c.train, 3), U.f(c.dev, 3)]; }));
    out.innerHTML = 'As in the paper, attention costs time per update: the toy RNNsearch models took longer than the RNNencdec models for the same number of sentences. The paper’s models saw about 23–68 million sentence pairs each; ours saw 90,000. And the toys were trained with Adam, not Adadelta (Chapter 37).';
  };

  // Ch. 49: an unknown word
  W.unkDemo = function (host) {
    Book.head(host, 'A word the model has never seen', 'Every word outside the vocabulary becomes [UNK] before the model sees it. Type a sentence with a non-toy noun (e.g. “zebra”) and compare the toy’s translation with and without permission to write [UNK].');
    const inp = input(host, 'the zebra sees the white house .');
    const box = el('div', null, host), out = U.out(host);
    inp.addEventListener('input', draw);
    function draw() {
      box.innerHTML = '';
      const en = BA.split(inp.value); if (!en.length) return;
      const ids = TOY.src.enc(en), seen = ids.map(function (i, j) { return i === 1 ? '[UNK]' : en[j]; });
      const m = BA.model('search20'), a = TOY.tgt.dec(m.translate(ids, 5).ids), b = TOY.tgt.dec(m.translate(ids, 5, { noUnk: true }).ids);
      U.words(box, en, 'you typed'); U.words(box, seen, 'model sees'); U.words(box, a, 'output'); U.words(box, b, 'no [UNK]');
      const n = ids.filter(function (i) { return i === 1; }).length;
      out.innerHTML = (n ? n + ' unknown word(s). ' : 'No unknown word: try “zebra” or “banana”. ') + 'The meaning of an unknown word is lost before translation starts; forbidding [UNK] in the output (as GroundHog’s sampler can) only makes the model guess some other word. The toy never saw [UNK] in training, so its behaviour here is arbitrary; the paper’s models saw it often, as a stand-in for every rare word.';
    }
    draw();
  };
})();
