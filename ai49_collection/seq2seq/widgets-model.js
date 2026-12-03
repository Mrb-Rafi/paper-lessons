/* Widgets for Part III (the sequence-to-sequence model) of the Seq2Seq book. */
(function () {
  'use strict';
  const Book = window.Book, W = Book.widgets, el = Book.el, S = Book.svg, ML = window.ML, T = window.S2S, U = window.SU, C = U.C;
  const f2 = function (v) { return U.f(v); };

  // ---------------------------------------------------------------- ch-idea: Figure 1
  W.fig1 = function (host) {
    Book.head(host, 'Figure 1, one step at a time', 'The paper’s example: “A B C” becomes “W X Y Z”. Step through it, and switch between the order as the figure draws it and the reversed order the models actually used.');
    const ctl = el('div', { class: 'controls' }, host); let rev = false, k = 8;
    Book.select(ctl, 'source order', [{ value: 'f', label: 'as drawn in Fig. 1: A B C' }, { value: 'r', label: 'as used (§2): C B A' }], 'f', function (v) { rev = v === 'r'; draw(); });
    Book.button(ctl, '◀', function () { k = Math.max(1, k - 1); draw(); }); Book.button(ctl, 'Step ▶', function () { k = k >= 8 ? 1 : k + 1; draw(); }, 'primary');
    const view = el('div', null, host), out = U.out(host);
    function draw() {
      view.innerHTML = ''; const svg = U.svg(view, 700, 170, 560), inp = (rev ? ['C', 'B', 'A'] : ['A', 'B', 'C']).concat(['<EOS>', 'W', 'X', 'Y', 'Z']), outp = ['', '', '', 'W', 'X', 'Y', 'Z', '<EOS>'];
      inp.forEach(function (w, i) {
        const x = 24 + i * 84, on = i < k, dec = i >= 3, col = dec ? C.dec : C.enc;
        U.box(svg, x, 66, 58, 40, { fill: on ? U.rgba(col, 0.18) : 'var(--panel)', stroke: on ? col : 'var(--line)' });
        U.arrow(svg, x + 29, 138, x + 29, 108, { color: on ? col : 'var(--line)' }); U.text(svg, x + 29, 155, w, { m: 1, b: on });
        if (i < 7) U.arrow(svg, x + 58, 86, x + 84, 86, { color: i < k - 1 ? col : 'var(--line)', w: i === 2 ? 3 : 1.6 });
        if (outp[i]) { U.arrow(svg, x + 29, 64, x + 29, 38, { color: on ? col : 'var(--line)' }); U.text(svg, x + 29, 28, on ? outp[i] : '?', { m: 1, b: on, c: on ? col : 'var(--muted)' }); }
        if (i === 3) { for (let j = 4; j < 8; j++) { /* outputs feed back as inputs */ } }
      });
      U.text(svg, 24 + 2.5 * 84 + 30, 60, 'v', { b: 1, s: 15, c: 'var(--accent)' });
      const cur = inp[k - 1];
      out.innerHTML = k <= 3 ? 'Encoder reads <b>' + cur + '</b>. Nothing is written; the state absorbs it.' + (k === 3 ? ' The state after this word is <b>v</b>, the whole sentence as one vector.' : '') : k === 4 ? 'The end-of-sentence symbol says “your turn”. The decoder, started from <b>v</b>, writes its first word: <b>W</b>.' : 'The decoder is fed its own last word <b>' + cur + '</b> and writes <b>' + U.esc(outp[k - 1]) + '</b>' + (k === 8 ? ': the end-of-sentence symbol, so it stops.' : '.');
    }
    draw();
  };
  W.rnnAlign = function (host) {
    Book.head(host, 'One output per input is not enough', 'A plain RNN emits one output every time it reads an input. Choose a task and see whether that works.');
    const tasks = [['Tag each word (noun, verb, …)', 'Mary admires John', 'name verb name', 'One output per input, in order: the plain RNN is perfect for this.'], ['Translate word for word', 'John sees Mary', 'Jean voit Marie', 'It happens to work, because the lengths and orders agree.'], ['Translate with a longer answer', 'Mary does not see John', 'Marie ne voit pas Jean', 'Lengths agree, but “ne” must be written before the RNN can know which verb follows “not”.'], ['Translate with reordering', 'I gave her a card', 'je lui ai donné une carte', 'Six outputs for five inputs, and “lui” (her) must come second although “her” is read third.'], ['Answer a question', 'who admires Mary ?', 'John', 'The answer needs the whole question first, and its length has nothing to do with the question’s.']];
    const ctl = el('div', { class: 'controls' }, host); let k = 3; Book.select(ctl, '', tasks.map(function (t, i) { return { value: i, label: t[0] }; }), k, function (v) { k = +v; draw(); });
    const view = el('div', null, host), out = U.out(host);
    function draw() {
      const q = tasks[k], a = q[1].split(' '), b = q[2].split(' '), n = Math.max(a.length, b.length); view.innerHTML = ''; const svg = U.svg(view, 640, 150, 480), ok = k < 2;
      for (let i = 0; i < n; i++) { const x = 20 + i * 102; if (a[i]) { U.box(svg, x, 58, 72, 34, { t: 'RNN' }); U.arrow(svg, x + 36, 120, x + 36, 94); U.text(svg, x + 36, 138, a[i], { b: 1 }); if (a[i + 1]) U.arrow(svg, x + 72, 75, x + 102, 75); } if (b[i]) { if (a[i]) U.arrow(svg, x + 36, 56, x + 36, 34, { color: ok ? C.enc : C.red }); U.text(svg, x + 36, 24, b[i] + (a[i] ? '' : ' (no slot!)'), { b: 1, c: ok ? C.enc : C.red }); } }
      out.innerHTML = q[3];
    }
    draw();
  };

  // ---------------------------------------------------------------- ch-encoder
  const SENT = ['she gave me a card in the garden', 'in the garden , she gave me a card', 'I was given a card by her in the garden', 'I gave her a card in the garden', 'John admires Mary', 'Mary admires John', 'the small dog sees the happy cat'];
  W.encoderWatch = function (host) {
    Book.head(host, 'Watch the encoder read', 'Each row is one step: the word it reads, then the 32 numbers of the trained toy encoder’s state after reading it. The last row is v.');
    const P = T.petit(), m = T.pretrained('main'), ctl = el('div', { class: 'controls' }, host); let s = SENT[0];
    Book.select(ctl, '', SENT, s, function (v) { s = v; draw(); });
    const view = el('div', null, host), out = U.out(host);
    function draw() {
      const e = m.encode(P.src.encode(s), true), n = e.ids.length; view.innerHTML = ''; const svg = U.svg(view, 640, n * 22 + 30, 520), c = 16.5;
      e.ids.forEach(function (id, t) { const y = 6 + t * 22; U.text(svg, 92, y + 15, P.src.words[id], { a: 'end', b: t === n - 1 }); e.states[t + 1][0].h.forEach(function (v, j) { S('rect', { x: 102 + j * c, y: y, width: c - 1, height: 20, rx: 2, fill: U.heat(v / 0.9), stroke: t === n - 1 ? 'var(--accent)' : 'none', 'stroke-width': 0.8 }, svg); }); });
      U.text(svg, 102, n * 22 + 22, 'orange: positive · blue: negative · last row = v', { a: 'start', s: 11 });
      const ch = e.ids.map(function (id, t) { return [P.src.words[id], Math.sqrt(ML.dist2(Array.from(e.states[t + 1][0].h), Array.from(e.states[t][0].h)))]; }).sort(function (a, b) { return b[1] - a[1]; });
      out.innerHTML = n + ' words in, always <b>' + m.o.H + ' + ' + m.o.H + '</b> numbers out (h and c, toy). Biggest jump in the state: at “' + ch[0][0] + '” (' + f2(ch[0][1]) + '); smallest: at “' + ch[n - 1][0] + '” (' + f2(ch[n - 1][1]) + ').';
    }
    draw();
  };
  W.vDistance = function (host) {
    Book.head(host, 'Are paraphrases close?', 'Distances between the vectors v of six sentences in the trained toy encoder. Darker means closer. Click a cell.');
    const P = T.petit(), m = T.pretrained('main'), L = SENT.slice(0, 6), V = L.map(function (s) { return Array.from(m.encode(P.src.encode(s)).final[0].h); }), view = el('div', null, host), out = U.out(host); let sel = [0, 2];
    const D = V.map(function (a) { return V.map(function (b) { return Math.sqrt(ML.dist2(a, b)); }); }), mx = Math.max.apply(null, D.map(function (r) { return Math.max.apply(null, r); }));
    function draw() {
      view.innerHTML = ''; const svg = U.svg(view, 640, 6 * 34 + 12, 520);
      L.forEach(function (s, i) { U.text(svg, 300, 6 + i * 34 + 21, (i + 1) + '. ' + s, { a: 'end', s: 12 }); L.forEach(function (_, j) { const r = S('rect', { x: 312 + j * 54, y: 6 + i * 34, width: 52, height: 32, rx: 4, fill: U.rgba('#1f7a7a', 0.06 + 0.85 * (1 - D[i][j] / mx)), stroke: sel[0] === i && sel[1] === j ? 'var(--accent)' : 'none', 'stroke-width': 3, style: 'cursor:pointer' }, svg); r.addEventListener('click', function () { sel = [i, j]; draw(); }); const tx = U.text(svg, 338 + j * 54, 6 + i * 34 + 20, f2(D[i][j]), { s: 11.5 }); tx.style.pointerEvents = 'none'; tx.setAttribute('style', tx.getAttribute('style') + ';paint-order:stroke;stroke:var(--panel);stroke-width:3px'); }); });
      out.innerHTML = '“' + L[sel[0]] + '” vs “' + L[sel[1]] + '”: distance <b>' + f2(D[sel[0]][sel[1]]) + '</b> (toy). Sentences 1–3 say the same thing in three forms; 4 swaps who gave the card to whom. The toy does not put 1–3 closest together: in plain distance its passive (3) sits nearer to 4.';
    }
    draw();
  };

  // ---------------------------------------------------------------- ch-decoder: Eq. 1
  const EQ = [['she gave me a card in the garden', ['elle m\' a donné une carte dans le jardin', 'je lui ai donné une carte dans le jardin', 'elle m\' a donné un livre dans le jardin', 'elle m\' a donné une carte', 'carte une donné a m\' elle']], ['John admires Mary', ['Jean admire Marie', 'Marie admire Jean', 'Jean respecte Marie', 'Jean admire']], ['the happy dog does not see the girl', ['le chien heureux ne voit pas la fille', 'le chien ne voit pas la fille', 'le chien heureux voit la fille', 'la fille ne voit pas le chien heureux']]];
  W.eq1 = function (host) {
    Book.head(host, 'Equation (1), computed', 'Pick an English sentence and a candidate French translation. The trained toy multiplies one probability per word, ⟨EOS⟩ included.');
    const P = T.petit(), m = T.pretrained('main'), ctl = el('div', { class: 'controls' }, host); let i = 0, j = 0; const box = el('div', { class: 'controls' }, host);
    Book.select(ctl, 'source', EQ.map(function (q, k) { return { value: k, label: q[0] }; }), 0, function (v) { i = +v; j = 0; mk(); draw(); });
    function mk() { box.innerHTML = ''; Book.select(box, 'candidate', EQ[i][1].map(function (q, k) { return { value: k, label: q }; }), j, function (v) { j = +v; draw(); }); }
    const view = el('div', null, host), out = U.out(host);
    function draw() {
      const s = P.src.encode(EQ[i][0]), r = m.score(s, P.tgt.encode(EQ[i][1][j])), all = EQ[i][1].map(function (q) { return m.score(s, P.tgt.encode(q)).logp; });
      view.innerHTML = ''; U.table(view, ['t', 'given v and…', 'word yₜ', 'p(yₜ | v, y₁ … yₜ₋₁)', ''], r.steps.map(function (q, t) { const w = q.id === T.EOS ? '⟨EOS⟩' : P.tgt.words[q.id]; return [String(t + 1), '<span style="color:var(--muted)">' + (t === 0 ? '(nothing yet)' : '… ' + P.tgt.words[r.steps[t - 1].id]) + '</span>', '<b>' + U.esc(w) + '</b>', q.p >= 0.0005 ? U.f(q.p, 4) : U.sci(q.p), '<div style="width:' + Math.max(2, Math.round(90 * q.p)) + 'px;height:10px;border-radius:3px;background:' + (q.p > 0.5 ? C.enc : C.red) + '"></div>']; }));
      const rank = all.filter(function (x) { return x > all[j] + 1e-12; }).length + 1;
      out.innerHTML = 'p(T | S) = product of the ' + r.n + ' probabilities = <b>' + (r.logp > -7 ? U.f(Math.exp(r.logp), 4) : U.sci(Math.exp(r.logp))) + '</b> · log p = <b>' + f2(r.logp) + '</b> · rank ' + rank + ' of these ' + all.length + ' candidates (toy).';
    }
    mk(); draw();
  };
  W.swapV = function (host) {
    Book.head(host, 'Same decoder, different v', 'The decoder is a French language model; only v tells it what to say. Choose which vector to start it from. A blend mixes two sentences’ vectors.');
    const P = T.petit(), m = T.pretrained('main'), ctl = el('div', { class: 'controls' }, host); let a = 4, b = 0, w = 0;
    const names = SENT.map(function (s, i) { return { value: i, label: s }; }).concat([{ value: -1, label: '(all zeros: no source)' }]);
    Book.select(ctl, 'v from', names, a, function (v) { a = +v; draw(); }); Book.select(ctl, 'blend with', names, b, function (v) { b = +v; draw(); }); Book.slider(ctl, 'amount', 0, 1, 0.05, w, function (v) { w = v; draw(); }, f2);
    const view = el('div', null, host), out = U.out(host);
    const st = function (i) { return i < 0 ? m.zeroState() : m.encode(P.src.encode(SENT[i])).final; };
    function draw() {
      const A = st(a), B = st(b), mix = A.map(function (q, l) { return { h: q.h.map(function (x, j) { return (1 - w) * x + w * B[l].h[j]; }), c: q.c.map(function (x, j) { return (1 - w) * x + w * B[l].c[j]; }) }; });
      let s = mix, p = 0; const ids = [], ps = []; for (let k = 0; k < 16; k++) { const r = m.decStep(p, s); s = r.state; p = ML.argmax(Array.from(r.probs)); ps.push(r.probs[p]); if (p === 0) break; ids.push(p); }
      view.innerHTML = ''; U.words(view, P.tgt.decode(ids).map(function (x, i) { return { w: x, title: U.f(ps[i], 2), cls: ps[i] > 0.6 ? 'ok' : 'bad' }; }), 'writes');
      out.innerHTML = 'lowest confidence along the way: <b>' + U.pct(Math.min.apply(null, ps)) + '</b> (red words are below 60%). ' + (a < 0 && w === 0 ? 'With no source it still writes French: it is a language model with nothing to say.' : w > 0.3 && w < 0.7 ? 'Half-way between two vectors, the decoder still writes something French-like, not a mixture of letters.' : '');
    }
    draw();
  };

  // ---------------------------------------------------------------- ch-eos
  W.eosProb = function (host) {
    Book.head(host, 'When does it decide to stop?', 'The probability the trained toy gives to ⟨EOS⟩ before each word it writes.');
    const P = T.petit(), m = T.pretrained('main'), ctl = el('div', { class: 'controls' }, host), L = SENT.concat(['the small cat is in love with the happy dog in the house']); let s = L[4];
    Book.select(ctl, '', L, s, function (v) { s = v; draw(); }); const view = el('div', null, host), out = U.out(host);
    function draw() {
      const g = T.greedy(m, P.src.encode(s)).best, r = m.score(P.src.encode(s), g), w = P.tgt.decode(g);
      Book.chart.bars(view, r.steps.map(function (q, t) { return { label: t < w.length ? w[t] : '⟨EOS⟩', value: q.probs[0], color: t === w.length ? C.enc : C.grey, note: q.probs[0] > 0.005 ? q.probs[0].toFixed(2) : '' }; }), { max: 1, height: 190, ylabel: 'p(⟨EOS⟩)', tickFmt: function (v) { return v.toFixed(2); } });
      out.innerHTML = s.split(' ').length + ' English words → <b>' + w.length + '</b> French words. Nobody passed the network a length; it learned when a translation is complete.';
    }
    draw();
  };
  W.lenScatter = function (host) {
    Book.head(host, 'Input lengths and output lengths', 'All 200 held-out toy sentences: the length of the English and the length of the French the network wrote (dots are spread a little so they do not hide each other).');
    const P = T.petit(), m = T.pretrained('main'), view = el('div', null, host), out = U.out(host), r = ML.rng(3); let ok = 0;
    const pts = P.test.map(function (q) { const g = T.greedy(m, q.s).best; if (g.join() === q.t.join()) ok++; return [q.s.length + r.uniform(-0.28, 0.28), g.length + r.uniform(-0.28, 0.28)]; });
    U.lines(view, [{ name: 'one sentence', color: C.dec, noline: true, r: 2.6, points: pts }, { name: 'equal lengths', color: C.grey, dash: '5 4', marker: 'none', points: [[2, 2], [13, 13]] }], { xmin: 2, xmax: 15, ymin: 2, ymax: 13, xticks: [3, 5, 7, 9, 11, 13], xlabel: 'English words in', ylabel: 'French words out', height: 250, ydec: 0 });
    out.innerHTML = 'Output length is not tied to input length. Exactly right: <b>' + ok + ' of ' + P.test.length + '</b> held-out sentences (toy).';
  };

  // ---------------------------------------------------------------- ch-params
  W.paramCalc = function (host) {
    Book.head(host, 'Count every parameter', 'The defaults are the paper’s sizes. The bars add up the five big tables of numbers.');
    const o = { L: 4, H: 1000, E: 1000, Vs: 160, Vt: 80 }, ctl = el('div', { class: 'controls' }, host);
    const sl = function (n, k, a, b, s, f) { Book.slider(ctl, n, a, b, s, o[k], function (v) { o[k] = v; draw(); }, f); };
    sl('layers', 'L', 1, 8, 1); sl('cells', 'H', 100, 2000, 100); sl('embedding', 'E', 100, 2000, 100); sl('source words', 'Vs', 10, 200, 10, function (v) { return v + 'k'; }); sl('target words', 'Vt', 10, 200, 10, function (v) { return v + 'k'; });
    const view = el('div', null, host), out = U.out(host);
    function draw() {
      const c = T.countParams({ L: o.L, H: o.H, E: o.E, Vs: o.Vs * 1000, Vt: o.Vt * 1000, cell: 'lstm' }), M = function (x) { return (x / 1e6).toFixed(x < 1e6 ? 2 : 0) + 'M'; };
      U.hbars(view, [['source embeddings', c.embS, C.teal], ['target embeddings', c.embT, C.teal], ['encoder LSTM', c.enc, C.enc], ['decoder LSTM', c.dec, C.dec], ['softmax weights', c.soft, C.orange], ['all biases', c.biases + c.softBias, C.grey]].map(function (r) { return { label: r[0], value: r[1] / 1e6, color: r[2], note: M(r[1]) }; }), { labelW: 140 });
      const big = c.embS + c.embT + c.enc + c.dec + c.soft, all = big + c.biases + c.softBias;
      out.innerHTML = 'without biases: <b>' + M(big) + '</b> · with biases: ' + U.int(all) + ' · recurrent part: ' + M(c.enc + c.dec) + '. ' + (o.L === 4 && o.H === 1000 && o.E === 1000 && o.Vs === 160 && o.Vt === 80 ? 'This is exactly the 64M recurrent (32M + 32M) the paper states, and the <b>384M</b> of the arXiv version; the NIPS version prints “380M”.' : '');
    }
    draw();
  };
  W.langPairs = function (host) {
    Book.head(host, 'Why two LSTMs? Mix and match', 'With a separate encoder per source language and a separate decoder per target language, pairs can share parts. Tick the languages.');
    const src = ['English', 'German', 'Spanish'], tgt = ['French', 'Italian', 'Dutch'], on = { English: 1, French: 1, German: 1 }, ctl = el('div', { class: 'controls' }, host), view = el('div', null, host), out = U.out(host);
    src.concat(tgt).forEach(function (n) { const lab = el('label', null, ctl), cb = el('input', { type: 'checkbox' }, lab); cb.checked = !!on[n]; lab.appendChild(document.createTextNode(' ' + n)); cb.addEventListener('change', function () { on[n] = cb.checked; draw(); }); });
    function draw() {
      const a = src.filter(function (n) { return on[n]; }), b = tgt.filter(function (n) { return on[n]; }); view.innerHTML = ''; const svg = U.svg(view, 600, 150, 420);
      a.forEach(function (n, i) { U.box(svg, 60, 10 + i * 46, 150, 34, { t: n + ' encoder', fill: U.rgba(C.enc, 0.16), stroke: C.enc }); b.forEach(function (_, j) { U.arrow(svg, 210, 27 + i * 46, 388, 27 + j * 46, { color: 'var(--muted)' }); }); });
      b.forEach(function (n, j) { U.box(svg, 390, 10 + j * 46, 150, 34, { t: n + ' decoder', fill: U.rgba(C.dec, 0.16), stroke: C.dec }); });
      out.innerHTML = a.length + ' encoder(s) + ' + b.length + ' decoder(s) = <b>' + (a.length + b.length) + '</b> LSTMs serve <b>' + a.length * b.length + '</b> language pairs. (The idea comes from Kalchbrenner and Blunsom; the paper itself trained only English → French.)';
    }
    draw();
  };

  // ---------------------------------------------------------------- ch-reverse
  W.reverseDist = function (host) {
    Book.head(host, 'Distances between words that belong together', 'A sentence of n words whose translation follows the same order. Each arc joins a source word to its translation; its length is how many steps the network must remember across.');
    const ctl = el('div', { class: 'controls' }, host); let n = 5, rev = true;
    Book.slider(ctl, 'words n', 2, 9, 1, n, function (v) { n = v; draw(); }); Book.select(ctl, 'source', [{ value: 'r', label: 'reversed' }, { value: 'f', label: 'forward' }], 'r', function (v) { rev = v === 'r'; draw(); });
    const view = el('div', null, host), out = U.out(host);
    function draw() {
      view.innerHTML = ''; const svg = U.svg(view, 680, 210, 520), X = function (p) { return 30 + p * (620 / (2 * n - 1)); }, d = [];
      for (let i = 0; i < n; i++) {
        const ps = rev ? n - 1 - i : i, pt = n + i, a = X(ps), b = X(pt), k = pt - ps; d.push(k);
        S('path', { d: 'M' + a + ' 150 Q' + (a + b) / 2 + ' ' + (150 - 24 - k * 9 * Math.min(1, 9 / n)) + ' ' + b + ' 150', fill: 'none', stroke: Book.palette[i % 8], 'stroke-width': 2.2 }, svg);
        U.text(svg, a, 172, 'abcdefghi'[i], { m: 1, b: 1, c: Book.palette[i % 8], s: 15 }); U.text(svg, b, 172, 'αβγδεζηθι'[i], { m: 1, b: 1, c: Book.palette[i % 8], s: 15 });
      }
      U.text(svg, (X(0) + X(n - 1)) / 2, 196, 'encoder reads', { s: 11 }); U.text(svg, (X(n) + X(2 * n - 1)) / 2, 196, 'decoder writes', { s: 11 });
      out.innerHTML = 'distances: ' + d.join(', ') + ' · average <b>' + U.f(ML.mean(d), 1) + '</b> · smallest (minimal time lag) <b>' + Math.min.apply(null, d) + '</b>. ' + (rev ? 'Reversing leaves the average at n = ' + n + ', but the first pairs are now next door.' : 'Forward, every pair is exactly n = ' + n + ' steps apart.');
    }
    draw();
  };
  W.lagTable = function (host) {
    Book.head(host, 'What reversal does not do', 'Real word orders differ between languages. Choose a pair from the toy corpus: distances are counted along the encoder–decoder chain using the hand-drawn alignment.');
    const L = [['Mary does not see the cat', 'Marie ne voit pas le chat', [[0, 0], [1, 1], [2, 3], [3, 2], [4, 4], [5, 5]]], ['the happy dog sees Mary', 'le chien heureux voit Marie', [[0, 0], [1, 2], [2, 1], [3, 3], [4, 4]]], ['I gave her a card in the garden', 'je lui ai donné une carte dans le jardin', [[0, 0], [1, 3], [2, 1], [3, 4], [4, 5], [5, 6], [6, 7], [7, 8]]], ['Mary is admired by John', 'Jean admire Marie', [[0, 2], [2, 1], [4, 0]]]];
    const ctl = el('div', { class: 'controls' }, host); let k = 2; Book.select(ctl, '', L.map(function (q, i) { return { value: i, label: q[0] + ' → ' + q[1] }; }), k, function (v) { k = +v; draw(); }); const view = el('div', null, host), out = U.out(host);
    function draw() {
      const q = L[k], a = q[0].split(' '), b = q[1].split(' '), n = a.length, F = q[2].map(function (p) { return n + p[1] - p[0]; }), R = q[2].map(function (p) { return n + p[1] - (n - 1 - p[0]); }); view.innerHTML = '';
      U.table(view, ['source word', 'translation', 'distance, forward', 'distance, reversed'], q[2].map(function (p, i) { return [a[p[0]], b[p[1]], String(F[i]), '<b>' + R[i] + '</b>']; }));
      out.innerHTML = 'forward: average ' + U.f(ML.mean(F), 1) + ', smallest ' + Math.min.apply(null, F) + ' · reversed: average ' + U.f(ML.mean(R), 1) + ', smallest <b>' + Math.min.apply(null, R) + '</b>. ' + (k === 3 ? 'When the orders of the two languages are opposite, reversal gains nothing: forward would have been the close one.' : 'The minimal time lag collapses; the last words get farther away.');
    }
    draw();
  };

  // ---------------------------------------------------------------- ch-race
  W.raceRev = function (host) {
    Book.head(host, 'Forward against reversed, live', 'Two identical LSTMs (32 cells) learn a made-up language of 8 words, sentences of 3–6 words, translated word for word. Paper’s recipe: weights ±0.08, SGD with rate 0.7, clipping at 5. Only the reading order differs. (Toy, about 15 s.)');
    const ctl = el('div', { class: 'controls' }, host); let seed = 1; Book.select(ctl, 'random start', [1, 2, 3], 1, function (v) { seed = +v; }); Book.button(ctl, 'Race ▶', go, 'primary');
    const plot = el('div', null, host), out = U.out(host); let run = null; const N = 1600;
    function go() {
      if (run) run.stop(); const D = T.dictTask({ words: 8, min: 3, max: 6, train: 3000, test: 60 }), ms = [false, true].map(function (rv) { return new T.Model({ Vs: 10, Vt: 10, E: 16, H: 32, L: 1, seed: seed, reverse: rv }); }), r = ML.rng(seed + 50), hist = [[], []]; let k = 0;
      run = U.run(function () {
        if (k % 50 === 0) ms.forEach(function (m, i) { hist[i].push([k, m.perplexity(D.test)]); });
        const b = Array.from({ length: 16 }, function () { return D.train[r.int(3000)]; }); ms.forEach(function (m) { m.step(b, { lr: 0.7, clip: 5 }); }); return ++k <= N;
      }, function () {
        U.lines(plot, [{ name: 'forward source', color: C.fwd, marker: 'none', points: hist[0] }, { name: 'reversed source', color: C.rev, marker: 'none', points: hist[1] }], { xmin: 0, xmax: N, ymin: 1, ymax: 10, xticks: [0, 400, 800, 1200, 1600], xlabel: 'training steps', ylabel: 'held-out perplexity', height: 220 });
        out.innerHTML = 'step ' + Math.min(k, N) + ': forward <b style="color:' + C.fwd + '">' + f2(hist[0][hist[0].length - 1][1]) + '</b>, reversed <b style="color:' + C.rev + '">' + f2(hist[1][hist[1].length - 1][1]) + '</b> (toy). Look for the flat stretch near 5.5: both models are stuck guessing (which words exist, when to stop) until they discover that the source matters.';
      }, function () {
        const ex = ms.map(function (m) { return D.test.filter(function (q) { return T.greedy(m, q.s).best.join() === q.t.join(); }).length; });
        out.innerHTML += '<br>Whole sentences right after training: forward <b>' + ex[0] + '/60</b>, reversed <b>' + ex[1] + '/60</b> (toy).';
      });
    }
    go();
  };
  W.firstWord = function (host) {
    Book.head(host, 'Who learns which word first?', 'While training the same two models, we measure how often each output position is right (1st, 2nd … 5th word). Does reversal only help the early words? (Toy, live, Adam for speed.)');
    const ctl = el('div', { class: 'controls' }, host); Book.button(ctl, 'Train ▶', go, 'primary'); const view = el('div', { class: 'grid2' }, host), A = el('div', null, view), B = el('div', null, view), out = U.out(host); let run = null; const N = 500;
    function go() {
      if (run) run.stop(); const D = T.dictTask({ words: 8, min: 5, max: 5, train: 3000, test: 60, seed: 8 }), ms = [false, true].map(function (rv) { return new T.Model({ Vs: 10, Vt: 10, E: 16, H: 32, L: 1, seed: 2, reverse: rv }); }), r = ML.rng(52), hist = [0, 1].map(function () { return ML.range(5).map(function () { return []; }); }); let k = 0;
      run = U.run(function () {
        if (k % 25 === 0) ms.forEach(function (m, i) { const ok = ML.zeros(5); D.test.forEach(function (q) { m.score(q.s, q.t).steps.slice(0, 5).forEach(function (s, t) { if (ML.argmax(Array.from(s.probs)) === q.t[t]) ok[t]++; }); }); ok.forEach(function (v, t) { hist[i][t].push([k, 100 * v / 60]); }); });
        const b = Array.from({ length: 16 }, function () { return D.train[r.int(3000)]; }); ms.forEach(function (m) { m.step(b, { lr: 0.005, clip: 5, opt: 'adam' }); }); return ++k <= N;
      }, function () {
        [A, B].forEach(function (h, i) { U.lines(h, hist[i].map(function (p, t) { return { name: 'word ' + (t + 1), color: Book.palette[t], marker: 'none', points: p }; }), { xmin: 0, xmax: N, ymin: 0, ymax: 100, xticks: [0, 250, 500], xlabel: (i ? 'reversed' : 'forward') + ': steps', ylabel: 'correct (%)', width: 340, height: 240 }); });
        out.innerHTML = 'step ' + Math.min(k, N) + ' · left: forward source, right: reversed source (toy).';
      });
    }
    go();
  };

  // ---------------------------------------------------------------- ch-comm
  W.gradComm = function (host) {
    Book.head(host, 'Can the error reach the source words?', 'A heat map of gradients: row = output position whose loss we look at, column = source word. The number is how strongly that loss pulls on that word’s vector, averaged over 12 sentences of 6 words. Compare untrained models.');
    const ctl = el('div', { class: 'controls' }, host); let init = 0.08; Book.slider(ctl, 'weights drawn from ±', 0.04, 0.6, 0.04, init, function (v) { init = v; draw(); }, f2);
    const view = el('div', { class: 'grid2' }, host), out = U.out(host), n = 6;
    function map(rv) {
      const G = ML.mat(n, n), m = new T.Model({ Vs: 10, Vt: 10, E: 16, H: 32, L: 1, seed: 3, init: init, reverse: rv }), r = ML.rng(5);
      for (let k = 0; k < 12; k++) { const s = Array.from({ length: n }, function () { return 2 + r.int(8); }); for (let t = 0; t < n; t++) { m.zeroGrad(); const q = m.accumulate(s, s.slice(), 1, { trace: true, onlyStep: t }); q.trace.forEach(function (v, p) { const src = rv ? n - 1 - p : p; G[t][src] += ML.norm(Array.from(v)) / 12; }); } }
      return G;
    }
    function draw() {
      view.innerHTML = ''; const Gs = [map(false), map(true)], mx = Math.max.apply(null, Gs.map(function (G) { return Math.max.apply(null, G.map(function (r) { return Math.max.apply(null, r); })); }));
      Gs.forEach(function (G, i) { const h = el('div', null, view), svg = S('svg', { viewBox: '0 0 250 250', style: 'width:100%' }, h); U.text(svg, 138, 14, i ? 'reversed source' : 'forward source', { b: 1 }); G.forEach(function (row, t) { U.text(svg, 36, 46 + t * 34, 'αβγδεζ'[t], { m: 1, b: 1 }); row.forEach(function (v, s) { if (!t) U.text(svg, 68 + s * 32, 242, 'abcdef'[s], { m: 1, b: 1 }); const L = Math.max(0, 1 + Math.log10(v / mx) / 4); S('rect', { x: 53 + s * 32, y: 25 + t * 34, width: 30, height: 32, rx: 3, fill: U.rgba(i ? C.rev : C.fwd, 0.05 + 0.9 * L), stroke: s === t ? 'var(--ink)' : 'none', 'stroke-width': 1.6 }, svg); }); }); });
      const diag = Gs.map(function (G) { return G[0][0]; });
      out.innerHTML = 'Colour is on a log scale. Outlined cells are the pairs that belong together. First output ↔ first source word: forward ' + U.sci2(diag[0]) + ', reversed <b>' + U.sci2(diag[1]) + '</b>, a ratio of about <b>' + U.sci(diag[1] / diag[0]) + '</b> (toy, untrained). That short bridge is where “communication” can start.';
    }
    draw();
  };
  U.sci2 = function (x) { const e = Math.floor(Math.log10(x)); return U.f(x / Math.pow(10, e), 1) + '×' + U.p10(e); };
})();
