/* Widgets for the hero and Part I (foundations) of the Seq2Seq book. */
(function () {
  'use strict';
  const Book = window.Book, W = Book.widgets, el = Book.el, S = Book.svg, ML = window.ML, T = window.S2S, U = window.SU, C = U.C;

  // ---------------------------------------------------------------- hero: read, compress, write (pretrained toy translator)
  W.heroDemo = function (host) {
    Book.head(host, 'Read a sentence, squeeze it into a vector, write it in French',
      'A real (tiny) encoder–decoder network runs in this page. It reads the English words <em>backwards</em>, one at a time, into a list of numbers; then a second network writes French from those numbers alone. Pick a sentence.');
    const P = T.petit(), m = T.pretrained('main');
    const list = ['she gave me a card in the garden', 'John is in love with Mary', 'the small cat does not see the happy dog', 'in the garden , I gave her a card', 'the girl is admired by the happy dog in the house'];
    const ctl = el('div', { class: 'controls' }, host); let src = list[0], timer = null;
    Book.select(ctl, '', list, src, function (v) { src = v; play(); });
    Book.button(ctl, 'Play ▶', function () { play(); }, 'primary');
    const a = el('div', null, host), b = el('div', { style: 'margin:8px 0' }, host), c = el('div', null, host), bars = el('div', null, host), out = U.out(host);
    function play() {
      clearTimeout(timer);
      const ids = P.src.encode(src), e = m.encode(ids, true), L = m.o.L; let st = e.final, prev = T.EOS, t = -1; const wr = [], rec = [];
      for (let k = 0; k < 20; k++) { const r = m.decStep(prev, st); st = r.state; const q = Array.from(r.probs), id = ML.argmax(q); rec.push({ q: q, id: id, st: st }); if (id === T.EOS) break; prev = id; }
      const n = e.ids.length;
      (function tick() {
        t++;
        a.innerHTML = ''; U.words(a, e.ids.map(function (i, k) { return { w: P.src.words[i], cls: k === t ? 'hl' : (k < t ? 'ok' : '') }; }), 'reads');
        const s = t < n ? e.states[Math.min(t + 1, n)] : (t - n < rec.length ? rec[t - n].st : rec[rec.length - 1].st);
        b.innerHTML = ''; U.strip(b, Array.from(s[L - 1].h), { cell: 15, label: 'the network’s state (top layer, ' + m.o.H + ' numbers)', max: 0.9, maxw: 520 });
        c.innerHTML = '';
        const k = t - n;
        if (k >= 0 && k < rec.length) wr.push(rec[k].id);
        U.words(c, wr.length ? wr.map(function (i, j) { return { w: i === T.EOS ? '⟨EOS⟩' : P.tgt.words[i], cls: j === wr.length - 1 ? 'hl' : '' }; }) : [{ w: '…', cls: 'mask' }], 'writes');
        bars.innerHTML = '';
        if (k >= 0 && k < rec.length) {
          ML.topk(rec[k].q, 3).forEach(function (v) { const row = el('div', { style: 'display:grid;grid-template-columns:96px 1fr 60px;gap:8px;align-items:center;font:12.5px var(--font-mono)' }, bars); el('span', { text: v === T.EOS ? '⟨EOS⟩' : P.tgt.words[v] }, row); el('div', { class: 'bar-h', style: 'height:10px;width:' + Math.max(1, 100 * rec[k].q[v]) + '%' }, row); el('span', { text: U.pct(rec[k].q[v], 1) }, row); });
          out.innerHTML = 'Writing: the bars show the network’s probability for the next French word. It stops when it writes the end-of-sentence symbol ⟨EOS⟩.';
        } else if (t < n) out.innerHTML = 'Reading word ' + (t + 1) + ' of ' + n + ', last word first. Nothing is written yet; only the state changes.';
        if (k >= rec.length - 1) { out.innerHTML = 'Done: <b>' + U.esc(P.tgt.decode(wr).join(' ')) + '</b>. The whole English sentence had to pass through the state (toy network, ' + U.int(m.n) + ' parameters; the paper’s had about 380 million).'; return; }
        timer = setTimeout(tick, t < n ? 420 : 560);
      })();
    }
    play();
  };

  // ---------------------------------------------------------------- ch-seq
  W.fixedSlots = function (host) {
    Book.head(host, 'A network with a fixed number of slots', 'This network was built with exactly 5 input slots. Type sentences of different lengths and see what it is forced to do.');
    const ctl = el('div', { class: 'controls' }, host), inp = el('input', { type: 'text', value: 'she gave me a card in the garden', style: 'width:min(100%,380px)' }, ctl);
    const view = el('div', null, host), out = U.out(host);
    function draw() {
      const w = inp.value.trim().split(/\s+/).filter(Boolean), slots = []; view.innerHTML = '';
      for (let i = 0; i < 5; i++) slots.push(w[i] ? { w: w[i], cls: 'ok' } : { w: '(empty)', cls: 'mask' });
      U.words(view, slots, 'slots'); const lost = w.slice(5);
      if (lost.length) U.words(view, lost.map(function (x) { return { w: x, cls: 'bad' }; }), 'cut off');
      out.innerHTML = w.length > 5 ? '<b>' + lost.length + '</b> word' + (lost.length > 1 ? 's do' : ' does') + ' not fit. The network never sees ' + (lost.length > 1 ? 'them' : 'it') + '.' : w.length < 5 ? (5 - w.length) + ' slot' + (w.length < 4 ? 's are' : ' is') + ' padded with nothing. The same word landing in another slot meets different weights.' : 'A perfect fit, by luck: real sentences do not all have 5 words.';
    }
    inp.addEventListener('input', draw); draw();
  };
  const PAIRS = [
    ['John sees Mary', 'Jean voit Marie', [[0, 0], [1, 1], [2, 2]], 'Same length, same order: the easy case.'],
    ['the happy dog sees Mary', 'le chien heureux voit Marie', [[0, 0], [1, 2], [2, 1], [3, 3], [4, 4]], 'Same length, but two words swap: most French adjectives follow the noun. The lines cross, so the alignment is not monotonic.'],
    ['Mary does not see the cat', 'Marie ne voit pas le chat', [[0, 0], [1, 1], [2, 1], [2, 3], [3, 2], [4, 4], [5, 5]], 'One English idea (“does not”) is split around the French verb (“ne … pas”).'],
    ['John is in love with the cat', 'Jean est amoureux du chat', [[0, 0], [1, 1], [2, 2], [3, 2], [4, 3], [5, 3], [6, 4]], 'Seven words become five: “in love” → “amoureux”, “with the” → “du”.'],
    ['I gave her a card', 'je lui ai donné une carte', [[0, 0], [1, 2], [1, 3], [2, 1], [3, 4], [4, 5]], 'Five words become six, and the pronoun jumps in front of the verb.']
  ];
  W.alignView = function (host) {
    Book.head(host, 'Which word translates which?', 'Lines join words that translate each other (an <em>alignment</em>). Try the five pairs and watch the lengths and the crossings.');
    const ctl = el('div', { class: 'controls' }, host); let k = 1;
    Book.select(ctl, 'pair', PAIRS.map(function (p, i) { return { value: i, label: p[0] }; }), k, function (v) { k = +v; draw(); });
    const view = el('div', null, host), out = U.out(host);
    function draw() {
      const p = PAIRS[k], a = p[0].split(' '), b = p[1].split(' '); view.innerHTML = '';
      const svg = U.svg(view, 620, 150, 480), X = function (i, n) { return 310 + (i - (n - 1) / 2) * Math.min(96, 590 / n); };
      p[2].forEach(function (q) { const cr = p[2].some(function (z) { return (z[0] - q[0]) * (z[1] - q[1]) < 0; }); S('line', { x1: X(q[0], a.length), y1: 42, x2: X(q[1], b.length), y2: 108, stroke: cr ? C.orange : C.teal, 'stroke-width': 2 }, svg); });
      a.forEach(function (w, i) { U.text(svg, X(i, a.length), 32, w, { s: 14, b: 1 }); }); b.forEach(function (w, i) { U.text(svg, X(i, b.length), 128, w, { s: 14, b: 1, c: 'var(--accent)' }); });
      let cr = 0; p[2].forEach(function (q, i) { p[2].slice(i + 1).forEach(function (z) { if ((q[0] - z[0]) * (q[1] - z[1]) < 0) cr++; }); });
      out.innerHTML = 'English: <b>' + a.length + '</b> words · French: <b>' + b.length + '</b> words · crossing pairs of lines: <b>' + cr + '</b>. ' + p[3];
    }
    draw();
  };

  // ---------------------------------------------------------------- ch-words
  const RANK = 'the a in is and I to of she he me her him gave card garden cat dog house John Mary sees loves book flower small happy admires respects given by board phone member director says Audi Ulrich Hackenberg Rosenker'.split(' ');
  W.vocabUnk = function (host) {
    Book.head(host, 'A fixed vocabulary, and everything else', 'The word list below is ranked from most to least common (toy list). Keep only the top K words; every other word becomes UNK.');
    const ctl = el('div', { class: 'controls' }, host); let K = 30;
    Book.slider(ctl, 'vocabulary size K', 5, RANK.length, 1, K, function (v) { K = v; draw(); });
    const inp = el('input', { type: 'text', value: 'Ulrich Hackenberg gave her a small phone', style: 'width:min(100%,360px)' }, ctl);
    const view = el('div', null, host), out = U.out(host);
    function draw() {
      const voc = RANK.slice(0, K), w = inp.value.trim().split(/\s+/).filter(Boolean); view.innerHTML = '';
      U.words(view, w.map(function (x) { return { w: x }; }), 'sentence');
      U.words(view, w.map(function (x) { const ok = voc.indexOf(x) >= 0; return { w: ok ? x : 'UNK', cls: ok ? 'ok' : 'bad' }; }), 'model sees');
      U.words(view, w.map(function (x) { const i = voc.indexOf(x); return { w: i >= 0 ? String(i + 2) : '1', cls: 'mask' }; }), 'as numbers');
      const u = w.filter(function (x) { return voc.indexOf(x) < 0; }).length;
      out.innerHTML = u + ' of ' + w.length + ' words are out of vocabulary. Numbers: 0 is kept for ⟨EOS⟩ and 1 for UNK, so the first listed word is 2. All UNKs look identical to the model.';
    }
    inp.addEventListener('input', draw); draw();
  };
  W.embedLookup = function (host) {
    Book.head(host, 'An embedding is a row in a table', 'These are the real English word vectors learned by this book’s toy translator (' + 16 + ' numbers each). Choose a word; its neighbours are the words whose vectors point the same way.');
    const P = T.petit(), m = T.pretrained('main'), words = P.src.words.slice(2);
    const ctl = el('div', { class: 'controls' }, host); let w = 'garden';
    Book.select(ctl, 'word', words, w, function (v) { w = v; draw(); });
    const view = el('div', null, host), out = U.out(host);
    const V = function (x) { return Array.from(m.embS(P.src.index[x])); };
    function draw() {
      view.innerHTML = ''; const id = P.src.index[w]; el('div', { class: 'note', html: 'word “' + U.esc(w) + '” → number <b>' + id + '</b> → row ' + id + ' of the table:' }, view);
      const mx = 1.3; U.strip(view, V(w), { cell: 30, max: mx, numbers: true, digits: 1, maxw: 520 });
      const nn = words.filter(function (x) { return x !== w; }).map(function (x) { return [x, ML.cosine(V(w), V(x))]; }).sort(function (a, b) { return b[1] - a[1]; });
      el('div', { class: 'note', text: 'Most similar (cosine), then least similar:' }, view);
      nn.slice(0, 2).concat(nn.slice(-1)).forEach(function (q) { U.strip(view, V(q[0]), { cell: 16, max: mx, label: q[0] + '   ' + U.f(q[1], 2), maxw: 300 }); });
      out.innerHTML = 'Closest word to “' + U.esc(w) + '”: <b>' + U.esc(nn[0][0]) + '</b> (cosine ' + U.f(nn[0][1]) + ', toy). Nobody told the network; the vectors are parameters, trained like all the others.';
    }
    draw();
  };

  // ---------------------------------------------------------------- ch-neuron
  W.matVec = function (host) {
    Book.head(host, 'A matrix times a vector, one row at a time', 'Each row of W is one neuron’s weights. Step through the rows; then pass the result through a squashing function.');
    const Wm = [[0.5, -1, 2], [1, 1, 0], [-1.5, 0.5, 1], [0, 2, -1]], x = [1, 0.5, -0.5]; let r = 0, fn = 'sigm';
    const ctl = el('div', { class: 'controls' }, host);
    Book.slider(ctl, 'x₁', -2, 2, 0.5, x[0], function (v) { x[0] = v; draw(); }); Book.slider(ctl, 'x₂', -2, 2, 0.5, x[1], function (v) { x[1] = v; draw(); }); Book.slider(ctl, 'x₃', -2, 2, 0.5, x[2], function (v) { x[2] = v; draw(); });
    Book.button(ctl, 'Next row', function () { r = (r + 1) % 4; draw(); }, 'primary');
    Book.select(ctl, 'squash with', ['sigm', 'tanh'], fn, function (v) { fn = v; draw(); });
    const view = el('div', null, host), out = U.out(host);
    function draw() {
      view.innerHTML = ''; const z = ML.matvec(Wm, x), f = function (v) { return fn === 'sigm' ? ML.sigmoid(v) : Math.tanh(v); };
      U.table(view, ['row of W', 'W·x', fn + '(W·x)'], Wm.map(function (row, i) { return { cells: ['<span style="' + (i === r ? 'color:var(--accent);font-weight:700' : '') + '">(' + row.map(function (v) { return U.f(v, 1); }).join(', ') + ')</span>', U.f(z[i]), '<b>' + U.f(f(z[i]), 3) + '</b>'] }; }));
      out.innerHTML = 'row ' + (r + 1) + ': ' + Wm[r].map(function (v, j) { return '(' + U.f(v, 1) + ')(' + U.f(x[j], 1) + ')'; }).join(' + ') + ' = <b>' + U.f(z[r]) + '</b>, squashed to <b>' + U.f(f(z[r]), 3) + '</b>. Four neurons, 4 × 3 = 12 weights.';
    }
    draw();
  };
  W.squash = function (host) {
    Book.head(host, 'Two squashing functions', 'Sigmoid (the paper’s “sigm”) squeezes any number into 0…1; tanh squeezes into −1…1. Move the input and read the output and the slope: slopes will matter a lot in Part II.');
    const ctl = el('div', { class: 'controls' }, host); let z = 1;
    Book.slider(ctl, 'input z', -6, 6, 0.1, z, function (v) { z = v; draw(); }, function (v) { return U.f(v, 1); });
    const view = el('div', null, host), out = U.out(host), xs = ML.linspace(-6, 6, 121);
    function draw() {
      const s = ML.sigmoid(z), t = Math.tanh(z);
      const r = U.lines(view, [{ name: 'sigm', color: C.blue, marker: 'none', points: xs.map(function (x) { return [x, ML.sigmoid(x)]; }) }, { name: 'tanh', color: C.orange, marker: 'none', points: xs.map(function (x) { return [x, Math.tanh(x)]; }) }], { xmin: -6, xmax: 6, ymin: -1, ymax: 1, xticks: [-6, -3, 0, 3, 6], xlabel: 'z', height: 200 });
      S('circle', { cx: r.X(z), cy: r.Y(s), r: 5, fill: C.blue }, r.svg); S('circle', { cx: r.X(z), cy: r.Y(t), r: 5, fill: C.orange }, r.svg);
      out.innerHTML = 'sigm(' + U.f(z, 1) + ') = <b>' + U.f(s, 3) + '</b>, slope ' + U.f(s * (1 - s), 3) + ' (never above 0.25) · tanh = <b>' + U.f(t, 3) + '</b>, slope ' + U.f(1 - t * t, 3) + ' (never above 1).';
    }
    draw();
  };

  // ---------------------------------------------------------------- ch-softmax
  W.softmaxCost = function (host) {
    Book.head(host, 'What a softmax over a whole vocabulary costs', 'For one output word, the network computes one score per vocabulary word: one row of weights times the state. Set the sizes; the defaults are the paper’s.');
    const ctl = el('div', { class: 'controls' }, host); let V = 80, H = 1000;
    Book.slider(ctl, 'vocabulary (thousands)', 1, 160, 1, V, function (v) { V = v; draw(); }, function (v) { return v + 'k'; }); Book.slider(ctl, 'state size', 100, 2000, 100, H, function (v) { H = v; draw(); });
    const view = el('div', null, host), out = U.out(host);
    function draw() {
      const soft = V * 1000 * H, lstm = 4 * 4 * H * 2 * H;
      U.hbars(view, [{ label: 'softmax scores', value: soft / 1e6, color: C.dec, note: (soft / 1e6).toFixed(0) + 'M' }, { label: '4 LSTM layers', value: lstm / 1e6, color: C.enc, note: (lstm / 1e6).toFixed(0) + 'M' }], { labelW: 120, max: Math.max(soft, lstm) / 1e6 * 1.15 });
      out.innerHTML = 'Multiplications for <b>one</b> output word: ' + U.int(V * 1000) + ' × ' + U.int(H) + ' = <b>' + (soft / 1e6).toFixed(0) + ' million</b> for the softmax, against about ' + (lstm / 1e6).toFixed(0) + ' million for four LSTM layers. This is why half of the paper’s GPUs did nothing but the softmax.';
    }
    draw();
  };

  // ---------------------------------------------------------------- ch-descent
  W.noisyGrad = function (host) {
    Book.head(host, 'Minibatches: a cheap, noisy guess at the gradient', 'The true gradient of this toy problem (average over 10,000 examples) is 1. Each dot is the estimate from one random minibatch. Change the batch size.');
    const ctl = el('div', { class: 'controls' }, host); let k = 4, seed = 1;
    const sizes = [1, 8, 16, 32, 64, 128, 256];
    Book.slider(ctl, 'batch size', 0, 6, 1, k, function (v) { k = v; draw(); }, function (v) { return sizes[v]; }); Book.button(ctl, 'New minibatches', function () { seed++; draw(); });
    const view = el('div', null, host), out = U.out(host);
    function draw() {
      const r = ML.rng(seed * 31), n = sizes[k], est = Array.from({ length: 60 }, function () { let s = 0; for (let i = 0; i < n; i++) s += r.normal(1, 4); return s / n; });
      view.innerHTML = ''; const svg = U.svg(view, 620, 110), X = function (v) { return 310 + (v - 1) * 34; };
      S('line', { x1: 10, x2: 610, y1: 78, y2: 78, stroke: 'var(--line)' }, svg); S('line', { x1: X(1), x2: X(1), y1: 14, y2: 84, stroke: C.red, 'stroke-dasharray': '4 3' }, svg); U.text(svg, X(1), 100, 'true gradient = 1', { c: C.red });
      [-6, -2, 4, 8].forEach(function (v) { U.text(svg, X(v), 100, U.f(v, 0), { s: 11 }); });
      est.forEach(function (v, i) { S('circle', { cx: Math.max(12, Math.min(608, X(v))), cy: 22 + (i * 17 % 50), r: 4, fill: 'var(--accent)', 'fill-opacity': 0.6 }, svg); });
      out.innerHTML = 'batch of <b>' + n + '</b>: spread of the estimates ≈ <b>' + U.f(Math.sqrt(ML.variance(est))) + '</b> (theory: 4/√' + n + ' = ' + U.f(4 / Math.sqrt(n)) + '). The paper uses 128 sentences per step.';
    }
    draw();
  };

  // ---------------------------------------------------------------- ch-lm: a bigram language model of the toy French
  function bigram() {
    if (T._bi) return T._bi; const P = T.petit(), V = P.tgt.size, c = ML.mat(V, V, function () { return 0.002; });
    P.rows.forEach(function (q) { let p = T.EOS; q.t.concat([T.EOS]).forEach(function (w) { c[p][w] += 1; p = w; }); });
    return (T._bi = { P: P, p: c.map(function (r) { r[1] = 0; const s = ML.sum(r); return r.map(function (x) { return x / s; }); }) });
  }
  T.bigram = bigram;
  W.chainRule = function (host) {
    Book.head(host, 'Build a sentence, word by word', 'A simple language model (it counts which word follows which in this book’s toy French) offers likely next words. Click to add a word; the probability of the sentence is the product of all the steps.');
    const B = bigram(), P = B.P; let ids = [];
    const ctl = el('div', { class: 'controls' }, host); Book.button(ctl, 'Start again', function () { ids = []; draw(); }); Book.button(ctl, 'Undo', function () { ids.pop(); draw(); });
    const view = el('div', null, host), next = el('div', null, host), out = U.out(host);
    const nm = function (i) { return i === T.EOS ? '⟨EOS⟩' : P.tgt.words[i]; };
    function draw() {
      view.innerHTML = ''; next.innerHTML = ''; let p = 1, prev = T.EOS; const parts = [];
      ids.forEach(function (w) { const q = B.p[prev][w]; p *= q; parts.push(U.f(q, 3)); prev = w; });
      U.words(view, ids.length ? ids.map(function (w) { return { w: nm(w), cls: w === T.EOS ? 'hl' : 'ok' }; }) : [{ w: '(nothing yet)', cls: 'mask' }], 'sentence');
      const ended = ids[ids.length - 1] === T.EOS;
      if (!ended) U.words(next, ML.topk(B.p[prev], 8).map(function (w) { return { w: nm(w) + '  ' + U.pct(B.p[prev][w], 1), on: function () { ids.push(w); draw(); } }; }), 'next?');
      out.innerHTML = parts.length ? 'p = ' + parts.join(' × ') + ' = <b>' + (p < 1e-4 ? p.toExponential(2) : p.toFixed(5)) + '</b>' + (ended ? '. Finished: ⟨EOS⟩ is part of the sentence and has a probability too.' : '. Not finished until you pick ⟨EOS⟩.') : 'Click a word to begin. The first choices are the words that start sentences.';
    }
    draw();
  };
  W.eosMass = function (host) {
    Book.head(host, 'Why a sentence needs an end symbol', 'Suppose that after every word the model stops with probability e. The bars are the total probability of all sentences with exactly n words.');
    const ctl = el('div', { class: 'controls' }, host); let e = 0.2;
    Book.slider(ctl, 'p(⟨EOS⟩) after each word', 0.02, 0.8, 0.02, e, function (v) { e = v; draw(); }, function (v) { return U.f(v); });
    const view = el('div', null, host), out = U.out(host);
    function draw() {
      const d = ML.range(15).map(function (n) { return { n: n + 1, v: Math.pow(1 - e, n) * e }; }), s = ML.sum(d.map(function (x) { return x.v; }));
      Book.chart.bars(view, d.map(function (x) { return { label: x.n, value: x.v, note: x.v >= 0.02 ? x.v.toFixed(2) : '' }; }), { max: Math.max(0.2, e * 1.15), height: 190, ylabel: 'probability', tickFmt: function (v) { return v.toFixed(2); } });
      out.innerHTML = 'lengths 1–15 hold <b>' + U.f(s, 3) + '</b> of the probability; longer sentences share the remaining ' + U.f(1 - s, 3) + '. Everything adds up to 1, so all sentences of all lengths compete fairly. Without ⟨EOS⟩, the 1-word sentences alone would already add up to 1, the 2-word ones to another 1, and so on.';
    }
    draw();
  };

  // ---------------------------------------------------------------- ch-perp
  W.perpCalc = function (host) {
    Book.head(host, 'From probabilities to perplexity', 'A model gave these probabilities to the five correct words of a sentence (the last is ⟨EOS⟩). Change them and watch the log-probability and the perplexity.');
    const p = [0.5, 0.25, 0.9, 0.1, 0.8], nm = ['le', 'chat', 'voit', 'Marie', '⟨EOS⟩'];
    const ctl = el('div', { class: 'controls' }, host);
    p.forEach(function (v, i) { Book.slider(ctl, nm[i], 0.01, 1, 0.01, v, function (x) { p[i] = x; draw(); }, function (x) { return U.f(x); }); });
    const view = el('div', null, host), out = U.out(host);
    function draw() {
      const l = p.map(Math.log), s = ML.sum(l), pp = Math.exp(-s / 5); view.innerHTML = '';
      U.table(view, ['word', 'probability', 'ln p'], nm.map(function (w, i) { return [U.esc(w), U.f(p[i]), U.f(l[i], 3)]; }));
      out.innerHTML = 'product = <b>' + Math.exp(s).toPrecision(3) + '</b> · sum of logs = <b>' + U.f(s, 3) + '</b> · average per word = ' + U.f(s / 5, 3) + ' · perplexity = e<sup>' + U.f(-s / 5, 3) + '</sup> = <b>' + U.f(pp) + '</b>: on average as unsure as a fair choice among ' + U.f(pp, 1) + ' words.';
    }
    draw();
  };
  W.perpDie = function (host) {
    Book.head(host, 'Perplexity is the size of the die', 'A model that is equally torn between N words every time has perplexity exactly N. Compare with the paper’s two models.');
    const ctl = el('div', { class: 'controls' }, host); let n = 10;
    Book.slider(ctl, 'N equally likely words', 1, 80, 1, n, function (v) { n = v; draw(); });
    const view = el('div', null, host), out = U.out(host);
    function draw() {
      U.hbars(view, [{ label: 'your die', value: n, color: 'var(--accent)' }, { label: 'paper: forward source', value: 5.8, color: C.fwd }, { label: 'paper: reversed source', value: 4.7, color: C.rev }], { labelW: 150, max: Math.max(12, n * 1.15) });
      out.innerHTML = 'ln ' + n + ' = ' + U.f(Math.log(n)) + ' nats per word. Guessing blindly among the paper’s 80,000 French words would be perplexity 80,000 (' + U.f(Math.log(80000)) + ' nats); its models narrow that to 5.8 and 4.7 (' + U.f(Math.log(5.8)) + ' and ' + U.f(Math.log(4.7)) + ' nats).';
    }
    draw();
  };
})();
