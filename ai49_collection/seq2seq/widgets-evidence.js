/* Widgets for Part V (the evidence) of the Seq2Seq book. Paper numbers are from the NIPS 2014 version; plot readings are marked ≈. */
(function () {
  'use strict';
  const Book = window.Book, W = Book.widgets, el = Book.el, S = Book.svg, ML = window.ML, T = window.S2S, U = window.SU, C = U.C;
  const f2 = function (v) { return U.f(v); }, RES = function () { return window.S2S_RESULTS; }, toks = function (s) { return s.trim().split(/\s+/).filter(Boolean); };

  // ---------------------------------------------------------------- ch-bleu
  W.bleuCalc = function (host) {
    Book.head(host, 'BLEU, counted by hand', 'Edit the machine translation or the reference. Matching n-grams are counted for n = 1…4; each reference n-gram can be used only as often as it occurs.');
    const ctl = el('div', null, host), a = el('input', { type: 'text', value: 'le petit chat voit la fille dans la maison', style: 'width:100%;margin-bottom:6px' }, ctl), b = el('input', { type: 'text', value: 'le petit chat voit Marie dans la maison', style: 'width:100%' }, ctl);
    const btn = el('div', { class: 'controls' }, host); [['identical', 'le petit chat voit Marie dans la maison'], ['right words, scrambled', 'maison la dans Marie voit chat petit le'], ['one word, repeated', 'la la la la la la la la'], ['too short', 'le petit chat voit'], ['contains UNK', 'le petit chat voit UNK dans la maison']].forEach(function (q) { Book.button(btn, q[0], function () { a.value = q[1]; b.value = 'le petit chat voit Marie dans la maison'; draw(); }); });
    const view = el('div', null, host), out = U.out(host);
    function draw() {
      const h = toks(a.value), r = toks(b.value), s = T.bleu([{ hyp: h, ref: r }]); view.innerHTML = '';
      U.table(view, ['n', 'matching n-grams of the translation', 'count', 'precision pₙ'], [1, 2, 3, 4].map(function (n) { const f = T.ngrams(r, n), used = new Map(), cells = []; for (let i = 0; i + n <= h.length; i++) { const k = h.slice(i, i + n).join(' '), u = used.get(k) || 0, ok = u < (f.get(k) || 0); if (ok) used.set(k, u + 1); cells.push('<span class="chip ' + (ok ? 'ok' : 'bad') + '" style="font-size:11px;padding:1px 5px;margin:1px">' + U.esc(k) + '</span>'); } return [String(n), cells.join('') || '(none)', s.match[n - 1] + ' / ' + s.total[n - 1], '<b>' + U.f(s.p[n - 1], 3) + '</b>']; }));
      out.innerHTML = 'lengths: ' + h.length + ' vs ' + r.length + ' → brevity penalty ' + U.f(s.bp, 3) + ' · geometric mean of the four precisions ' + (s.bleu ? U.f(s.bleu / 100 / (s.bp || 1), 3) : '0 (some precision is zero)') + '<br>BLEU = 100 × ' + U.f(s.bp, 3) + ' × mean = <b>' + U.f(s.bleu, 2) + '</b>. (Real scores pool the counts over the whole test set, so one sentence without a 4-gram match does not zero everything.)';
    }
    a.addEventListener('input', draw); b.addEventListener('input', draw); draw();
  };
  W.brevity = function (host) {
    Book.head(host, 'The brevity penalty', 'Precision alone rewards saying very little. BLEU multiplies by a penalty when the translation is shorter than the reference.');
    const ctl = el('div', { class: 'controls' }, host); let c = 16, r = 20; Book.slider(ctl, 'translation length c', 1, 40, 1, c, function (v) { c = v; draw(); }); Book.slider(ctl, 'reference length r', 5, 40, 1, r, function (v) { r = v; draw(); }); const view = el('div', null, host), out = U.out(host), bp = function (c, r) { return c >= r ? 1 : Math.exp(1 - r / c); };
    function draw() { const q = U.lines(view, [{ name: 'penalty', color: 'var(--accent)', marker: 'none', points: ML.range(40).map(function (i) { return [i + 1, bp(i + 1, r)]; }) }], { xmin: 1, xmax: 40, ymin: 0, ymax: 1.05, xticks: [1, 10, 20, 30, 40], xlabel: 'translation length', height: 180 }); S('circle', { cx: q.X(c), cy: q.Y(bp(c, r)), r: 6, fill: C.orange }, q.svg); out.innerHTML = c >= r ? 'c ≥ r: no penalty (1). Too-long translations are punished by the precisions instead.' : 'BP = e<sup>1 − r/c</sup> = e<sup>1 − ' + r + '/' + c + '</sup> = <b>' + U.f(bp(c, r), 3) + '</b>.'; }
    draw();
  };

  // ---------------------------------------------------------------- ch-table1
  const T1 = [['Bahdanau et al.', 28.45, 'ext'], ['Baseline (phrase-based SMT)', 33.30, 'ext'], ['1 forward LSTM, beam 12', 26.17, 'fwd', 1, 12], ['1 reversed LSTM, beam 12', 30.59, 'rev', 1, 12], ['5 reversed LSTMs, beam 1', 33.00, 'rev', 5, 1], ['2 reversed LSTMs, beam 12', 33.27, 'rev', 2, 12], ['5 reversed LSTMs, beam 2', 34.50, 'rev', 5, 2], ['5 reversed LSTMs, beam 12', 34.81, 'rev', 5, 12]];
  W.table1 = function (host) {
    Book.head(host, 'Table 1: translating directly', 'Every row of the paper’s Table 1. Click two rows’ buttons to compare them.');
    const view = el('div', null, host), btn = el('div', { class: 'controls' }, host), out = U.out(host); let sel = [2, 3];
    function draw() {
      U.hbars(view, T1.map(function (r, i) { return { label: r[0], value: r[1], note: r[1].toFixed(2), bold: sel.indexOf(i) >= 0, color: r[2] === 'ext' ? C.grey : r[2] === 'fwd' ? C.fwd : C.rev }; }), { labelW: 220, min: 20, max: 37, ticks: [20, 25, 30, 35] }); btn.innerHTML = '';
      T1.forEach(function (r, i) { Book.button(btn, String(i + 1), function () { sel = [sel[1], i]; draw(); }, sel.indexOf(i) >= 0 ? 'primary' : ''); });
      const a = T1[sel[0]], b = T1[sel[1]]; out.innerHTML = '“' + b[0] + '” − “' + a[0] + '” = <b>' + (b[1] - a[1] >= 0 ? '+' : '−') + Math.abs(b[1] - a[1]).toFixed(2) + ' BLEU</b>. (Bars start at 20, not 0; test set ntst14.)';
    }
    draw();
  };
  W.beamCost = function (host) {
    Book.head(host, 'Quality against cost', 'The paper notes that 5 LSTMs with beam 2 are cheaper than 1 LSTM with beam 12. Cost here = (number of LSTMs) × (beam size) = network runs per output word.');
    const view = el('div', null, host), out = U.out(host), pts = T1.filter(function (r) { return r[3]; });
    const r = U.lines(view, pts.map(function (p) { return { name: '', color: p[2] === 'fwd' ? C.fwd : C.rev, noline: true, r: 6, points: [[p[3] * p[4], p[1]]] }; }), { xmin: 0, xmax: 66, ymin: 25, ymax: 36, xticks: [0, 12, 24, 36, 48, 60], xlabel: 'LSTM runs per output word', ylabel: 'BLEU', height: 260, noLegend: true });
    pts.forEach(function (p) { const right = p[3] * p[4] > 45, low = p[4] === 1; U.text(r.svg, r.X(p[3] * p[4]) + (right ? -10 : 10), r.Y(p[1]) + (low ? 16 : 4), p[3] + '×, beam ' + p[4] + (p[2] === 'fwd' ? ' (forward)' : ''), { a: right ? 'end' : 'start', s: 11 }); });
    out.innerHTML = '5 LSTMs × beam 2 = <b>10</b> runs, BLEU 34.50. 1 LSTM × beam 12 = <b>12</b> runs, BLEU 30.59. Going from beam 2 to 12 with five LSTMs costs 6× more for +0.31.';
  };
  W.reverseGain = function (host) {
    Book.head(host, 'What reversal bought', 'The paper’s two measurements of the same change. Perplexity is turned into nats per word so you can see the size of the step.');
    const view = el('div', { class: 'grid2' }, host), A = el('div', null, view), B = el('div', null, view), out = U.out(host), R = RES().single;
    Book.chart.bars(A, [{ label: 'forward', value: 5.8, color: C.fwd, note: '5.8' }, { label: 'reversed', value: 4.7, color: C.rev, note: '4.7' }], { max: 8, width: 320, height: 210, ylabel: 'test perplexity' });
    Book.chart.bars(B, [{ label: 'forward', value: 26.17, color: C.fwd, note: '26.17' }, { label: 'reversed', value: 30.59, color: C.rev, note: '30.59' }], { max: 40, width: 320, height: 210, ylabel: 'BLEU (1 LSTM, beam 12)' });
    out.innerHTML = 'ln 5.8 − ln 4.7 = ' + U.f(Math.log(5.8 / 4.7), 2) + ' nats per word: each correct word became e<sup>0.21</sup> ≈ ' + U.f(5.8 / 4.7, 2) + '× more probable on (geometric) average. Over a 30-word sentence that multiplies to about ' + U.int(Math.pow(5.8 / 4.7, 30)) + '×.<br>The same comparison on our small, briefly trained toy translators: perplexity ' + R.pfwd + ' → ' + R.prev + ', BLEU ' + R.fwd + ' → ' + R.rev + ' (toy).';
  };

  // ---------------------------------------------------------------- ch-table2
  const T2 = [['Baseline (phrase-based SMT)', 33.30, C.grey], ['Cho et al.', 34.54, C.grey], ['Best system (Durrani et al.)', 37.0, C.grey], ['Rescoring: 1 forward LSTM', 35.61, C.fwd], ['Rescoring: 1 reversed LSTM', 35.85, C.rev], ['Rescoring: 5 reversed LSTMs', 36.5, C.rev], ['Oracle rescoring', 45, C.gold]];
  W.table2 = function (host) {
    Book.head(host, 'Table 2: rescoring the baseline’s 1000-best lists', 'Choose a reference row; the bars show the difference to it.');
    const ctl = el('div', { class: 'controls' }, host); let k = 0; Book.select(ctl, 'compare with', T2.map(function (r, i) { return { value: i, label: r[0] }; }), k, function (v) { k = +v; draw(); }); const view = el('div', null, host), out = U.out(host);
    function draw() { U.hbars(view, T2.map(function (r, i) { const d = r[1] - T2[k][1]; return { label: r[0], value: r[1], color: r[2], bold: i === k, note: (i === 6 ? '≈45' : r[1].toFixed(i === 2 || i === 5 ? 1 : 2)) + (i === k ? '' : '  (' + (d >= 0 ? '+' : '−') + Math.abs(d).toFixed(1) + ')') }; }), { labelW: 220, min: 25, max: 50, ticks: [25, 30, 35, 40, 45] }); out.innerHTML = 'Even average of the two scores. One forward LSTM gains ' + (35.61 - 33.3).toFixed(2) + ', one reversed ' + (35.85 - 33.3).toFixed(2) + ', five reversed ' + (36.5 - 33.3).toFixed(1) + ' over the baseline; the last is 0.5 below the best system’s 37.0. The oracle always picks the candidate closest to the reference.'; }
    draw();
  };

  // ---------------------------------------------------------------- ch-long
  const LX = ['4', '7', '8', '12', '17', '22', '28', '35', '79'], LL = [null, 31.2, 23.9, 33.8, 33.2, 34.7, 35.8, 36.4, 34.2], LB = [null, 27.7, 23.5, 31.1, 31.2, 33.2, 33.9, 33.5, 34.1], PX = [0, 0.2, 0.5, 1.4, 2.8, 4.2, 5.6, 7, 8.4];
  W.fig3len = function (host) {
    Book.head(host, 'Figure 3, left: BLEU and sentence length', 'Redrawn from the paper’s plot; values are read off and approximate. Choose a length group.');
    const ctl = el('div', { class: 'controls' }, host); let k = 7; Book.slider(ctl, 'group', 1, 8, 1, k, function (v) { k = v; draw(); }, function (v) { return LX[v] + ' words'; }); const view = el('div', null, host), out = U.out(host);
    function draw() {
      const g = function (a) { return a.map(function (v, i) { return v == null ? null : [PX[i], v]; }).filter(Boolean); }, r = U.lines(view, [{ name: 'LSTM (34.8)', color: C.blue, points: g(LL) }, { name: 'baseline (33.3)', color: C.red, points: g(LB) }], { xmin: 0, xmax: 9, ymin: 20, ymax: 42, xticks: [], xlabel: 'test sentences sorted by length (words)', ylabel: 'BLEU (≈)', height: 250 });
      LX.forEach(function (w, i) { if (i !== 1 && i !== 0) U.text(r.svg, r.X(PX[i]), 228, w, { s: 11 }); }); S('line', { x1: r.X(PX[k]), x2: r.X(PX[k]), y1: 16, y2: 218, stroke: 'var(--accent)', 'stroke-dasharray': '4 3' }, r.svg);
      out.innerHTML = 'around ' + LX[k] + ' words: LSTM ≈ <b>' + LL[k].toFixed(1) + '</b>, baseline ≈ <b>' + LB[k].toFixed(1) + '</b>, difference ≈ ' + (LL[k] - LB[k]).toFixed(1) + '. ' + (k >= 7 ? 'No degradation below 35 words, only a minor one on the longest sentences (the paper’s words); here the gap to the baseline closes.' : k <= 2 ? 'Scores of very short sentences swing wildly: a handful of n-grams decides.' : '');
    }
    draw();
  };
  W.lenToy = function (host) {
    Book.head(host, 'The toy: longer than it ever saw', 'LSTMs trained on the made-up language with sentences of 2–10 words, tested on 2–14 words (teacher-forced word accuracy, stored runs).');
    const ctl = el('div', { class: 'controls' }, host); let H = 32; Book.select(ctl, 'cells', [8, 16, 32], H, function (v) { H = +v; draw(); }); const view = el('div', null, host), out = U.out(host);
    function draw() {
      const L = RES().len.filter(function (r) { return r.H === H && +r.s === 1; }), pick = function (v) { return L.find(function (r) { return r.rev === v; }); };
      const r = U.lines(view, [{ name: 'reversed source', color: C.rev, points: pick('r').acc.map(function (a) { return [a[0], 100 * a[1]]; }) }, { name: 'forward source', color: C.fwd, points: pick('f').acc.map(function (a) { return [a[0], 100 * a[1]]; }) }], { xmin: 2, xmax: 14, ymin: 0, ymax: 100, xticks: [2, 4, 6, 8, 10, 12, 14], xlabel: 'sentence length', ylabel: 'words right (%)', height: 230, ydec: 0 });
      S('line', { x1: r.X(10.5), x2: r.X(10.5), y1: 16, y2: 216, stroke: 'var(--muted)', 'stroke-dasharray': '4 3' }, r.svg); U.text(r.svg, r.X(10.6), 28, 'never seen in training →', { a: 'start', s: 11 });
      const ex = function (v, n) { return U.pct(pick(v).acc.find(function (a) { return a[0] === n; })[2]); }; out.innerHTML = H + ' cells · whole 10-word sentences right: reversed <b>' + ex('r', 10) + '</b>, forward <b>' + ex('f', 10) + '</b>; 12 words: ' + ex('r', 12) + ' vs ' + ex('f', 12) + ' (toy). Unlike the paper’s giant model, our 32 cells do run out of room.';
    }
    draw();
  };

  // ---------------------------------------------------------------- ch-rare
  W.fig3rare = function (host) {
    Book.head(host, 'Figure 3, right: BLEU and rare words', 'Test sentences sorted by the average rank of their words (further right = rarer words). Read off the plot, approximate.');
    const X = [10, 100, 200, 500, 1000, 1500, 2000, 2500, 3000], A = [23.8, 40.4, 39.1, 38.6, 36.9, 36.4, 35.0, 32.5, 28.8], B = [26.2, 36.9, 35.3, 34.7, 33.9, 33.8, 34.2, 32.2, 30.1], ctl = el('div', { class: 'controls' }, host); let k = 8; Book.slider(ctl, 'average frequency rank', 0, 8, 1, k, function (v) { k = v; draw(); }, function (v) { return v === 0 ? 'first' : X[v]; }); const view = el('div', null, host), out = U.out(host);
    function draw() { const r = U.lines(view, [{ name: 'LSTM (34.8)', color: C.blue, points: X.map(function (x, i) { return [x, A[i]]; }) }, { name: 'baseline (33.3)', color: C.red, points: X.map(function (x, i) { return [x, B[i]]; }) }], { xmin: 0, xmax: 3300, ymin: 20, ymax: 42, xticks: [0, 500, 1000, 1500, 2000, 2500, 3000], xlabel: 'average word frequency rank', ylabel: 'BLEU (≈)', height: 250 }); S('line', { x1: r.X(X[k]), x2: r.X(X[k]), y1: 16, y2: 218, stroke: 'var(--accent)', 'stroke-dasharray': '4 3' }, r.svg); out.innerHTML = (k ? 'rank ≈ ' + X[k] : 'the first group') + ': LSTM ≈ <b>' + A[k].toFixed(1) + '</b>, baseline ≈ <b>' + B[k].toFixed(1) + '</b>. ' + (A[k] > B[k] ? 'The LSTM is ahead by ≈ ' + (A[k] - B[k]).toFixed(1) + '.' : 'The baseline, whose vocabulary is unlimited, is ahead by ≈ ' + (B[k] - A[k]).toFixed(1) + '.'); }
    draw();
  };
  W.unkCost = function (host) {
    Book.head(host, 'What one UNK costs', 'A perfect translation in which some words are replaced by UNK. Click words to hide them and watch BLEU.');
    const ref = toks('Ulrich Hackenberg voit le petit chat dans le jardin de la maison'), on = new Set([1]), view = el('div', null, host), out = U.out(host);
    function draw() { view.innerHTML = ''; U.words(view, ref.map(function (w, i) { return { w: on.has(i) ? 'UNK' : w, cls: on.has(i) ? 'bad' : 'ok', on: function () { on.has(i) ? on.delete(i) : on.add(i); draw(); } }; })); const s = T.bleu([{ hyp: ref.map(function (w, i) { return on.has(i) ? 'UNK' : w; }), ref: ref }]); out.innerHTML = on.size + ' UNK in ' + ref.length + ' words → BLEU <b>' + U.f(s.bleu, 1) + '</b>. Each missing word breaks up to ten n-grams: one 1-gram, two 2-grams, three 3-grams and four 4-grams. ' + (on.size === 1 && on.has(1) ? 'Near the start of a sentence it breaks fewer.' : ''); }
    draw();
  };

  // ---------------------------------------------------------------- ch-samples
  const T3 = [['Ulrich UNK , membre du conseil d\' administration du constructeur automobile Audi', 'Ulrich Hackenberg , membre du conseil d\' administration du constructeur automobile Audi', 'The only miss is the name: “Hackenberg” is not among the 80,000 French words.'], ['qui sont vraiment une question , non seulement parce qu\' ils pourraient potentiellement causer', 'sont véritablement un problème , non seulement parce qu\' ils pourraient éventuellement créer', 'Nearly every content word differs (vraiment / véritablement, question / problème), yet most of the meaning survives. “Une question” is the weak spot: the original English was an “issue” in the sense of a problem.'], ['" réduit à une pile de cendres " en très peu de temps', '" réduit à un tas de cendres " en très peu de temps', '“Une pile” and “un tas” both mean “a pile”: a correct translation that BLEU still punishes.']];
  W.table3 = function (host) {
    Book.head(host, 'Table 3, fragment by fragment', 'Short fragments of the paper’s three long sample translations, next to the reference. Green words also occur in the other version.');
    const ctl = el('div', { class: 'controls' }, host); let k = 0; Book.select(ctl, '', ['fragment 1', 'fragment 2', 'fragment 3'].map(function (n, i) { return { value: i, label: n }; }), 0, function (v) { k = +v; draw(); }); const view = el('div', null, host), out = U.out(host);
    function draw() { const q = T3[k], a = toks(q[0]), b = toks(q[1]), s = T.bleu([{ hyp: a, ref: b }]); view.innerHTML = ''; U.words(view, a.map(function (w) { return { w: w, cls: b.indexOf(w) >= 0 ? 'ok' : 'bad' }; }), 'model'); U.words(view, b.map(function (w) { return { w: w, cls: a.indexOf(w) >= 0 ? 'ok' : 'bad' }; }), 'truth'); out.innerHTML = q[2] + ' BLEU of this fragment alone: <b>' + U.f(s.bleu, 1) + '</b> (computed here; the paper scores the whole test set).'; }
    draw();
  };

  // ---------------------------------------------------------------- ch-vectors
  const F2A = [['Mary admires John', 0.6, 3], ['Mary is in love with John', 2.1, 2], ['Mary respects John', 4.5, -0.2], ['John admires Mary', -7.1, -0.8], ['John is in love with Mary', -5.9, -2.1], ['John respects Mary', -6.4, -4.9]];
  const F2B = [['I was given a card by her in the garden', -1.8, 14.1, 1], ['In the garden , she gave me a card', -4.9, 9.9, 1], ['She gave me a card in the garden', 2.3, 8.2, 1], ['She was given a card by me in the garden', -3.8, -5.2, 0], ['In the garden , I gave her a card', -12.8, -7.8, 0], ['I gave her a card in the garden', 4.7, -16.1, 0]];
  function scatter(view, pts, o) {
    view.innerHTML = ''; const svg = U.svg(view, 660, 320, 520), xs = pts.map(function (p) { return p.x; }), ys = pts.map(function (p) { return p.y; }), a = Math.min.apply(null, xs), b = Math.max.apply(null, xs), c = Math.min.apply(null, ys), d = Math.max.apply(null, ys), X = function (v) { return 40 + (v - a) / (b - a || 1) * 400; }, Y = function (v) { return 290 - (v - c) / (d - c || 1) * 260; };
    S('rect', { x: 10, y: 8, width: 640, height: 304, rx: 8, fill: 'none', stroke: 'var(--line)' }, svg);
    const used = []; pts.forEach(function (p) { const x = X(p.x), y = Y(p.y); S('circle', { cx: x, cy: y, r: 6, fill: p.c }, svg); let ty = y + 4; while (used.some(function (u) { return Math.abs(u[1] - ty) < 13 && Math.abs(u[0] - x) < 460; })) ty += 13; used.push([x, ty]); const left = x > 400; U.text(svg, x + (left ? -10 : 10), ty, p.t, { a: left ? 'end' : 'start', s: 11.5 }); });
    return svg;
  }
  W.fig2paper = function (host) {
    Book.head(host, 'Figure 2: sentences as points', 'The paper’s PCA map of its LSTM’s hidden states (coordinates read off the figure, approximate). Colour by who does it, or by the sentence form.');
    const ctl = el('div', { class: 'controls' }, host); let k = 'b', by = 'who'; Book.select(ctl, 'panel', [{ value: 'a', label: 'left: Mary and John' }, { value: 'b', label: 'right: the card in the garden' }], k, function (v) { k = v; draw(); }); Book.select(ctl, 'colour by', [{ value: 'who', label: 'who does it to whom' }, { value: 'form', label: 'sentence form / verb' }], by, function (v) { by = v; draw(); }); const view = el('div', null, host), out = U.out(host);
    const form = function (s) { return /was given/.test(s) ? C.orange : /^In the/.test(s) ? C.teal : /love/.test(s) ? C.orange : /respects/.test(s) ? C.teal : C.dec; };
    function draw() { const L = k === 'a' ? F2A : F2B; scatter(view, L.map(function (p) { const one = k === 'a' ? /^Mary/.test(p[0]) : p[3]; return { t: p[0], x: p[1], y: p[2], c: by === 'who' ? (one ? C.blue : C.red) : form(p[0]) }; })); out.innerHTML = by === 'who' ? (k === 'a' ? 'Blue: Mary does it to John. Red: John does it to Mary. Same words, other order, other side of the map.' : 'Blue: she gives the card to me. Red: I give it to her. Passive and fronted forms land on the same side as the plain active one.') : (k === 'a' ? 'By verb, the two groups have the same internal layout: admires, is in love with, respects.' : 'By form (purple active, teal fronted, orange passive): the form is the smaller effect; meaning splits the map.'); }
    draw();
  };
  W.pcaToy = function (host) {
    Book.head(host, 'Make your own Figure 2', 'The same twelve phrases through this book’s toy encoders. None of them was in the training set. Compare networks, and the bag-of-words baseline.');
    const P = T.petit(), ctl = el('div', { class: 'controls' }, host); let k = 'b', net = 'main'; Book.select(ctl, 'phrases', [{ value: 'a', label: 'Mary and John' }, { value: 'b', label: 'the card in the garden' }], k, function (v) { k = v; draw(); });
    Book.select(ctl, 'vectors', [{ value: 'main', label: 'reversed LSTM, meaning-keeping French' }, { value: 'form', label: 'reversed LSTM, form-keeping French' }, { value: 'fwd', label: 'forward LSTM' }, { value: 'bag', label: 'bag of words (no order)' }], net, function (v) { net = v; draw(); }); const view = el('div', null, host), out = U.out(host);
    function draw() {
      const L = k === 'a' ? P.fig2a : P.fig2b, m = T.pretrained(net === 'bag' ? 'main' : net), V = L.map(function (s) { const ids = P.src.encode(s); if (net === 'bag') { const v = ML.zeros(m.o.E); ids.forEach(function (i) { m.embS(i).forEach(function (x, j) { v[j] += x; }); }); return v; } return Array.from(m.encode(ids).final[0].h); }), pc = ML.pca2(V), one = function (s) { return k === 'a' ? /^Mary/.test(s) : /she gave|by her/.test(s); };
      scatter(view, L.map(function (s, i) { return { t: s, x: pc.points[i][0], y: pc.points[i][1], c: one(s) ? C.blue : C.red }; }));
      const dist = function (f) { let s = 0, n = 0; L.forEach(function (a, i) { L.forEach(function (b, j) { if (i < j && f(one(a) === one(b))) { s += Math.sqrt(ML.dist2(V[i], V[j])); n++; } }); }); return s / n; }, w = dist(function (q) { return q; }), b = dist(function (q) { return !q; });
      out.innerHTML = 'average distance: same meaning ' + f2(w) + ', different meaning ' + f2(b) + ', ratio <b>' + f2(b / w) + '</b> · the two axes keep ' + U.pct(pc.explained[0] + pc.explained[1]) + ' of the spread (toy). ' + (net === 'bag' ? (k === 'a' ? 'Each pair that only swaps names falls on exactly the same point (three visible dots): order is invisible to a sum.' : 'Without order, the sum follows which words occur (I, me, she, her, was, by), not who gave what.') : net === 'form' ? 'This network was trained to keep passives passive for verbs like “admires” (gave-sentences are the same in both networks).' : '');
    }
    draw();
  };
  W.pcaIdea = function (host) {
    Book.head(host, 'PCA: the best shadow', 'A cloud of points in 2-D. Turn the line; the bar shows how much of the spread survives when every point is projected onto it. PCA picks the best line.');
    const ctl = el('div', { class: 'controls' }, host); let a = 10; Book.slider(ctl, 'angle', 0, 180, 1, a, function (v) { a = v; draw(); }, function (v) { return v + '°'; }); const view = el('div', null, host), out = U.out(host), r = ML.rng(4), pts = Array.from({ length: 40 }, function () { const u = r.normal(0, 2), v = r.normal(0, 0.6), t = 0.6; return [u * Math.cos(t) - v * Math.sin(t), u * Math.sin(t) + v * Math.cos(t)]; }), mu = [ML.mean(pts.map(function (p) { return p[0]; })), ML.mean(pts.map(function (p) { return p[1]; }))], Q = pts.map(function (p) { return ML.sub(p, mu); }), tot = ML.mean(Q.map(function (p) { return ML.dot(p, p); }));
    const keep = function (deg) { const t = deg * Math.PI / 180, d = [Math.cos(t), Math.sin(t)]; return ML.mean(Q.map(function (p) { return Math.pow(ML.dot(p, d), 2); })) / tot; }; let best = 0; for (let i = 0; i < 180; i++) if (keep(i) > keep(best)) best = i;
    function draw() {
      view.innerHTML = ''; const svg = S('svg', { viewBox: '0 0 420 260', style: 'width:100%;max-width:460px' }, view), X = function (x) { return 210 + x * 34; }, Y = function (y) { return 130 - y * 34; }, t = a * Math.PI / 180, d = [Math.cos(t), Math.sin(t)]; S('line', { x1: X(-6 * d[0]), y1: Y(-6 * d[1]), x2: X(6 * d[0]), y2: Y(6 * d[1]), stroke: 'var(--accent)', 'stroke-width': 2 }, svg);
      Q.forEach(function (p) { const k = ML.dot(p, d); S('line', { x1: X(p[0]), y1: Y(p[1]), x2: X(k * d[0]), y2: Y(k * d[1]), stroke: 'var(--line)' }, svg); S('circle', { cx: X(p[0]), cy: Y(p[1]), r: 3.4, fill: C.blue }, svg); S('circle', { cx: X(k * d[0]), cy: Y(k * d[1]), r: 2.6, fill: C.orange }, svg); });
      out.innerHTML = 'spread kept at ' + a + '°: <b>' + U.pct(keep(a), 1) + '</b> · best possible: ' + U.pct(keep(best), 1) + ' at ' + best + '° (the first principal component).';
    }
    draw();
  };

  // ---------------------------------------------------------------- ch-rnnrev
  W.rnnRev = function (host) {
    Book.head(host, 'The experiment the paper did not run', 'A plain RNN (sigmoid, the paper’s equation) on the made-up language, forward against reversed. Adam at 0.005, clipping 5, 3–6 words, 8 symbols (toy, live, about 10 s).');
    const ctl = el('div', { class: 'controls' }, host); let cell = 'rnn', seed = 1; Book.select(ctl, 'network', [{ value: 'rnn', label: 'plain RNN, sigmoid' }, { value: 'tanh', label: 'plain RNN, tanh' }, { value: 'lstm', label: 'LSTM' }], cell, function (v) { cell = v; }); Book.select(ctl, 'random start', [1, 2, 3], 1, function (v) { seed = +v; }); Book.button(ctl, 'Run ▶', go, 'primary'); const plot = el('div', null, host), out = U.out(host); let run = null; const N = 1500;
    function go() {
      if (run) run.stop(); const D = T.dictTask({ words: 8, min: 3, max: 6, train: 3000, test: 60 }), ms = [false, true].map(function (rv) { return new T.Model({ Vs: 10, Vt: 10, E: 16, H: 32, L: 1, seed: seed, reverse: rv, cell: cell }); }), r = ML.rng(seed + 50), h = [[], []]; let k = 0; const nm = cell === 'lstm' ? 'LSTM' : 'plain RNN';
      run = U.run(function () { if (k % 50 === 0) ms.forEach(function (m, i) { h[i].push([k, m.perplexity(D.test)]); }); const b = Array.from({ length: 16 }, function () { return D.train[r.int(3000)]; }); ms.forEach(function (m) { m.step(b, { lr: 0.005, clip: 5, opt: 'adam' }); }); return ++k <= N; }, function () {
        U.lines(plot, [{ name: nm + ', forward', color: C.fwd, marker: 'none', points: h[0] }, { name: nm + ', reversed', color: C.rev, marker: 'none', points: h[1] }], { xmin: 0, xmax: N, ymin: 1, ymax: 10, xticks: [0, 500, 1000, 1500], xlabel: 'training steps', ylabel: 'held-out perplexity', height: 220 });
        out.innerHTML = 'step ' + Math.min(k, N) + ': forward <b style="color:' + C.fwd + '">' + f2(h[0][h[0].length - 1][1]) + '</b>, reversed <b style="color:' + C.rev + '">' + f2(h[1][h[1].length - 1][1]) + '</b> (toy).';
      });
    }
    go();
  };

  // ---------------------------------------------------------------- ch-related
  W.relatedMap = function (host) {
    Book.head(host, 'Who did what', 'Click a neighbour of this paper to see how it differs, in the paper’s own account.');
    const R = [['RNN / feed-forward LMs + SMT', 'Rescore the n-best lists of a strong translation system with a language model (Mikolov; Bengio et al.). Reliable, but the network never reads the source sentence.', 'vector: no · writes translations: no'], ['Auli et al. 2013', 'Language model plus a topic model of the input sentence, for rescoring.', 'vector: topics · writes translations: no'], ['Devlin et al. 2014', 'Put a source-aware neural language model inside an SMT decoder, using its word alignments. Large improvements over their baseline.', 'vector: local window · writes translations: with SMT'], ['Kalchbrenner & Blunsom 2013', 'First to map the whole input sentence to a vector and back, but with convolutional networks, “which lose the ordering of the words”.', 'vector: yes · writes translations: yes'], ['Cho et al. 2014', 'An LSTM-like RNN encoder–decoder; focus on feeding an SMT system.', 'vector: yes · writes translations: rescoring focus'], ['Bahdanau et al. 2014', 'Adds an attention mechanism to overcome poor results on long sentences: 28.45 BLEU in Table 1. The subject of lesson 7.', 'vector: one per word · writes translations: yes'], ['Pouget-Abadie et al. 2014', 'Cuts long sentences into pieces and translates each. The authors suspect that reversing sources would do as well.', 'vector: per piece · writes translations: yes'], ['Hermann & Blunsom 2014', 'End-to-end training that puts sentences of two languages near each other; to translate it must look up the nearest stored sentence.', 'vector: yes · writes translations: no'], ['Graves 2013; Graves et al. 2006 (CTC)', 'A differentiable attention mechanism (2013), and a way to map sequences with a monotone alignment (2006).', 'attention / alignment ideas']];
    const btn = el('div', { class: 'tokrow' }, host), out = U.out(host); let k = 5; function draw() { btn.innerHTML = ''; R.forEach(function (r, i) { el('button', { class: 'chip ' + (i === k ? 'hl' : ''), text: r[0], style: 'cursor:pointer', onclick: function () { k = i; draw(); } }, btn); }); out.innerHTML = '<b>' + R[k][0] + '</b><br>' + R[k][1] + '<br><span style="color:var(--muted)">' + R[k][2] + '</span>'; } draw();
  };

  // ---------------------------------------------------------------- ch-next
  W.bottleneck = function (host) {
    Book.head(host, 'Stress test: how much fits through v?', 'The toy reversed LSTM with 8, 16 and 32 cells, tested on longer and longer sentences (stored runs, trained on 2–10 words).');
    const view = el('div', null, host), out = U.out(host), L = RES().len.filter(function (r) { return r.rev === 'r' && +r.s === 1; }).sort(function (a, b) { return a.H - b.H; });
    U.lines(view, L.map(function (r, i) { return { name: r.H + ' cells (v has ' + 2 * r.H + ' numbers)', color: [C.red, C.orange, C.blue][i], points: r.acc.map(function (a) { return [a[0], 100 * a[2]]; }) }; }), { xmin: 2, xmax: 14, ymin: 0, ymax: 100, xticks: [2, 4, 6, 8, 10, 12, 14], xlabel: 'sentence length', ylabel: 'whole sentences right (%)', height: 240, ydec: 0 });
    out.innerHTML = 'Every extra word must squeeze through the same fixed number of numbers. Bigger vectors move the wall; they do not remove it. Attention (lesson 7) does, by letting the decoder look back at every source word.';
  };
  W.recapFlow = function (host) {
    Book.head(host, 'The whole paper in eight clicks', 'Click through the pipeline; each stop links to its chapter.');
    const L = [['Words → numbers', 'ch-words', '160k English and 80k French words, everything else UNK; 1,000 numbers per word.'], ['Reverse the source', 'ch-reverse', 'a b c → c b a: short bridges for learning.'], ['Encode', 'ch-encoder', 'A 4-layer LSTM reads to the end; its final state v has 8,000 numbers.'], ['Decode', 'ch-decoder', 'A second LSTM, started from v, predicts one word at a time: Eq. (1).'], ['Train', 'ch-recipe', 'SGD at 0.7, batch 128, clip 5, 7.5 epochs, ten days on 8 GPUs.'], ['Search', 'ch-beam', 'Left-to-right beam search, B = 12 or just 2.'], ['Ensemble', 'ch-ensemble', 'Average five LSTMs: 34.81 BLEU against 33.30.'], ['Rescore', 'ch-rescore', 'Re-rank 1000-best lists: 36.5.']]; let k = 0; const row = el('div', { class: 'tokrow' }, host), out = U.out(host);
    function draw() { row.innerHTML = ''; L.forEach(function (q, i) { el('button', { class: 'chip ' + (i === k ? 'hl' : i < k ? 'ok' : ''), text: (i + 1) + '. ' + q[0], style: 'cursor:pointer', onclick: function () { k = i; draw(); } }, row); }); out.innerHTML = '<b>' + L[k][0] + '</b>: ' + L[k][2] + ' <a href="#' + L[k][1] + '">Back to the chapter</a>'; } draw();
  };
})();
