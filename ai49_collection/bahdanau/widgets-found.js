/* Part I widgets (foundations): argmaxDemo, dotMatch, matvec, squash, softmaxShift, oneHot, chainRule. */
(function () {
  'use strict';
  const Book = window.Book, W = Book.widgets, el = Book.el, U = window.BU, C = U.C;

  // Ch. 1: translation as picking the most probable sentence, scored by the trained toy
  W.argmaxDemo = function (host) {
    Book.head(host, 'Which French sentence is most probable?', 'A trained toy translator (toy RNNsearch-20, built in Part V) gives every candidate a probability <b>p(y | x)</b>. Pick a source sentence; the bars are real model outputs. Translating means finding the tallest bar.');
    const sets = {
      'the cat sees the dog .': [['le chat voit le chien .', 'correct'], ['le chien voit le chat .', 'roles swapped'], ['la chat voit la chien .', 'wrong articles'], ['le chat voit .', 'a word missing'], ['chat le voit chien le .', 'scrambled']],
      'the man sees the white house .': [["l' homme voit la maison blanche .", 'correct'], ["l' homme voit la blanche maison .", 'English order'], ["le homme voit la maison blanche .", '“le” before a vowel'], ["l' homme voit le maison blanc .", 'wrong gender'], ["la maison blanche voit l' homme .", 'roles swapped']],
      'the agreement likes the European economic area .': [["l' accord aime la zone économique européenne .", 'correct'], ["l' accord aime la zone européenne économique .", 'adjectives in English order'], ["l' accord aime la européenne économique zone .", 'English word order'], ["le accord aime la zone économique européenne .", '“le” before a vowel']]
    };
    const ctr = el('div', { class: 'controls' }, host), out = el('div', null, host), note = U.out(host);
    let cur = Object.keys(sets)[0];
    Book.select(ctr, 'English (x):', Object.keys(sets), cur, function (v) { cur = v; draw(); });
    function draw() {
      const m = BA.model('search20'), en = BA.split(cur);
      const rows = sets[cur].map(function (c) { const pr = BA.wordProbs(m, en, BA.split(c[0])); let lp = 0; pr.forEach(function (q) { lp += Math.log(q); }); return { s: c[0], why: c[1], lp: lp }; });
      U.hbars(out, rows.map(function (r, i) { return { label: r.s, value: Math.max(0.5, 60 + r.lp / Math.LN10), note: 'p = ' + fmtP(r.lp), color: i === 0 ? C.teal : C.grey }; }), { labelW: 300, max: 66, width: 680 });
      const best = rows.reduce(function (a, b) { return b.lp > a.lp ? b : a; });
      note.innerHTML = 'arg max: <b>' + U.esc(best.s) + '</b> (' + best.why + '). Bar length is log₁₀ p shifted by 60, so every bar is visible; the probabilities themselves span ' + fmtP(Math.min.apply(null, rows.map(function (r) { return r.lp; }))) + ' to ' + fmtP(best.lp) + ' (toy).';
    }
    function fmtP(lp) { const l10 = lp / Math.LN10; if (l10 > -3) return Math.exp(lp).toFixed(3); const e = Math.floor(l10), mnt = Math.pow(10, l10 - e); return mnt.toFixed(1) + '×' + U.p10(e); }
    draw();
  };

  // Ch. 2: dot product as "how well do these match"
  W.dotMatch = function (host) {
    Book.head(host, 'The dot product measures agreement', 'A “query” arrow (orange) and three stored arrows. Turn the query: the dot product q·k is large when the arrows point the same way, zero at right angles, negative when opposite. Attention will use exactly such scores.');
    const keys = [{ n: 'k₁', v: [1.6, 0.4], c: C.blue }, { n: 'k₂', v: [-0.3, 1.5], c: C.green }, { n: 'k₃', v: [-1.2, -0.9], c: C.purple }];
    let ang = 20, len = 1.5;
    const ctr = el('div', { class: 'controls' }, host);
    Book.slider(ctr, 'query angle', 0, 359, 1, ang, function (v) { ang = v; draw(); }, function (v) { return v + '°'; });
    Book.slider(ctr, 'query length', 0.2, 2.5, 0.1, len, function (v) { len = v; draw(); }, function (v) { return v.toFixed(1); });
    const g = el('div', { class: 'grid2' }, host), a = el('div', null, g), b = el('div', null, g), out = U.out(host);
    function draw() {
      const q = [len * Math.cos(ang * Math.PI / 180), len * Math.sin(ang * Math.PI / 180)];
      a.innerHTML = ''; const svg = U.svg(a, 240, 240), X = function (x) { return 120 + x * 50; }, Y = function (y) { return 120 - y * 50; };
      Book.svg('line', { x1: 10, x2: 230, y1: 120, y2: 120, stroke: 'var(--line)' }, svg); Book.svg('line', { x1: 120, x2: 120, y1: 10, y2: 230, stroke: 'var(--line)' }, svg);
      keys.forEach(function (k) { U.arrow(svg, 120, 120, X(k.v[0]), Y(k.v[1]), { color: k.c, w: 2.2 }); U.text(svg, X(k.v[0] * 1.15), Y(k.v[1] * 1.15) + 4, k.n, { c: k.c, b: true }); });
      U.arrow(svg, 120, 120, X(q[0]), Y(q[1]), { color: C.orange, w: 3 }); U.text(svg, X(q[0] * 1.18), Y(q[1] * 1.18) + 4, 'q', { c: C.orange, b: true });
      const d = keys.map(function (k) { return k.v[0] * q[0] + k.v[1] * q[1]; });
      U.hbars(b, keys.map(function (k, i) { return { label: 'q · ' + k.n, value: d[i] + 4, note: U.f(d[i]), color: k.c }; }), { labelW: 60, max: 8.5, width: 300, ticks: [] });
      out.innerHTML = 'q = (' + U.f(q[0]) + ', ' + U.f(q[1]) + '). Best match: <b>' + keys[d.indexOf(Math.max.apply(null, d))].n + '</b>. For example q·k₁ = ' + U.f(q[0]) + '×' + keys[0].v[0] + ' + ' + U.f(q[1]) + '×' + keys[0].v[1] + ' = ' + U.f(d[0]) + '. (Bars are shifted by 4 so negative scores still show.)';
    }
    draw();
  };

  // Ch. 3: a matrix times a vector, one row at a time
  W.matvec = function (host) {
    Book.head(host, 'A matrix is a stack of dot products', 'Each row of W takes a dot product with x and gives one number of y = W x. Step through the rows; change x. The paper’s W<sub>a</sub> is 1000 × 1000 and U<sub>a</sub> is 1000 × 2000; this one is 3 × 4.');
    const Wm = [[0.5, -1, 0, 2], [1, 1, 1, 1], [-0.5, 0, 1.5, 0]];
    let x = [1, 2, -1, 0.5], row = 0;
    const ctr = el('div', { class: 'controls' }, host);
    x.forEach(function (v, j) { Book.slider(ctr, 'x' + (j + 1), -2, 2, 0.5, v, function (q) { x[j] = q; draw(); }, function (q) { return q.toFixed(1); }); });
    Book.button(ctr, 'Next row ▸', function () { row = (row + 1) % 3; draw(); });
    const box = el('div', { class: 'scroll-x' }, host), out = U.out(host);
    function draw() {
      const y = Wm.map(function (r) { return r.reduce(function (s, w, j) { return s + w * x[j]; }, 0); });
      let h = '<table class="mtab" style="margin:auto"><tr><th>W</th><th></th><th>x</th><th></th><th>y</th></tr>';
      for (let i = 0; i < 4; i++) {
        h += '<tr>';
        h += '<td style="white-space:nowrap">' + (i < 3 ? Wm[i].map(function (w) { return '<span style="display:inline-block;width:34px;text-align:right;' + (i === row ? 'background:var(--accent-soft);font-weight:700' : '') + '">' + U.f(w, 1) + '</span>'; }).join('') : '') + '</td>';
        h += '<td>' + (i === 1 ? '×' : '') + '</td><td style="background:var(--accent-soft)">' + U.f(x[i], 1) + '</td><td>' + (i === 1 ? '=' : '') + '</td>';
        h += '<td>' + (i < 3 ? '<span style="' + (i === row ? 'font-weight:700;color:var(--accent-ink)' : '') + '">' + U.f(y[i]) + '</span>' : '') + '</td></tr>';
      }
      box.innerHTML = h + '</table>';
      out.innerHTML = 'Row ' + (row + 1) + ': ' + Wm[row].map(function (w, j) { return U.f(w, 1) + '×' + U.f(x[j], 1); }).join(' + ') + ' = <b>' + U.f(y[row]) + '</b>. A matrix with r rows and c columns turns a list of c numbers into a list of r numbers.';
    }
    draw();
  };

  // Ch. 4: sigmoid and tanh
  W.squash = function (host) {
    Book.head(host, 'Two squashing functions: σ and tanh', 'Move z. The logistic sigmoid σ(z) squeezes any number into (0, 1), good for “how much” (gates). tanh squeezes into (−1, 1), good for values. The dashed curves are their slopes, which matter for learning.');
    let z = 0.8;
    const ctr = el('div', { class: 'controls' }, host);
    Book.slider(ctr, 'z', -6, 6, 0.1, z, function (v) { z = v; draw(); }, function (v) { return v.toFixed(1); });
    const ch = el('div', null, host), out = U.out(host);
    const sg = function (v) { return 1 / (1 + Math.exp(-v)); };
    function draw() {
      const xs = []; for (let v = -6; v <= 6.001; v += 0.1) xs.push(v);
      const r = U.lines(ch, [
        { name: 'σ(z)', color: C.teal, points: xs.map(function (v) { return [v, sg(v)]; }), marker: 'none' },
        { name: 'tanh(z)', color: C.purple, points: xs.map(function (v) { return [v, Math.tanh(v)]; }), marker: 'none' },
        { name: 'σ′(z) = σ(1 − σ)', color: C.teal, dash: '5 4', width: 1.4, points: xs.map(function (v) { return [v, sg(v) * (1 - sg(v))]; }), marker: 'none' },
        { name: 'tanh′(z) = 1 − tanh²', color: C.purple, dash: '5 4', width: 1.4, points: xs.map(function (v) { return [v, 1 - Math.tanh(v) * Math.tanh(v)]; }), marker: 'none' },
        { color: C.orange, points: [[z, sg(z)], [z, Math.tanh(z)]], noline: true, r: 5 }
      ], { ymin: -1.05, ymax: 1.05, xticks: [-6, -4, -2, 0, 2, 4, 6], xlabel: 'z', height: 240 });
      out.innerHTML = 'σ(' + U.f(z, 1) + ') = ' + U.f(sg(z), 3) + ' &nbsp; tanh(' + U.f(z, 1) + ') = ' + U.f(Math.tanh(z), 3) + ' &nbsp; slopes ' + U.f(sg(z) * (1 - sg(z)), 3) + ' and ' + U.f(1 - Math.tanh(z) * Math.tanh(z), 3) + '. Far from 0 both slopes are almost 0: the function is “saturated”.';
    }
    draw();
  };

  // Ch. 5: softmax, with shift invariance and sharpness
  W.softmaxShift = function (host) {
    Book.head(host, 'Softmax: from scores to shares', 'Four scores e₁…e₄ (the paper calls them <b>energies</b>). Softmax exponentiates and divides by the total, so the results are positive and add to 1. Try “add 3 to all” (nothing changes) and “double all” (the winner takes more).');
    let e = [1.0, 2.0, 0.5, -1.0];
    const ctr = el('div', { class: 'controls' }, host), sl = [];
    e.forEach(function (v, j) { sl.push(Book.slider(ctr, 'e' + (j + 1), -4, 6, 0.1, v, function (q) { e[j] = q; draw(); }, function (q) { return q.toFixed(1); })); });
    const ctr2 = el('div', { class: 'controls' }, host);
    const set = function (f) { e = e.map(f); e.forEach(function (v, j) { sl[j].value = Math.max(-4, Math.min(6, v)); sl[j].dispatchEvent(new Event('input')); }); };
    Book.button(ctr2, 'add 3 to all', function () { set(function (v) { return v + 3; }); });
    Book.button(ctr2, 'subtract 3', function () { set(function (v) { return v - 3; }); });
    Book.button(ctr2, 'double all', function () { set(function (v) { return v * 2; }); });
    Book.button(ctr2, 'halve all', function () { set(function (v) { return v / 2; }); });
    const box = el('div', { class: 'scroll-x' }, host), ch = el('div', null, host);
    function draw() {
      const ex = e.map(Math.exp), Z = ex.reduce(function (a, b) { return a + b; }, 0), a = ex.map(function (v) { return v / Z; });
      box.innerHTML = '<table class="mtab"><tr><th></th>' + e.map(function (_, j) { return '<th>' + (j + 1) + '</th>'; }).join('') + '<th>sum</th></tr>' +
        '<tr><td>energy e</td>' + e.map(function (v) { return '<td>' + U.f(v) + '</td>'; }).join('') + '<td></td></tr>' +
        '<tr><td>exp(e)</td>' + ex.map(function (v) { return '<td>' + U.f(v) + '</td>'; }).join('') + '<td>' + U.f(Z) + '</td></tr>' +
        '<tr><td><b>α = exp(e)/sum</b></td>' + a.map(function (v) { return '<td><b>' + U.f(v, 3) + '</b></td>'; }).join('') + '<td>1.000</td></tr></table>';
      Book.chart.bars(ch, a.map(function (v, j) { return { label: 'α' + (j + 1), value: v, note: U.f(v, 2), color: C.teal }; }), { max: 1, height: 170, valFmt: function (v) { return v.toFixed(2); } });
    }
    draw();
  };

  // Ch. 6: words as one-hot vectors and embeddings
  W.oneHot = function (host) {
    Book.head(host, 'A word is a column of a matrix', 'The paper codes a word as a <b>1-of-K</b> vector: K numbers, all 0 except a single 1. Multiplying the embedding matrix E by it just picks one column: the word’s <b>embedding</b>. Click a word.');
    const words = ['<end>', '[UNK]', 'the', 'cat', 'dog', 'sees', 'green', '.'], m = 3, r = ATT.rng(5);
    const E = []; for (let i = 0; i < m; i++) { E.push([]); for (let k = 0; k < words.length; k++) E[i].push(+(r.normal() * 0.8).toFixed(2)); }
    let pick = 3;
    const row = el('div', null, host), box = el('div', { class: 'scroll-x' }, host), out = U.out(host);
    function draw() {
      row.innerHTML = ''; U.words(row, words.map(function (w, k) { return { w: w, cls: k === pick ? 'hi' : '', style: k === pick ? 'background:var(--accent);color:#fff' : '', on: function () { pick = k; draw(); } }; }), 'word');
      let h = '<table class="mtab"><tr><th>E (m = 3 rows, K = 8 columns)</th>' + words.map(function (w, k) { return '<th style="' + (k === pick ? 'color:var(--accent-ink)' : '') + '">' + U.esc(w) + '</th>'; }).join('') + '<th></th><th>E·x</th></tr>';
      for (let i = 0; i < m; i++) h += '<tr><td>row ' + (i + 1) + '</td>' + E[i].map(function (v, k) { return '<td style="' + (k === pick ? 'background:var(--accent-soft);font-weight:700' : 'opacity:.55') + '">' + U.f(v) + '</td>'; }).join('') + '<td>→</td><td><b>' + U.f(E[i][pick]) + '</b></td></tr>';
      h += '<tr><td>x (1-of-K)</td>' + words.map(function (_, k) { return '<td>' + (k === pick ? '<b>1</b>' : '0') + '</td>'; }).join('') + '<td></td><td></td></tr></table>';
      box.innerHTML = h;
      out.innerHTML = 'E·x = column “' + U.esc(words[pick]) + '” = (' + E.map(function (rw) { return U.f(rw[pick]); }).join(', ') + '). In the paper K = 30,000 words per language plus extras, and m = 620 numbers per word (App. A.2.3); the toy uses K = ' + TOY.src.size + ' (English) and ' + TOY.tgt.size + ' (French), m = 16. The numbers in E start random and are learned.';
    }
    draw();
  };

  // Ch. 8: chain rule for the probability of a sentence, using the toy's real conditionals
  W.chainRule = function (host) {
    Book.head(host, 'A sentence’s probability is a product of word probabilities', 'Eq. (2): p(y) = p(y₁)·p(y₂ | y₁)·p(y₃ | y₁, y₂)… Each factor comes from the trained toy translator, given the English. Edit the French (toy words only) and see which factor collapses.');
    const en = 'the man sees the white house .';
    const ctr = el('div', { class: 'controls' }, host);
    el('div', { class: 'small', html: 'English x: <b>' + en + '</b>' }, ctr);
    const inp = el('input', { type: 'text', value: "l' homme voit la maison blanche .", style: 'width:100%;max-width:420px;font:14px var(--font-mono)' }, host);
    const box = el('div', null, host), out = U.out(host);
    inp.addEventListener('input', draw);
    function draw() {
      const fr = BA.split(inp.value), bad = fr.filter(function (w) { return TOY.tgt.idx[w] == null; });
      if (bad.length) { box.innerHTML = ''; out.innerHTML = 'Not a toy French word: <b>' + U.esc(bad[0]) + '</b>. Toy French words include: le la l\' les homme maison voit blanche verte et .'; return; }
      const pr = BA.wordProbs(BA.model('search20'), BA.split(en), fr), words = fr.concat(['<end>']);
      U.hbars(box, words.map(function (w, i) { return { label: 'p(' + w + ' | ' + (i ? '…' + words[i - 1] : 'start') + ', x)', value: pr[i], note: U.f(pr[i], 3), color: pr[i] < 0.1 ? C.red : C.teal }; }), { labelW: 230, max: 1.15, width: 640, ticks: [0, 0.5, 1] });
      let lp = 0; pr.forEach(function (q) { lp += Math.log(q); });
      out.innerHTML = 'Product of the ' + pr.length + ' factors: p(y | x) = ' + (lp / Math.LN10 > -4 ? U.f(Math.exp(lp), 4) : '10^' + U.f(lp / Math.LN10, 1)) + '. Its log, a sum, is log p = ' + U.f(lp, 3) + '; training maximises this sum (toy).';
    }
    draw();
  };
})();
