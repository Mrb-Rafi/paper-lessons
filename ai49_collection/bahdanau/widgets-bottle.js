/* Part III widgets (the bottleneck): encdecDiagram, encdecWrite, memoryBox, encdecLong. */
(function () {
  'use strict';
  const Book = window.Book, W = Book.widgets, el = Book.el, U = window.BU, C = U.C;

  // colour a French output against the toy's reference: green where it matches position by position
  BA.diff = function (parent, hyp, ref, label) {
    return U.words(parent, hyp.map(function (w, i) { const ok = ref[i] === w; return { w: w, style: ok ? 'background:' + U.rgba(C.green, 0.18) : 'background:' + U.rgba(C.red, 0.22) + ';text-decoration:underline' }; }), label);
  };

  // Ch. 17: the encoder–decoder, drawn for the trained toy RNNencdec-20
  W.encdecDiagram = function (host) {
    Book.head(host, 'Encode everything, then decode', 'The trained toy RNNencdec-20: the encoder reads the English into states; only the last one, c, is passed on. The decoder writes French one word at a time from c and its own previous word. Step through the decoder.');
    const en = BA.split(BA.EX.man); let t = 0;
    const ctr = el('div', { class: 'controls' }, host);
    Book.button(ctr, 'Next word ▸', function () { t = Math.min(t + 1, out0.fr.length + 1); draw(); });
    Book.button(ctr, 'Reset', function () { t = 0; draw(); });
    const box = el('div', null, host), out = U.out(host);
    const m = BA.model('encdec20'), out0 = BA.say(m, en, 1);
    function draw() {
      const fr = out0.fr.concat(['<end>']), n = en.length, k = fr.length, cw = 64, Wd = (n + k) * cw + 120;
      box.innerHTML = ''; const svg = U.svg(box, Wd, 200, 620);
      for (let j = 0; j < n; j++) {
        const x = 10 + j * cw;
        U.box(svg, x, 150, cw - 8, 26, { t: en[j], s: 11 }); U.box(svg, x + 4, 90, cw - 16, 26, { t: 'h' + (j + 1), s: 11, fill: U.rgba(C.blue, 0.15) });
        U.arrow(svg, x + cw / 2 - 4, 150, x + cw / 2 - 4, 118, {});
        if (j < n - 1) U.arrow(svg, x + cw - 12, 103, x + cw + 4, 103, { color: C.blue });
      }
      const cx = 10 + n * cw + 20;
      U.box(svg, cx, 84, 60, 38, { t: 'c', b: true, s: 14, fill: U.rgba(C.orange, 0.25), stroke: C.orange });
      U.arrow(svg, cx - 24, 103, cx, 103, { color: C.orange, w: 2.4 });
      for (let i = 0; i < k; i++) {
        const x = cx + 90 + i * cw, on = i < t;
        U.box(svg, x, 90, cw - 8, 26, { t: 's' + (i + 1), s: 11, fill: on ? U.rgba(C.purple, 0.18) : 'var(--panel)' });
        U.box(svg, x, 30, cw - 8, 26, { t: on ? fr[i] : '?', s: 11, b: on, fill: on ? 'var(--accent-soft)' : 'var(--panel)' });
        if (on) U.arrow(svg, x + cw / 2 - 4, 90, x + cw / 2 - 4, 58, {});
        if (i > 0) U.arrow(svg, x - 12, 103, x, 103, { color: C.purple });
        Book.svg('path', { d: 'M' + (cx + 60) + ',120 Q' + (x + 10) + ',190 ' + (x + cw / 2 - 4) + ',118', fill: 'none', stroke: U.rgba(C.orange, 0.5), 'stroke-dasharray': '3 3' }, svg);
      }
      out.innerHTML = t === 0 ? 'Every decoder step receives the same c (dashed). Toy RNNencdec-20 output: <b>' + U.esc(out0.fr.join(' ')) + '</b>' : 'Step ' + Math.min(t, k) + ': the decoder used c, its state and the previous word “' + (t > 1 ? fr[t - 2] : 'start') + '” to pick “' + fr[Math.min(t, k) - 1] + '”.';
    }
    draw();
  };

  // Ch. 17: type a sentence and let the toy RNNencdec-20 translate it
  W.encdecWrite = function (host) {
    Book.head(host, 'The toy encoder–decoder at work', 'Type a toy English sentence (words such as the, man, woman, cat, dog, house, tree, car, area, green, red, European, sees, likes, wants, and, with, in, “.”). The trained toy RNNencdec-20 translates it through one 32-number vector c. Green words match the toy language’s correct French; red ones do not.');
    const inp = el('input', { type: 'text', value: 'the black cat likes the green tree .', style: 'width:100%;max-width:520px;font:14px var(--font-mono)' }, host);
    const box = el('div', null, host), out = U.out(host);
    inp.addEventListener('input', draw);
    function draw() {
      box.innerHTML = '';
      const en = BA.split(inp.value), ref = TOY.translate(en);
      if (ref.error) { out.innerHTML = U.esc(ref.error) + '.'; return; }
      const m = BA.model('encdec20'), r = BA.say(m, en, 5);
      const T = new ATT.Tape(false), enc = m.encode(T, TOY.src.enc(en), false);
      U.strip(el('div', null, box), BA.v(enc.cfix), { cell: 14, max: 1, label: 'c = →h_Tx (32 numbers): everything the decoder will ever see of the English' });
      BA.diff(box, r.fr, ref.fr, 'toy output'); U.words(box, ref.fr, 'correct');
      const ok = r.fr.join(' ') === ref.fr.join(' ');
      out.innerHTML = en.length + ' English words. ' + (ok ? 'Correct.' : 'Wrong somewhere: make the sentence longer and errors pile up.') + ' (toy, beam 5)';
    }
    draw();
  };

  // Ch. 18: how many items fit in one fixed-size vector? (superposition memory, exact Monte Carlo)
  W.memoryBox = function (host) {
    Book.head(host, 'How much can one vector hold?', 'A toy memory, no neural network: store T words (random 32-number vectors from a 50-word vocabulary) in one d-number vector c by adding each word, scrambled by a random position-specific matrix. Then read word t back by unscrambling and choosing the nearest vocabulary word. Attention instead keeps all T vectors.');
    let d = 32;
    const ctr = el('div', { class: 'controls' }, host);
    Book.slider(ctr, 'size of c (d)', 8, 128, 8, d, function (v) { d = v; draw(); }, function (v) { return v; });
    const ch = el('div', null, host), out = U.out(host);
    function trial(Tn, dd, r) {
      const K = 50, D = 32, V = []; for (let k = 0; k < K; k++) { const v = []; for (let q = 0; q < D; q++) v.push(r.normal() / Math.sqrt(D)); V.push(v); }
      const P = []; for (let t = 0; t < Tn; t++) { const M = []; for (let i = 0; i < dd; i++) { const row = []; for (let q = 0; q < D; q++) row.push(r.normal() / Math.sqrt(dd)); M.push(row); } P.push(M); }
      const ids = [], c = new Array(dd).fill(0);
      for (let t = 0; t < Tn; t++) { const id = r.int(K); ids.push(id); for (let i = 0; i < dd; i++) { let s = 0; for (let q = 0; q < D; q++) s += P[t][i][q] * V[id][q]; c[i] += s; } }
      let ok = 0;
      for (let t = 0; t < Tn; t++) {
        const g = new Array(D).fill(0); for (let q = 0; q < D; q++) for (let i = 0; i < dd; i++) g[q] += P[t][i][q] * c[i];
        let best = -1, bs = -Infinity; for (let k = 0; k < K; k++) { let s = 0; for (let q = 0; q < D; q++) s += g[q] * V[k][q]; if (s > bs) { bs = s; best = k; } }
        if (best === ids[t]) ok++;
      }
      return ok / Tn;
    }
    function draw() {
      const r = ATT.rng(5), lens = [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 60], pts = lens.map(function (L) { let s = 0; for (let k = 0; k < 6; k++) s += trial(L, d, r); return [L, s / 6]; });
      U.lines(ch, [{ name: 'one vector c of size ' + d, color: C.orange, points: pts }, { name: 'keep all T vectors (attention)', color: C.teal, points: lens.map(function (L) { return [L, 1]; }), dash: '5 4' }], { ymin: 0, ymax: 1.05, xticks: [1, 10, 20, 30, 40, 50, 60], xlabel: 'number of words stored, T', ylabel: 'share recalled', height: 230 });
      out.innerHTML = 'With d = ' + d + ': ' + U.pct(pts[3][1]) + ' of 6 words recalled, ' + U.pct(pts[7][1]) + ' of 24, ' + U.pct(pts[10][1]) + ' of 60 (6 random trials each). Whatever d is, a fixed size eventually fills up; a list that grows with the sentence does not.';
    }
    U.later(draw);
  };

  // Ch. 19: the trained toy encoder–decoder on longer and longer sentences
  W.encdecLong = function (host) {
    Book.head(host, 'Longer sentences, more mistakes', 'Pick a length. A random toy sentence of that length is translated by the trained toy RNNencdec-20 (trained on sentences of up to 20 words). Errors are red. Press “Another” for a new sentence.');
    let L = 10, seed = 1;
    const ctr = el('div', { class: 'controls' }, host);
    Book.slider(ctr, 'length', 6, 36, 1, L, function (v) { L = v; draw(); }, function (v) { return v + ' words'; });
    Book.button(ctr, 'Another', function () { seed++; draw(); });
    const box = el('div', null, host), ch = el('div', null, host), out = U.out(host);
    function draw() {
      const r = ATT.rng(1000 + seed * 97 + L); let p; do { p = TOY.pair(r, L); } while (Math.abs(p.en.length - L) > 2);
      const m = BA.model('encdec20'), h = BA.say(m, p.en, 1);
      box.innerHTML = ''; U.words(box, p.en, 'English'); BA.diff(box, h.fr, p.fr, 'toy output'); U.words(box, p.fr, 'correct');
      const b = ATT.bleu([{ hyp: h.fr, ref: p.fr }]).bleu;
      const cur = BA_R.models.encdec20.greedy.curve;
      U.lines(ch, [{ name: 'toy RNNencdec-20, BLEU by length (about 40 test sentences per point)', color: C.purple, points: cur.map(function (c) { return [c[0], c[1]]; }) }, { color: C.orange, points: [[p.en.length, b]], noline: true, r: 6 }], { ymin: 0, ymax: 100, xticks: [6, 10, 15, 20, 25, 30, 35, 40], xlabel: 'sentence length', ylabel: 'toy BLEU', height: 200 });
      out.innerHTML = 'This sentence: ' + p.en.length + ' words, toy BLEU ' + U.f(b, 1) + ' (orange dot). BLEU (explained in Part VI) scores overlap with the correct French from 0 to 100. The curve already falls inside the training range and keeps falling.';
    }
    draw();
  };
})();
