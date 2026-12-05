/* Part VI widgets (the evidence): bleuCalc, table1, fig2, toyFig2, table2, fig3, toyAlign, softHard, longSent, toyLong, monotonic, scoreFamilies. */
(function () {
  'use strict';
  const Book = window.Book, W = Book.widgets, el = Book.el, U = window.BU, C = U.C;

  // Ch. 41: BLEU, computed
  W.bleuCalc = function (host) {
    Book.head(host, 'BLEU, step by step', 'Edit the candidate translation. BLEU counts how many of its 1-, 2-, 3- and 4-word sequences (n-grams) also appear in the reference (each counted at most as often as in the reference), averages the four precisions geometrically, and penalises candidates shorter than the reference.');
    const ref = el('input', { type: 'text', value: "l' homme voit la maison blanche .", style: 'width:100%;max-width:460px;font:14px var(--font-mono)' }, host);
    const hyp = el('input', { type: 'text', value: "l' homme voit la blanche maison .", style: 'width:100%;max-width:460px;font:14px var(--font-mono);margin-top:4px' }, host);
    const box = el('div', null, host), out = U.out(host);
    ref.addEventListener('input', draw); hyp.addEventListener('input', draw);
    function draw() {
      const h = BA.split(hyp.value), r = BA.split(ref.value), s = ATT.bleu([{ hyp: h, ref: r }]);
      box.innerHTML = ''; U.table(box, ['', 'matched / total', 'precision p_n'], [1, 2, 3, 4].map(function (n) { return [n + '-grams', s.match[n - 1] + ' / ' + s.total[n - 1], U.f(s.p[n - 1], 3)]; }).concat([['brevity penalty', 'c = ' + s.c + ', r = ' + s.r, U.f(s.bp, 3)]]));
      out.innerHTML = 'BLEU = 100 × BP × (p₁p₂p₃p₄)^(1/4) = <b>' + U.f(s.bleu, 2) + '</b>. (Top line: reference; bottom: candidate.) One swapped pair of words already removes several 2-, 3- and 4-gram matches. Real scores are computed over a whole test set at once, not sentence by sentence.';
    }
    draw();
  };

  // Ch. 42: Table 1 (paper numbers)
  const T1 = [['RNNencdec-30', 13.93, 24.19], ['RNNsearch-30', 21.50, 31.44], ['RNNencdec-50', 17.82, 26.71], ['RNNsearch-50', 26.75, 34.16], ['RNNsearch-50*', 28.45, 36.15], ['Moses', 33.30, 35.63]];
  W.table1 = function (host) {
    Book.head(host, 'Table 1, as bars', 'The paper’s BLEU scores on the 3003-sentence test set (Table 1). “All”: every sentence. “No UNK”: only sentences with no unknown word in the source or the reference, and the models were not allowed to output [UNK]. Choose a comparison.');
    const ctr = el('div', { class: 'controls' }, host); let col = 1, hi = 'none';
    Book.select(ctr, 'column', [{ value: 1, label: 'All' }, { value: 2, label: 'No UNK' }], 1, function (v) { col = +v; draw(); });
    Book.select(ctr, 'compare', [{ value: 'none', label: '—' }, { value: 'a', label: 'attention vs no attention (same length)' }, { value: 'b', label: 'RNNsearch-30 vs RNNencdec-50' }, { value: 'c', label: 'RNNsearch-50* vs Moses' }], hi, function (v) { hi = v; draw(); });
    const ch = el('div', null, host), out = U.out(host);
    function draw() {
      const sel = { none: [], a: [0, 1, 2, 3], b: [1, 2], c: [4, 5] }[hi];
      U.hbars(ch, T1.map(function (r, i) { return { label: r[0], value: r[col], note: r[col].toFixed(2), color: sel.length && sel.indexOf(i) < 0 ? 'var(--line)' : /search/.test(r[0]) ? C.teal : /Moses/.test(r[0]) ? C.orange : C.purple }; }), { labelW: 140, max: 40, width: 600, ticks: [0, 10, 20, 30, 40] });
      out.innerHTML = { none: 'Teal: RNNsearch; purple: RNNencdec; orange: the phrase-based system Moses. * trained much longer, until the development score stopped improving.', a: 'With the same training length, attention adds ' + U.f(T1[1][col] - T1[0][col]) + ' (30) and ' + U.f(T1[3][col] - T1[2][col]) + ' (50) BLEU.', b: 'RNNsearch-30, trained only on sentences of up to 30 words, beats RNNencdec-50 by ' + U.f(T1[1][col] - T1[2][col]) + ' BLEU (§5.1).', c: col === 2 ? 'On sentences with known words, RNNsearch-50* (36.15) is above Moses (35.63), and Moses uses an extra 418M-word monolingual corpus (§5.1).' : 'On all sentences Moses is still ahead (33.30 vs 28.45): unknown words hurt the neural models.' }[hi];
    }
    draw();
  };

  // Ch. 43: Fig. 2 redrawn from values read by eye
  const F2 = { L: [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 59], s50: [12.5, 20.8, 24.7, 26.3, 27.0, 27.6, 27.6, 26.6, 26.7, 26.9, 26.2, 26.5, 26.4], s30: [17.0, 21.5, 25.2, 26.6, 27.0, 26.0, 23.5, 19.0, 15.5, 12.5, 9.6, 8.0, 7.6], e50: [15.5, 18.6, 21.0, 22.4, 22.4, 20.8, 19.0, 16.8, 14.0, 10.5, 8.9, 7.3, 6.4], e30: [15.8, 19.6, 21.3, 21.8, 20.8, 18.6, 15.0, 10.6, 6.6, 4.6, 3.4, 1.9, 1.8] };
  W.fig2 = function (host) {
    Book.head(host, 'Fig. 2: BLEU against sentence length', 'Redrawn from Paper Fig. 2 with values read by eye every 5 words (≈, about ±0.5 BLEU). Full test set, including sentences with unknown words. Move the marker to read the four curves at one length.');
    let L = 40; const on = { s50: true, s30: true, e50: true, e30: true };
    const ctr = el('div', { class: 'controls' }, host);
    Book.slider(ctr, 'length', 0, 59, 1, L, function (v) { L = v; draw(); }, function (v) { return v + ' words'; });
    const S = [['s50', 'RNNsearch-50', C.teal, ''], ['s30', 'RNNsearch-30', C.teal, '2 4'], ['e50', 'RNNenc-50', C.purple, '8 4'], ['e30', 'RNNenc-30', C.purple, '6 3 2 3']];
    S.forEach(function (s) { const lab = el('label', null, ctr), cb = el('input', { type: 'checkbox' }, lab); cb.checked = true; lab.appendChild(document.createTextNode(' ' + s[1])); cb.addEventListener('change', function () { on[s[0]] = cb.checked; draw(); }); });
    const ch = el('div', null, host), out = U.out(host);
    const at = function (k) { const xs = F2.L; for (let i = 1; i < xs.length; i++) if (L <= xs[i]) { const t = (L - xs[i - 1]) / (xs[i] - xs[i - 1]); return F2[k][i - 1] + t * (F2[k][i] - F2[k][i - 1]); } return F2[k][xs.length - 1]; };
    function draw() {
      const r = U.lines(ch, S.filter(function (s) { return on[s[0]]; }).map(function (s) { return { name: s[1] + ' (≈)', color: s[2], dash: s[3], marker: 'none', points: F2.L.map(function (x, i) { return [x, F2[s[0]][i]]; }) }; }), { ymin: 0, ymax: 30, xmin: 0, xmax: 60, xticks: [0, 10, 20, 30, 40, 50, 60], xlabel: 'sentence length', ylabel: 'BLEU', height: 250 });
      Book.svg('line', { x1: r.X(L), x2: r.X(L), y1: r.Y(0), y2: r.Y(30), stroke: C.orange, 'stroke-dasharray': '3 3' }, r.svg);
      out.innerHTML = 'At ' + L + ' words (≈): ' + S.map(function (s) { return s[1] + ' ' + U.f(at(s[0]), 1); }).join(', ') + '. The paper: “the performance of RNNencdec dramatically drops as the length of the sentences increases … RNNsearch-50, especially, shows no performance deterioration even with sentences of length 50 or more” (§5.1).';
    }
    draw();
  };

  // Ch. 43: the same plot for the toys
  W.toyFig2 = function (host) {
    Book.head(host, 'The same experiment on the toy', 'Four stored toy models, trained like the paper’s four but at toy scale: on toy sentences of up to 12 or 20 words (the toy’s “-30” and “-50”). Each point: corpus BLEU of about 40 test sentences around that length. Dotted lines mark the training limits.');
    let dec = 'beam5';
    const ctr = el('div', { class: 'controls' }, host);
    Book.select(ctr, 'decoding', [{ value: 'beam5', label: 'beam 5' }, { value: 'greedy', label: 'greedy' }], dec, function (v) { dec = v; draw(); });
    const ch = el('div', null, host), out = U.out(host);
    const S = [['search20', 'toy RNNsearch-20', C.teal, ''], ['search12', 'toy RNNsearch-12', C.teal, '2 4'], ['encdec20', 'toy RNNencdec-20', C.purple, '8 4'], ['encdec12', 'toy RNNencdec-12', C.purple, '6 3 2 3']];
    function draw() {
      const r = U.lines(ch, S.map(function (s) { return { name: s[1], color: s[2], dash: s[3], marker: 'none', points: BA_R.models[s[0]][dec].curve.map(function (c) { return [c[0], c[1]]; }) }; }), { ymin: 0, ymax: 100, xmin: 6, xmax: 40, xticks: [6, 12, 20, 30, 40], xlabel: 'toy sentence length', ylabel: 'toy BLEU', height: 250 });
      [12, 20].forEach(function (x) { Book.svg('line', { x1: r.X(x), x2: r.X(x), y1: r.Y(0), y2: r.Y(100), stroke: 'var(--muted)', 'stroke-dasharray': '2 3' }, r.svg); });
      out.innerHTML = 'Overall toy BLEU (lengths 6–40): ' + S.map(function (s) { return s[1] + ' ' + U.f(BA_R.models[s[0]][dec].all, 1); }).join(', ') + '. As in the paper: the encoder–decoders fall with length even inside their training range; the RNNsearch models hold up to their training length and fall after it, and toy RNNsearch-12 beats toy RNNencdec-20 up to its own training length (12 words). One difference: past that length it falls below toy RNNencdec-20, so overall the toy does <em>not</em> repeat the paper’s “RNNsearch-30 beats RNNencdec-50” (all toy numbers).';
    }
    draw();
  };

  // Ch. 44: Table 2 with derived quantities
  const T2 = [['RNNenc-30', 8.46, 6.4, 109, 'TITAN BLACK', 28.1, 53.0], ['RNNenc-50', 6.00, 4.5, 108, 'Quadro K-6000', 44.0, 43.6], ['RNNsearch-30', 4.71, 3.6, 113, 'TITAN BLACK', 26.7, 47.2], ['RNNsearch-50', 2.88, 2.2, 111, 'Quadro K-6000', 40.7, 38.1], ['RNNsearch-50*', 6.67, 5.0, 252, 'Quadro K-6000', 36.7, 35.2]];
  W.table2 = function (host) {
    Book.head(host, 'Table 2, and what follows from it', 'The paper’s learning statistics (App. B, Table 2). Columns marked “derived” are our arithmetic: sentences seen = updates × 80; sentences per epoch = sentences seen ÷ epochs; updates per hour = updates ÷ hours.');
    const box = el('div', null, host), ch = el('div', null, host), out = U.out(host);
    U.table(box, ['model', 'updates (×10⁵)', 'epochs', 'hours', 'GPU', 'train NLL', 'dev NLL', 'sentences seen (derived)', 'per epoch (derived)', 'updates/hour (derived)'], T2.map(function (r) { const seen = r[1] * 1e5 * 80; return [r[0], r[1].toFixed(2), r[2], r[3], r[4], r[5], r[6], U.f(seen / 1e6, 1) + ' M', U.f(seen / r[2] / 1e6, 1) + ' M', U.int(r[1] * 1e5 / r[3])]; }));
    U.hbars(ch, T2.map(function (r) { return { label: r[0], value: r[1] * 1e5 / r[3], note: U.int(r[1] * 1e5 / r[3]) + ' updates/hour', color: /search/.test(r[0]) ? C.teal : C.purple }; }), { labelW: 130, width: 600, max: 11000 });
    out.innerHTML = 'All runs took about 4.5 days (108–113 hours) except RNNsearch-50*, 252 hours. Attention models made fewer updates in the same time: each update is more expensive. NLL values are per sentence, and sentence lengths differ between the -30 and -50 sets, so compare within a column only (Table 2’s note). The implied ~10–13 million sentence pairs per epoch is our estimate; the paper does not state the number of pairs.';
  };

  // Ch. 45: Fig. 3 (a) and (d), schematic
  const F3 = {
    a: { src: ['The', 'agreement', 'on', 'the', 'European', 'Economic', 'Area', 'was', 'signed', 'in', 'August', '1992', '.', '<end>'], tgt: ["L'", 'accord', 'sur', 'la', 'zone', 'économique', 'européenne', 'a', 'été', 'signé', 'en', 'août', '1992', '.', '<end>'],
      cells: [[0, 0, 1], [1, 1, 1], [2, 2, 1], [3, 3, 1], [4, 6, 1], [5, 5, 1], [6, 4, 1], [7, 7, 1], [8, 7, 0.5], [8, 8, 0.5], [9, 8, 1], [10, 9, 1], [11, 10, 1], [12, 11, 1], [13, 12, 1], [14, 13, 1]] },
    d: { src: ['"', 'This', 'will', 'change', 'my', 'future', 'with', 'my', 'family', ',', '"', 'the', 'man', 'said', '.', '<end>'], tgt: ['"', 'Cela', 'va', 'changer', 'mon', 'avenir', 'avec', 'ma', 'famille', '"', ',', 'a', 'dit', "l'", 'homme', '.', '<end>'],
      cells: [[0, 0, 1], [1, 1, 1], [2, 2, 0.5], [2, 3, 0.5], [3, 3, 1], [4, 4, 1], [5, 5, 1], [6, 6, 1], [7, 7, 1], [8, 8, 1], [9, 10, 0.6], [9, 9, 0.4], [10, 9, 1], [11, 13, 0.6], [11, 12, 0.4], [12, 13, 1], [13, 11, 0.5], [13, 12, 0.5], [14, 12, 1], [15, 14, 1], [16, 15, 1]] }
  };
  W.fig3 = function (host) {
    Book.head(host, 'Fig. 3 (a) and (d), schematic', 'A schematic of two of the paper’s four alignment plots: the brightest cell (or two) in each row of Paper Fig. 3, read by eye; these are not the paper’s α values. Rows: generated French; columns: English source. White = attention, black = none, as in the paper.');
    const ctr = el('div', { class: 'controls' }, host); let k = 'a';
    Book.select(ctr, 'plot', [{ value: 'a', label: '(a) European Economic Area' }, { value: 'd', label: '(d) the man said' }], k, function (v) { k = v; draw(); });
    const box = el('div', null, host), out = U.out(host);
    function draw() {
      const f = F3[k], A = f.tgt.map(function () { return f.src.map(function () { return 0; }); });
      f.cells.forEach(function (c) { A[c[0]][c[1]] = c[2]; });
      box.innerHTML = ''; U.heatmap(box, A, f.src, f.tgt, { cell: 22, maxw: 520 });
      out.innerHTML = k === 'a' ? 'Mostly a diagonal, with one inversion: “zone” looks at “Area”, then the model steps back one word at a time for “économique” (Economic) and “européenne” (European). (Schematic after Paper Fig. 3a.)' : '“l’” looks at both “the” and “man”, and “a dit” spreads over “said” and the words around it: soft alignment at work. (Schematic after Paper Fig. 3d; the shared rows are approximate.)';
    }
    draw();
  };

  // Ch. 45: the toy's own alignments, for any sentence
  W.toyAlign = function (host) {
    Book.head(host, 'Your own Fig. 3', 'Type a toy sentence. The trained toy RNNsearch-20 translates it (beam 5) and shows its α matrix, drawn like the paper’s. Orange frames mark the toy language’s true word links.');
    const inp = el('input', { type: 'text', value: 'the European economic area finds the white black dogs .', style: 'width:100%;max-width:520px;font:14px var(--font-mono)' }, host);
    const box = el('div', null, host), out = U.out(host);
    inp.addEventListener('input', draw);
    function draw() {
      box.innerHTML = '';
      const en = BA.split(inp.value), ref = TOY.translate(en);
      if (ref.error) { out.innerHTML = U.esc(ref.error) + '.'; return; }
      const r = BA.say(BA.model('search20'), en, 5), fr = r.fr.concat(['<end>']);
      const svg = U.heatmap(box, r.A.map(function (q) { return Array.from(q); }), en, fr, { cell: en.length > 14 ? 18 : 24, maxw: 560 });
      if (r.fr.join(' ') === ref.fr.join(' ')) {
        const lw = parseFloat(svg.querySelector('rect').getAttribute('x')), th = parseFloat(svg.querySelector('rect').getAttribute('y')), c = en.length > 14 ? 18 : 24;
        ref.links.forEach(function (l) { Book.svg('rect', { x: lw + l[0] * c + 2, y: th + l[1] * c + 2, width: c - 4, height: c - 4, fill: 'none', stroke: '#dd7a1f', 'stroke-width': 1.6 }, svg); });
      }
      let hit = 0; ref.links.forEach(function (l) { if (r.A[l[1]] && r.A[l[1]][l[0]] > 0.15) hit++; });
      out.innerHTML = (r.fr.join(' ') === ref.fr.join(' ') ? '✓ Correct translation. ' : '✗ The toy got this one wrong (correct: ' + U.esc(ref.fr.join(' ')) + '); links not drawn. ') + 'Largely diagonal, with jumps for adjective order. ' + hit + ' of ' + ref.links.length + ' true links get α > 0.15 (toy).';
    }
    draw();
  };

  // Ch. 46: soft vs hard alignment on the article
  W.softHard = function (host) {
    Book.head(host, 'Choosing “l’”: soft attention against hard', 'The trained toy RNNsearch-20 is about to write the French article for “the”. The bars show where its own (soft) attention goes. Then force a hard alignment, all weight on one English word, and compare the probabilities of the four articles.');
    const ctr = el('div', { class: 'controls' }, host);
    const sents = ['the man sees the white house .', 'the woman sees the tree .', 'the cat sees the planes .', 'the dog likes the green school .'];
    let sent = sents[0], pos = 'subject';
    Book.select(ctr, 'sentence', sents, sent, function (v) { sent = v; draw(); });
    Book.select(ctr, 'which article', [{ value: 'subject', label: 'first “the”' }, { value: 'object', label: 'second “the”' }], pos, function (v) { pos = v; draw(); });
    const box = el('div', null, host), ch = el('div', null, host), out = U.out(host);
    function draw() {
      const m = BA.model('search20'), en = BA.split(sent), ref = TOY.translate(en).fr, tr = BA.trace(m, en, ref);
      const jThe = pos === 'subject' ? 0 : en.indexOf('the', 1), iArt = ref.indexOf(ref.filter(function (w, i) { return /^(le|la|l'|les)$/.test(w) && (pos === 'subject' ? i === 0 : i > 0); })[0]);
      let jN = jThe + 1; while (TOY.ADJ[en[jN]]) jN++;
      const st = tr.steps[iArt], arts = ['le', 'la', "l'", 'les'].map(function (w) { return TOY.tgt.idx[w]; });
      const prevId = iArt ? TOY.tgt.idx[ref[iArt - 1]] : -1;
      const hard = function (j) { const a = en.map(function (_, q) { return q === j ? 1 : 0; }); return m.stepAlpha(tr.enc, st.s, prevId, a).p; };
      const rows = [['soft (the model’s own α)', st.p], ['hard on “the”', hard(jThe)], ['hard on “' + en[jN] + '”', hard(jN)]];
      box.innerHTML = ''; U.alphaBars(box, en, Array.from(st.alpha), { max: 1, cw: 64, bold: jThe });
      ch.innerHTML = ''; U.table(ch, ['attention', 'p(le)', 'p(la)', 'p(l’)', 'p(les)', 'chosen'], rows.map(function (r) { const ps = arts.map(function (k) { return r[1][k]; }), best = ps.indexOf(Math.max.apply(null, ps)); return [r[0]].concat(ps.map(function (p, q) { return q === best ? '<b>' + U.f(p, 3) + '</b>' : U.f(p, 3); })).concat([['le', 'la', "l'", 'les'][best] + (['le', 'la', "l'", 'les'][best] === ref[iArt] ? ' ✓' : ' ✗')]); }));
      const aN = st.alpha[jN], aT = st.alpha[jThe];
      out.innerHTML = 'Correct article: “' + ref[iArt] + '”. The toy’s own α puts ' + U.pct(aT) + ' on “the” and ' + U.pct(aN) + ' on “' + en[jN] + '”' + (aN > 0.5 ? ': the toy learned to read the article off the noun, which carries the gender, number and first letter.' : '.') + ' A hard alignment on “the” alone gives the decoder only that annotation (which, thanks to the bidirectional encoder, may still carry some news of the noun). The paper: “Any hard alignment will map [the] to [l’] and [man] to [homme]. This is not helpful for translation” (§5.2.1). Toy numbers.';
    }
    draw();
  };

  // Ch. 47: fragments of the paper's two long examples (§5.2.2; also App. C, Table 3)
  W.longSent = function (host) {
    Book.head(host, 'Where the encoder–decoder lost the thread', 'Short fragments of the paper’s two long examples (§5.2.2, repeated in App. C, Table 3), aligned by meaning. Both source sentences are about 40 words long. The fragments come from the part after the point where RNNencdec-50 started to drift.');
    const rows = [
      ['1', 'to carry out a diagnosis or a procedure', 'd’un diagnostic ou de prendre un diagnostic', 'pour effectuer un diagnostic ou une procédure'],
      ['1', 'based on his status as a health care worker at a hospital', 'en fonction de son état de santé (“based on his state of health”)', 'selon son statut de travailleur des soins de santé à l’hôpital'],
      ['2', 'with audiences via digital platforms that are becoming ever more important', 'avec les lecteurs numériques qui deviennent plus complexes', 'avec des publics via des plateformes numériques de plus en plus importantes']
    ];
    const box = el('div', null, host), out = U.out(host);
    U.table(box, ['example', 'English source (part)', 'RNNencdec-50', 'RNNsearch-50'], rows.map(function (r) { return [r[0], r[1], '<span style="color:' + C.red + '">' + U.esc(r[2]) + '</span>', '<span style="color:' + C.green + '">' + U.esc(r[3]) + '</span>']; }));
    out.innerHTML = 'The encoder–decoder’s French stays fluent but stops saying what the English says. Paper: RNNencdec-50 “correctly translated the source sentence until [a medical center]. However, from there on … it deviated from the original meaning” (§5.2.2). In the second example it drifted “after generating approximately 30 words”, then even forgot to close a quotation mark. The gloss in quotation marks is the paper’s; in example 2, “lecteurs” means readers and “plus complexes” more complex (our glosses).';
  };

  // Ch. 47: the same phenomenon on the toy
  W.toyLong = function (host) {
    Book.head(host, 'Long toy sentences: both toys side by side', 'Toy sentences of 15–19 words, within both toys’ training range (up to 20). Red marks words that differ from the toy language’s correct French. Pick one, or draw a random one.');
    const ctr = el('div', { class: 'controls' }, host);
    const list = [BA.EX.long, 'the plane likes the European black houses and the European area wants the economic French planes .', 'the cats find the French women and the plane likes the black trees with the white black book .', 'the cat wants the car with the areas and the bank wants the school with the woman .', 'the red economic agreement likes the black book and the woman wants the dog .'];
    let sent = list[0], seed = 0;
    Book.select(ctr, 'sentence', list.map(function (s) { return { value: s, label: s.slice(0, 44) + '…' }; }), sent, function (v) { sent = v; draw(); });
    Book.button(ctr, 'Random 15–19 words', function () { seed++; const r = ATT.rng(300 + seed); let p; do { p = TOY.pair(r, 15 + r.int(5)); } while (p.en.length < 15 || p.en.length > 19); sent = p.en.join(' '); draw(); });
    const box = el('div', null, host), out = U.out(host);
    function draw() {
      const en = BA.split(sent), ref = TOY.translate(en).fr;
      const e = BA.say(BA.model('encdec20'), en, 5).fr, s = BA.say(BA.model('search20'), en, 5).fr;
      box.innerHTML = ''; U.words(box, en, 'English'); BA.diff(box, e, ref, 'RNNencdec'); BA.diff(box, s, ref, 'RNNsearch'); U.words(box, ref, 'correct');
      const be = ATT.bleu([{ hyp: e, ref: ref }]).bleu, bs = ATT.bleu([{ hyp: s, ref: ref }]).bleu;
      out.innerHTML = en.length + ' words. Sentence BLEU: toy RNNencdec-20 ' + U.f(be, 1) + ', toy RNNsearch-20 ' + U.f(bs, 1) + '. Like the paper’s example, the encoder–decoder usually keeps the sentence’s shape (articles, “et”, verbs) but swaps nouns and adjectives for others.';
    }
    draw();
  };

  // Ch. 48: monotonic window vs free attention
  W.monotonic = function (host) {
    Book.head(host, 'A window that can only move forward', 'Graves (2013) used Gaussian windows whose position can only increase. Here a Gaussian window (width σ) is fitted, row by row, to the toy language’s true links for a French noun phrase, with its centre never moving left. Left: the best forward-only window. Right: the trained toy RNNsearch-20.');
    const ctr = el('div', { class: 'controls' }, host);
    let sent = 'the cat sees the European economic area .', sig = 0.6;
    Book.select(ctr, 'sentence', ['the cat sees the European economic area .', 'the man likes the white French car .', 'the cat sees the dog .'], sent, function (v) { sent = v; draw(); });
    Book.slider(ctr, 'window width σ', 0.3, 2, 0.1, sig, function (v) { sig = v; draw(); }, function (v) { return v.toFixed(1); });
    const g = el('div', { class: 'grid2' }, host), a = el('div', null, g), b = el('div', null, g), out = U.out(host);
    function draw() {
      const en = BA.split(sent), ref = TOY.translate(en), fr = ref.fr;
      const want = fr.map(function (_, i) { const js = ref.links.filter(function (l) { return l[1] === i; }).map(function (l) { return l[0]; }); return js.length ? js[0] : null; });
      let pos = 0, miss = 0; const A = [];
      want.forEach(function (j) { if (j != null) { if (j < pos) miss++; pos = Math.max(pos, j); } const row = en.map(function (_, q) { return Math.exp(-0.5 * Math.pow((q - pos) / sig, 2)); }); const s = row.reduce(function (x, y) { return x + y; }, 0); A.push(row.map(function (v) { return v / s; })); });
      a.innerHTML = ''; el('div', { class: 'small', text: 'forward-only Gaussian window' }, a); U.heatmap(a, A, en, fr, { cell: 22, maxw: 330 });
      const r = BA.trace(BA.model('search20'), en, fr);
      b.innerHTML = ''; el('div', { class: 'small', text: 'toy RNNsearch-20 (soft, free)' }, b); U.heatmap(b, r.A.slice(0, fr.length).map(function (q) { return Array.from(q); }), en, fr, { cell: 22, maxw: 330 });
      out.innerHTML = miss ? miss + ' French word(s) need to look back to an earlier English word; the forward-only window cannot, so it stays on the wrong word. “In the context of machine translation, this is a severe limitation, as (long-distance) reordering is often needed” (§6.1).' : 'No reordering in this sentence: a forward-only window is enough here.';
    }
    draw();
  };

  // Ch. 49: additive vs dot-product scores (a look ahead)
  W.scoreFamilies = function (host) {
    Book.head(host, 'Other ways to score: a look ahead', 'The trained toy’s query s<sub>i−1</sub> and annotations, scored two ways: the paper’s additive score v<sub>a</sub>ᵀtanh(W<sub>a</sub>s + U<sub>a</sub>h<sub>j</sub>), and a cheaper “multiplicative” score of the kind later work used, the scaled dot product of the same projections, (W<sub>a</sub>s)·(U<sub>a</sub>h<sub>j</sub>)/√n′. Only the first was trained; the second just reuses its matrices.');
    const ctr = el('div', { class: 'controls' }, host); let i = 5;
    const en = BA.split(BA.EX.area), fr = TOY.translate(en).fr;
    Book.slider(ctr, 'French word i', 1, fr.length + 1, 1, i, function (v) { i = v; draw(); }, function (v) { return v + ' (' + (fr[v - 1] || '<end>') + ')'; });
    const box = el('div', null, host), out = U.out(host);
    function draw() {
      const m = BA.model('search20'), tr = BA.trace(m, en, fr), st = tr.steps[i - 1], T = new ATT.Tape(false);
      const q = ATT.lin(T, m.P, [[m.Wa, st.s]], null).v, n1 = q.length;
      const dot = tr.enc.uh.map(function (u) { let s = 0; for (let k = 0; k < n1; k++) s += q[k] * u.v[k]; return s / Math.sqrt(n1); });
      const rows = [['additive (trained)', Array.from(st.alpha)], ['scaled dot product', Array.from(ATT.softmax(dot))]];
      box.innerHTML = '';
      rows.forEach(function (r) { el('div', { class: 'small', text: r[0] }, box); U.alphaBars(box, en, r[1], { max: 1, cw: 56 }); });
      out.innerHTML = 'For “' + (fr[i - 1] || '<end>') + '”, the additive score peaks on “' + en[rows[0][1].indexOf(Math.max.apply(null, rows[0][1]))] + '”; the untrained dot-product score on “' + en[rows[1][1].indexOf(Math.max.apply(null, rows[1][1]))] + '”. A dot-product score trained from the start can work as well and is cheaper; the Transformer (lesson 8) builds everything on it.';
    }
    draw();
  };
})();
