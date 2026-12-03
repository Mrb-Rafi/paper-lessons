/* A miniature statistical machine translation system for the rescoring chapter (adds S2S.smt): word translation
   probabilities learned with IBM Model 1 (EM), a bigram language model, and a small beam decoder that may drop a word, fuse
   nothing, and swap neighbours. It plays the part of the paper's phrase-based baseline: a separate system that proposes an
   n-best list. It is far simpler than a real phrase-based system. Trained only on the toy's training sentences. */
(function () {
  'use strict';
  const T = window.S2S, ML = window.ML;
  T.smt = function () {
    if (T._smt) return T._smt;
    const P = T.petit(), Vs = P.src.size, Vt = P.tgt.size, data = P.train.filter(function (_, i) { return i % 5 === 0; }).concat(P.give);
    // IBM Model 1: t[e][f], uniform start, 8 EM rounds
    let t = ML.mat(Vs, Vt, function () { return 1 / Vt; });
    for (let it = 0; it < 8; it++) {
      const c = ML.mat(Vs, Vt, function () { return 1e-6; });
      data.forEach(function (q) { q.t.forEach(function (f) { let z = 0; q.s.forEach(function (e) { z += t[e][f]; }); q.s.forEach(function (e) { c[e][f] += t[e][f] / z; }); }); });
      t = c.map(function (r) { const s = ML.sum(r); return r.map(function (x) { return x / s; }); });
    }
    const opts = t.map(function (r) { return ML.topk(r, 3).filter(function (f) { return r[f] > 0.04; }).map(function (f) { return [f, Math.log(r[f])]; }); });
    // bigram language model of the target side
    const b = ML.mat(Vt, Vt, function () { return 0.01; });
    data.forEach(function (q) { let p = 0; q.t.concat([0]).forEach(function (w) { b[p][w]++; p = w; }); });
    const lm = b.map(function (r) { const s = ML.sum(r); return r.map(function (x) { return Math.log(x / s); }); });
    const DROP = Math.log(0.08), SWAP = Math.log(0.25), WORD = 0.9;
    // beam over (next source position, whether one word was skipped and waits)
    function nbest(src, n) {
      let hyps = [{ ids: [], pos: 0, wait: -1, s: 0, last: 0 }]; const done = new Map();
      for (let step = 0; step < src.length + 1; step++) {
        const next = [];
        hyps.forEach(function (h) {
          const emit = function (k, pos, wait, pen) {
            opts[src[k]].forEach(function (o) { next.push({ ids: h.ids.concat([o[0]]), pos: pos, wait: wait, s: h.s + pen + o[1] + lm[h.last][o[0]] + WORD, last: o[0] }); });
            next.push({ ids: h.ids, pos: pos, wait: wait, s: h.s + pen + DROP, last: h.last });
          };
          if (h.wait >= 0) emit(h.wait, h.pos, -1, 0);                             // the word that was jumped over
          if (h.pos < src.length) {
            if (h.wait < 0) { emit(h.pos, h.pos + 1, -1, 0); if (h.pos + 1 < src.length) emit(h.pos + 1, h.pos + 2, h.pos, SWAP); }
            else emit(h.pos, h.pos + 1, h.wait, SWAP);
          }
          if (h.pos >= src.length && h.wait < 0) { const s = h.s + lm[h.last][0], k = h.ids.join(); if (!done.has(k) || done.get(k).s < s) done.set(k, { ids: h.ids, s: s }); }
        });
        const best = new Map();
        next.forEach(function (h) { const k = h.ids.join() + '|' + h.pos + '|' + h.wait; if (!best.has(k) || best.get(k).s < h.s) best.set(k, h); });
        hyps = Array.from(best.values()).sort(function (x, y) { return y.s - x.s; }).slice(0, 150);
      }
      hyps.forEach(function (h) { if (h.pos >= src.length && h.wait < 0) { const s = h.s + lm[h.last][0], k = h.ids.join(); if (!done.has(k) || done.get(k).s < s) done.set(k, { ids: h.ids, s: s }); } });
      return Array.from(done.values()).sort(function (x, y) { return y.s - x.s; }).slice(0, n);
    }
    return (T._smt = { t: t, opts: opts, lm: lm, nbest: nbest });
  };
})();
