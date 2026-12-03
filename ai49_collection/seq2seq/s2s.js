/* The toy behind the Seq2Seq Interactive Web Book (window.S2S): a small encoder–decoder network with hand-written
   backpropagation through time, plus the paper's training and decoding recipe.
   - Model: deep LSTM (or a plain RNN) encoder and decoder with separate weights, embeddings, softmax over the target words.
   - Training: sum of log-probabilities per sentence, gradient divided by the batch size, global-norm clipping at 5,
     SGD without momentum (Adam optional, for demos that need speed), weights drawn from U(−0.08, 0.08).
   - Decoding: greedy, left-to-right beam search, ensembles (averaged probabilities), n-best rescoring.
   - Metrics: perplexity, BLEU (multi-bleu style), exact match.  Data: three small sequence tasks (see S2S.task, S2S.petit).
   Parameters live in ONE flat array (model.p) with the gradient in model.g, so the gradient norm is the global norm.
   Depends on window.ML (math.js). Gradient-checked in _work/test.mjs. */
(function () {
  'use strict';
  const ML = window.ML, S2S = window.S2S = {};
  const EOS = 0, UNK = 1;                                   // the first two ids of every vocabulary
  S2S.EOS = EOS; S2S.UNK = UNK;

  // ---------- vocabulary ----------
  S2S.Vocab = function (words) {
    this.words = ['<EOS>', 'UNK'].concat(words); this.index = {};
    const self = this; this.words.forEach(function (w, i) { self.index[w] = i; });
    this.size = this.words.length;
  };
  S2S.Vocab.prototype.encode = function (s) { const self = this; return (Array.isArray(s) ? s : s.trim().split(/\s+/)).map(function (w) { const i = self.index[w]; return i == null ? UNK : i; }); };
  S2S.Vocab.prototype.decode = function (ids) { const self = this; return ids.filter(function (i) { return i !== EOS; }).map(function (i) { return self.words[i]; }); };

  // ---------- the model ----------
  // o: {Vs, Vt, E, H, L, cell:'lstm'|'rnn'|'tanh', seed, init, reverse, peep:false}
  // 'rnn' is the paper's equation with the sigmoid; 'tanh' swaps in tanh.
  S2S.Model = function (o) {
    const m = this; o = Object.assign({ E: 16, H: 32, L: 1, cell: 'lstm', seed: 1, init: 0.08, reverse: true }, o);
    m.o = o; m.lstm = o.cell === 'lstm';
    const G = m.lstm ? 4 : 1; let n = 0;
    const take = function (k) { const a = n; n += k; return a; };
    m.oEs = take(o.Vs * o.E); m.oEt = take(o.Vt * o.E);
    m.enc = []; m.dec = [];
    for (let l = 0; l < o.L; l++) { const X = l ? o.H : o.E, w = G * o.H * (X + o.H + 1); m.enc.push({ o: take(w), X: X }); m.dec.push({ o: take(w), X: X }); }
    m.oW = take(o.Vt * (o.H + 1));
    m.n = n; m.p = new Float64Array(n); m.g = new Float64Array(n);
    const r = ML.rng(o.seed * 7919 + 13);
    for (let i = 0; i < n; i++) m.p[i] = r.uniform(-o.init, o.init);
    m.rng = r;
  };
  const MP = S2S.Model.prototype;
  S2S.countParams = function (o) {   // formula used by the parameter calculator and checked against m.n
    const G = o.cell === 'lstm' || !o.cell ? 4 : 1; let rec = 0, bias = 0;
    for (let l = 0; l < o.L; l++) { const X = l ? o.H : o.E; rec += G * o.H * (X + o.H); bias += G * o.H; }
    return { embS: o.Vs * o.E, embT: o.Vt * o.E, enc: rec, dec: rec, biases: 2 * bias, soft: o.Vt * o.H, softBias: o.Vt };
  };
  MP.clone = function () { const c = Object.create(MP); Object.assign(c, this); c.p = Float64Array.from(this.p); c.g = new Float64Array(this.n); return c; };
  MP.zeroState = function () { const L = this.o.L, H = this.o.H, s = []; for (let l = 0; l < L; l++) s.push({ h: new Float64Array(H), c: new Float64Array(H) }); return s; };

  // one layer, one time step. Returns a cache with everything the backward pass (and the LSTM stepper widget) needs.
  function stepLayer(m, lay, x, prev) {
    const p = m.p, H = m.o.H, X = lay.X, Z = X + H + 1;
    if (m.lstm) {
      const z = new Float64Array(Z); z.set(x, 0); z.set(prev.h, X); z[Z - 1] = 1;
      const a = new Float64Array(4 * H), h = new Float64Array(H), c = new Float64Array(H), tc = new Float64Array(H);
      let k = lay.o;
      for (let r = 0; r < 4 * H; r++) { let s = 0; for (let j = 0; j < Z; j++) s += p[k + j] * z[j]; k += Z; a[r] = s; }
      for (let j = 0; j < H; j++) {
        const i = 1 / (1 + Math.exp(-a[j])), g = Math.tanh(a[H + j]), f = 1 / (1 + Math.exp(-a[2 * H + j])), o = 1 / (1 + Math.exp(-a[3 * H + j]));
        a[j] = i; a[H + j] = g; a[2 * H + j] = f; a[3 * H + j] = o;
        c[j] = f * prev.c[j] + i * g; tc[j] = Math.tanh(c[j]); h[j] = o * tc[j];
      }
      return { z: z, a: a, h: h, c: c, tc: tc, pc: prev.c };
    }
    const z = new Float64Array(Z); z.set(x, 0); z.set(prev.h, X); z[Z - 1] = 1;
    const h = new Float64Array(H); let k = lay.o; const sig = m.o.cell === 'rnn';
    for (let r = 0; r < H; r++) { let s = 0; for (let j = 0; j < Z; j++) s += p[k + j] * z[j]; k += Z; h[r] = sig ? 1 / (1 + Math.exp(-s)) : Math.tanh(s); }
    return { z: z, h: h, c: prev.c };
  }
  // backward through one layer step: dh, dc are gradients at this step's output; returns {dx, dh, dc} for the inputs.
  function backLayer(m, lay, q, dh, dc) {
    const p = m.p, g = m.g, H = m.o.H, X = lay.X, Z = X + H + 1, dz = new Float64Array(Z), z = q.z;
    let k = lay.o; const pdc = new Float64Array(H);
    if (m.lstm) {
      const da = new Float64Array(4 * H), a = q.a;
      for (let j = 0; j < H; j++) {
        const i = a[j], gg = a[H + j], f = a[2 * H + j], o = a[3 * H + j], t = q.tc[j];
        da[3 * H + j] = dh[j] * t * o * (1 - o);
        const e = dc[j] + dh[j] * o * (1 - t * t);
        da[j] = e * gg * i * (1 - i); da[H + j] = e * i * (1 - gg * gg); da[2 * H + j] = e * q.pc[j] * f * (1 - f);
        pdc[j] = e * f;
      }
      for (let r = 0; r < 4 * H; r++) { const d = da[r]; if (d !== 0) for (let j = 0; j < Z; j++) { g[k + j] += d * z[j]; dz[j] += d * p[k + j]; } k += Z; }
    } else {
      const sig = m.o.cell === 'rnn';
      for (let r = 0; r < H; r++) { const h = q.h[r], d = dh[r] * (sig ? h * (1 - h) : 1 - h * h); for (let j = 0; j < Z; j++) { g[k + j] += d * z[j]; dz[j] += d * p[k + j]; } k += Z; }
    }
    return { dx: dz.subarray(0, X), dh: dz.slice(X, X + H), dc: pdc };
  }
  function stepStack(m, layers, x, st, caches) {
    const ns = [];
    for (let l = 0; l < layers.length; l++) { const q = stepLayer(m, layers[l], x, st[l]); if (caches) caches.push(q); ns.push({ h: q.h, c: q.c }); x = q.h; }
    return ns;
  }
  MP.embS = function (id) { return this.p.subarray(this.oEs + id * this.o.E, this.oEs + (id + 1) * this.o.E); };
  MP.embT = function (id) { return this.p.subarray(this.oEt + id * this.o.E, this.oEt + (id + 1) * this.o.E); };
  // the order in which the encoder reads the source: reversed unless o.reverse is false
  MP.order = function (src) { return this.o.reverse ? src.slice().reverse() : src.slice(); };
  // encode: returns {states:[stack after each word], caches, final}
  MP.encode = function (src, keep) {
    let st = this.zeroState(); const ids = this.order(src), caches = [], states = [st];
    for (let t = 0; t < ids.length; t++) { const row = []; st = stepStack(this, this.enc, this.embS(ids[t]), st, keep ? row : null); if (keep) { caches.push(row); states.push(st); } }
    return { ids: ids, final: st, caches: caches, states: states };
  };
  MP.logits = function (h) {
    const V = this.o.Vt, H = this.o.H, p = this.p, out = new Float64Array(V); let k = this.oW;
    for (let v = 0; v < V; v++) { let s = p[k + H]; for (let j = 0; j < H; j++) s += p[k + j] * h[j]; out[v] = s; k += H + 1; }
    return out;
  };
  function softmax(x) { let mx = -Infinity; for (let i = 0; i < x.length; i++) if (x[i] > mx) mx = x[i]; let z = 0; const o = new Float64Array(x.length); for (let i = 0; i < x.length; i++) { o[i] = Math.exp(x[i] - mx); z += o[i]; } for (let i = 0; i < x.length; i++) o[i] /= z; return o; }
  S2S.softmax = softmax;
  // one decoder step from a stack state: feed word `id`, get {state, probs}
  MP.decStep = function (id, st, keep) { const row = keep ? [] : null, ns = stepStack(this, this.dec, this.embT(id), st, row), pr = softmax(this.logits(ns[ns.length - 1].h)); return { state: ns, probs: pr, caches: row }; };
  // teacher forcing: log p(T | S) with per-step probabilities. tgt has no EOS; it is added here (Eq. 1 includes it).
  MP.score = function (src, tgt) {
    let st = this.encode(src).final, lp = 0; const steps = [];
    const out = tgt.concat([EOS]); let prev = EOS;
    for (let t = 0; t < out.length; t++) { const r = this.decStep(prev, st); st = r.state; const q = Math.max(r.probs[out[t]], 1e-300); lp += Math.log(q); steps.push({ id: out[t], p: q, probs: r.probs }); prev = out[t]; }
    return { logp: lp, steps: steps, n: out.length };
  };
  // forward + backward for one pair; adds d(−log p)/dθ · scale into m.g. Returns {loss, n}.
  // opts.trace: also return the gradient of the loss w.r.t. every encoder input embedding (dx per source position).
  MP.accumulate = function (src, tgt, scale, opts) {
    const m = this, L = m.o.L, H = m.o.H, E = m.o.E, V = m.o.Vt, p = m.p, g = m.g;
    scale = scale == null ? 1 : scale; opts = opts || {};
    const enc = m.encode(src, true), T = enc.ids.length, out = tgt.concat([EOS]);
    let st = enc.final, prev = EOS, loss = 0; const dc = [];
    for (let t = 0; t < out.length; t++) {
      const row = []; st = stepStack(m, m.dec, m.embT(prev), st, row);
      const pr = softmax(m.logits(st[L - 1].h)); loss -= Math.log(Math.max(pr[out[t]], 1e-300));
      dc.push({ row: row, pr: pr, inp: prev }); prev = out[t];
    }
    let D = []; for (let l = 0; l < L; l++) D.push({ dh: new Float64Array(H), dc: new Float64Array(H) });
    const only = opts.onlyStep;                             // backpropagate the loss of one output position only
    for (let t = out.length - 1; t >= 0; t--) {
      const q = dc[t], top = st0(q.row[L - 1]);
      if (only == null || only === t) {
        let k = m.oW; const dtop = D[L - 1].dh;
        for (let v = 0; v < V; v++) { const d = scale * (q.pr[v] - (v === out[t] ? 1 : 0)); for (let j = 0; j < H; j++) { g[k + j] += d * top[j]; dtop[j] += d * p[k + j]; } g[k + H] += d; k += H + 1; }
      }
      let up = null;
      for (let l = L - 1; l >= 0; l--) {
        const dh = D[l].dh; if (up) for (let j = 0; j < H; j++) dh[j] += up[j];
        const r = backLayer(m, m.dec[l], q.row[l], dh, D[l].dc); D[l] = { dh: r.dh, dc: r.dc }; up = r.dx;
      }
      const e = m.oEt + q.inp * E; for (let j = 0; j < E; j++) g[e + j] += up[j];
    }
    const trace = opts.trace ? new Array(T) : null, vgrad = opts.trace ? D.map(function (d) { return { dh: d.dh.slice(), dc: d.dc.slice() }; }) : null;
    for (let t = T - 1; t >= 0; t--) {
      let up = null;
      for (let l = L - 1; l >= 0; l--) {
        const dh = D[l].dh; if (up) for (let j = 0; j < H; j++) dh[j] += up[j];
        const r = backLayer(m, m.enc[l], enc.caches[t][l], dh, D[l].dc); D[l] = { dh: r.dh, dc: r.dc }; up = r.dx;
      }
      const e = m.oEs + enc.ids[t] * E; for (let j = 0; j < E; j++) g[e + j] += up[j];
      if (trace) trace[t] = Float64Array.from(up);
    }
    return { loss: loss, n: out.length, trace: trace, order: enc.ids, vgrad: vgrad };
  };
  function st0(q) { return q.h; }
  MP.zeroGrad = function () { this.g.fill(0); };
  MP.gradNorm = function () { let s = 0; const g = this.g; for (let i = 0; i < g.length; i++) s += g[i] * g[i]; return Math.sqrt(s); };

  // ---------- training: one minibatch, the paper's way (§3.4) ----------
  // o: {lr, clip (0 = off), opt:'sgd'|'adam'}; returns {loss per word, norm, clipped}
  MP.step = function (batch, o) {
    const m = this; m.zeroGrad(); let loss = 0, n = 0;
    batch.forEach(function (b) { const r = m.accumulate(b.s, b.t, 1 / batch.length); loss += r.loss; n += r.n; });
    const s = m.gradNorm(), k = o.clip && s > o.clip ? o.clip / s : 1, p = m.p, g = m.g;
    if (o.opt === 'adam') {
      if (!m.am) { m.am = new Float64Array(m.n); m.av = new Float64Array(m.n); m.at = 0; }
      m.at++; const c1 = 1 - Math.pow(0.9, m.at), c2 = 1 - Math.pow(0.999, m.at);
      for (let i = 0; i < m.n; i++) { const gi = g[i] * k; m.am[i] = 0.9 * m.am[i] + 0.1 * gi; m.av[i] = 0.999 * m.av[i] + 0.001 * gi * gi; p[i] -= o.lr * (m.am[i] / c1) / (Math.sqrt(m.av[i] / c2) + 1e-8); }
    } else for (let i = 0; i < m.n; i++) p[i] -= o.lr * k * g[i];
    return { loss: loss / n, norm: s, clipped: k < 1 };
  };
  MP.perplexity = function (pairs) { let lp = 0, n = 0; const m = this; pairs.forEach(function (b) { const r = m.score(b.s, b.t); lp += r.logp; n += r.n; }); return Math.exp(-lp / n); };

  // ---------- decoding ----------
  // models: one Model or an array (ensemble: probabilities are averaged)
  function asList(x) { return Array.isArray(x) ? x : [x]; }
  S2S.nextProbs = function (models, states, prev) {
    const rs = models.map(function (m, i) { return m.decStep(prev, states[i]); }), V = rs[0].probs.length, p = new Float64Array(V);
    rs.forEach(function (r) { for (let v = 0; v < V; v++) p[v] += r.probs[v] / rs.length; });
    return { probs: p, states: rs.map(function (r) { return r.state; }) };
  };
  // the paper's decoder (§3.2). Returns {best, complete:[{ids, logp}], trace:[per step {expanded, kept, done}]}
  S2S.beam = function (models, src, B, o) {
    models = asList(models); o = o || {}; const maxLen = o.maxLen || src.length * 2 + 10;
    let beam = [{ ids: [], logp: 0, states: models.map(function (m) { return m.encode(src).final; }) }];
    const complete = [], trace = [];
    for (let t = 0; t < maxLen && beam.length; t++) {
      const cand = []; let n = 0;
      beam.forEach(function (b, bi) {
        const r = S2S.nextProbs(models, b.states, b.ids.length ? b.ids[b.ids.length - 1] : EOS);
        n += r.probs.length;
        const top = ML.topk(Array.from(r.probs), Math.min(r.probs.length, B + (o.extra || 0)));
        top.forEach(function (v) { cand.push({ parent: bi, ids: b.ids.concat([v]), p: r.probs[v], logp: b.logp + Math.log(Math.max(r.probs[v], 1e-300)), states: r.states }); });
      });
      cand.sort(function (a, b) { return b.logp - a.logp; });
      const kept = cand.slice(0, B), done = kept.filter(function (c) { return c.ids[c.ids.length - 1] === EOS; });
      done.forEach(function (c) { complete.push({ ids: c.ids.slice(0, -1), logp: c.logp }); });
      if (o.trace) trace.push({ beam: beam, cand: cand, kept: kept, done: done, extended: n });
      beam = kept.filter(function (c) { return c.ids[c.ids.length - 1] !== EOS; });
      if (complete.length) { const bl = Math.max.apply(null, complete.map(function (c) { return c.logp; })); if (!beam.length || beam[0].logp < bl) break; }   // log-probabilities only fall, so nothing left can win
      if (complete.length >= B && !o.all) break;
    }
    if (!complete.length) beam.forEach(function (b) { complete.push({ ids: b.ids, logp: b.logp, cut: true }); });
    complete.sort(function (a, b) { return b.logp - a.logp; });
    return { best: complete[0].ids, logp: complete[0].logp, complete: complete, trace: trace };
  };
  S2S.greedy = function (models, src, o) { return S2S.beam(models, src, 1, o); };

  // ---------- BLEU (Papineni et al. 2002, as multi-bleu.pl computes it: corpus level, up to 4-grams, one reference) ----------
  S2S.ngrams = function (w, n) { const c = new Map(); for (let i = 0; i + n <= w.length; i++) { const k = w.slice(i, i + n).join(' '); c.set(k, (c.get(k) || 0) + 1); } return c; };
  S2S.bleuStats = function (hyp, ref) {
    const r = { match: [0, 0, 0, 0], total: [0, 0, 0, 0], c: hyp.length, r: ref.length };
    for (let n = 1; n <= 4; n++) { const h = S2S.ngrams(hyp, n), f = S2S.ngrams(ref, n); h.forEach(function (k, g) { r.total[n - 1] += k; r.match[n - 1] += Math.min(k, f.get(g) || 0); }); }
    return r;
  };
  S2S.bleu = function (pairs) {        // pairs: [{hyp:[words], ref:[words]}]
    const s = { match: [0, 0, 0, 0], total: [0, 0, 0, 0], c: 0, r: 0 };
    pairs.forEach(function (q) { const b = S2S.bleuStats(q.hyp, q.ref); for (let n = 0; n < 4; n++) { s.match[n] += b.match[n]; s.total[n] += b.total[n]; } s.c += b.c; s.r += b.r; });
    s.p = s.match.map(function (x, i) { return s.total[i] ? x / s.total[i] : 0; });
    s.bp = s.c >= s.r || !s.c ? (s.c ? 1 : 0) : Math.exp(1 - s.r / s.c);
    s.bleu = s.p.every(function (x) { return x > 0; }) ? 100 * s.bp * Math.exp(s.p.reduce(function (a, x) { return a + Math.log(x) / 4; }, 0)) : 0;
    return s;
  };

  // ---------- task 1: the word-for-word "dictionary" language (monotone; used for the reversal experiments) ----------
  // source word i ↔ target word i; a target depends only on its own source word, so every dependency is a pure time lag.
  S2S.dictTask = function (o) {
    o = Object.assign({ words: 10, min: 4, max: 8, train: 2000, test: 200, seed: 5 }, o || {});
    const r = ML.rng(o.seed), L = 'abcdefghijklmnopqrstuvwxyz'.split(''), U = 'αβγδεζηθικλμνξοπρστυφχψω'.split('');
    const src = new S2S.Vocab(L.slice(0, o.words)), tgt = new S2S.Vocab(U.slice(0, o.words));
    const make = function (n, a, b) { return Array.from({ length: n }, function () { const k = a + r.int(b - a + 1), s = Array.from({ length: k }, function () { return 2 + r.int(o.words); }); return { s: s, t: s.slice() }; }); };
    return { src: src, tgt: tgt, train: make(o.train, o.min, o.max), test: make(o.test, o.min, o.max), make: make };
  };

  // ---------- task 2: "Petit monde", a small English→French world ----------
  S2S.petit = function () {
    if (S2S._petit) return S2S._petit;
    const people = [['John', 'Jean', 'm', 1], ['Mary', 'Marie', 'f', 1]];
    const nouns = [['boy', 'garçon', 'm'], ['girl', 'fille', 'f'], ['cat', 'chat', 'm'], ['dog', 'chien', 'm']];
    const adj = { small: { m: 'petit', f: 'petite', before: true }, happy: { m: 'heureux', f: 'heureuse' } };
    const verbs = [['admires', 'admired', 'admire', 'admiré', 'admirée'], ['respects', 'respected', 'respecte', 'respecté', 'respectée'], ['sees', 'seen', 'voit', 'vu', 'vue'], ['is in love with', null, 'est amoureux de', null, null]];
    const base = { admires: 'admire', respects: 'respect', sees: 'see' };
    const places = [['in the garden', 'dans le jardin'], ['in the house', 'dans la maison']];
    const NP = [];
    people.forEach(function (p) { NP.push({ en: p[0], fr: p[1], g: p[2], k: p[0] }); });
    nouns.forEach(function (n) {
      const art = n[2] === 'm' ? 'le' : 'la';
      NP.push({ en: 'the ' + n[0], fr: art + ' ' + n[1], g: n[2], k: n[0] });
      Object.keys(adj).forEach(function (a) { const A = adj[a], f = A[n[2]]; NP.push({ en: 'the ' + a + ' ' + n[0], fr: A.before ? art + ' ' + f + ' ' + n[1] : art + ' ' + n[1] + ' ' + f, g: n[2], k: n[0] }); });
    });
    const rows = [];                                       // {en, fr (meaning), pas (form-preserving), kind, key}
    NP.forEach(function (a) { NP.forEach(function (b) {
      if (a.k === b.k) return;
      verbs.forEach(function (v) {
        [null].concat(places).forEach(function (pl) {
          const love = !v[1];
          const frf = love ? (a.fr + ' ' + (a.g === 'f' ? 'est amoureuse' : 'est amoureux') + ' ' + (b.fr.indexOf('le ') === 0 ? 'du ' + b.fr.slice(3) : 'de ' + b.fr)) : a.fr + ' ' + v[2] + ' ' + b.fr;
          const tail = pl ? ' ' + pl[1] : '', key = a.en + '|' + v[2] + '|' + b.en + '|' + (pl ? pl[0] : '');
          rows.push({ en: a.en + ' ' + v[0] + ' ' + b.en + (pl ? ' ' + pl[0] : ''), fr: frf + tail, form: 'active', key: key });
          if (pl) rows.push({ en: pl[0] + ' , ' + a.en + ' ' + v[0] + ' ' + b.en, fr: frf + tail, form: 'front', key: key });
          if (!love) rows.push({ en: b.en + ' is ' + v[1] + ' by ' + a.en + (pl ? ' ' + pl[0] : ''), fr: frf + tail, frp: b.fr + ' est ' + (b.g === 'f' ? v[4] : v[3]) + ' par ' + a.fr + tail, form: 'passive', key: key });
          if (!love && !pl) rows.push({ en: a.en + ' does not ' + base[v[0]] + ' ' + b.en, fr: a.fr + (/^[aeiou]/.test(v[2]) ? " n' " : ' ne ') + v[2] + ' pas ' + b.fr, form: 'neg', key: key + 'n' });
        });
      });
    }); });
    // "I gave her a card in the garden" — the sentences of the paper's Fig. 2 (right)
    const pro = [['I', 'me', 'je', "m'", 'ai'], ['she', 'her', 'elle', 'lui', 'a'], ['he', 'him', 'il', 'lui', 'a']], obj = [['a card', 'une carte'], ['a book', 'un livre'], ['a flower', 'une fleur']];
    pro.forEach(function (a) { pro.forEach(function (b) { if (a === b || (a[0] !== 'I' && b[0] !== 'I')) return;
      obj.forEach(function (ob) { [null].concat(places).forEach(function (pl) {
        const tail = pl ? ' ' + pl[1] : '', fr = a[2] + ' ' + (b[0] === 'I' ? "m'" : 'lui') + ' ' + a[4] + ' donné ' + ob[1] + tail, key = a[0] + '|give|' + b[0] + '|' + ob[0] + '|' + (pl ? pl[0] : '');
        rows.push({ en: a[0] + ' gave ' + b[1] + ' ' + ob[0] + (pl ? ' ' + pl[0] : ''), fr: fr, form: 'active', key: key });
        if (pl) rows.push({ en: pl[0] + ' , ' + a[0] + ' gave ' + b[1] + ' ' + ob[0], fr: fr, form: 'front', key: key });
        rows.push({ en: b[0] + ' was given ' + ob[0] + ' by ' + a[1] + (pl ? ' ' + pl[0] : ''), fr: fr, form: 'passive', key: key });
      }); });
    }); });
    const fig2a = ['Mary admires John', 'Mary is in love with John', 'Mary respects John', 'John admires Mary', 'John is in love with Mary', 'John respects Mary'];
    const fig2b = ['I was given a card by her in the garden', 'in the garden , she gave me a card', 'she gave me a card in the garden', 'she was given a card by me in the garden', 'in the garden , I gave her a card', 'I gave her a card in the garden'];
    const hold = new Set(fig2a.concat(fig2b));
    const vs = new Set(), vt = new Set(); rows.forEach(function (q) { q.en.split(' ').forEach(function (w) { vs.add(w); }); (q.fr + ' ' + (q.frp || '')).trim().split(/\s+/).forEach(function (w) { vt.add(w); }); });
    const src = new S2S.Vocab(Array.from(vs).sort()), tgt = new S2S.Vocab(Array.from(vt).sort());
    rows.forEach(function (q) { q.s = src.encode(q.en); q.t = tgt.encode(q.fr); });
    const r = ML.rng(42), give = rows.filter(function (q) { return q.key.indexOf('|give|') > 0 && !hold.has(q.en); }), figs = rows.filter(function (q) { return hold.has(q.en); });
    const rest = r.shuffle(rows.filter(function (q) { return q.key.indexOf('|give|') < 0 && !hold.has(q.en); }));
    const test = rest.slice(0, 200), train = rest.slice(200);
    return (S2S._petit = { src: src, tgt: tgt, rows: rows, test: test, train: train, give: give, figs: figs, fig2a: fig2a, fig2b: fig2b });
  };

  // ---------- weights on disk: 16-bit fixed point, base64 (the pretrained toy translators) ----------
  S2S.pack = function (p) { let mx = 0; for (let i = 0; i < p.length; i++) mx = Math.max(mx, Math.abs(p[i])); const a = new Int16Array(p.length); for (let i = 0; i < p.length; i++) a[i] = Math.round(p[i] / mx * 32767); const b = new Uint8Array(a.buffer); let s = ''; for (let i = 0; i < b.length; i++) s += String.fromCharCode(b[i]); return { mx: mx, d: btoa(s) }; };
  S2S.unpack = function (m, q) { const s = atob(q.d), b = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) b[i] = s.charCodeAt(i); const a = new Int16Array(b.buffer); for (let i = 0; i < a.length; i++) m.p[i] = a[i] / 32767 * q.mx; return m; };
  S2S.pretrained = function (name) {
    S2S._pre = S2S._pre || {}; if (S2S._pre[name]) return S2S._pre[name];
    const q = window.S2S_WEIGHTS[name]; return (S2S._pre[name] = S2S.unpack(new S2S.Model(q.o), q.w));
  };
})();
