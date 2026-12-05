/* attn.js: a small, exact RNNsearch (Bahdanau, Cho & Bengio, ICLR 2015) that runs in the browser and in Node (window.ATT).
   Written to be lifted into shared/ later: no DOM, no dependency on the book.

   What is here, with the paper/code places it follows (GroundHog commit 4d2433b, experiments/nmt/encdec.py):
   - Tape: a tiny reverse-mode autograd on vectors (every op stores its own backward step).
   - gru(): the gated hidden unit of App. A.1.1 / A.2.1 (update gate z, reset gate r, candidate h~), with an optional context input C·c.
   - attend(): the alignment model of App. A.1.2, e_j = v_aᵀ tanh(W_a s + U_a h_j), softmax (Eq. 6), weighted sum (Eq. 5). U_a h_j is
     precomputed once per sentence, as the paper suggests (encdec.py L369/L462).
   - Model: bidirectional GRU encoder (Eq. 7), decoder GRU fed c_i, s_0 = tanh(W_s ←h_1), maxout deep output (App. A.2.2).
     mode 'encdec' fixes c_i to →h_Tx (App. A.2.2: "the model becomes RNN Encoder–Decoder if we fix c_i to →h_Tx").
     Word feeding follows the code: the state used for y_i has already read y_{i−1} (encdec.py L1030, L1121–1128).
   - Adadelta (Zeiler 2012; App. B.2: ρ = 0.95, ε = 1e-6), gradient-norm clipping at 1 (App. B.2; SGD_adadelta.py L101–116).
   - Beam search like GroundHog's sample.py (finished hypotheses leave the beam, which shrinks), BLEU-4 (corpus level).
   Biases are kept (the paper omits them "to make the equations less cluttered", App. A.1.1). */
(function (root) {
  'use strict';
  const ATT = root.ATT = {};
  const EOS = 0, UNK = 1;
  ATT.EOS = EOS; ATT.UNK = UNK;

  // ---------- seeded random numbers ----------
  ATT.rng = function (seed) {
    let a = (seed >>> 0) || 1;
    const r = function () { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
    r.int = function (n) { return Math.floor(r() * n); };
    r.normal = function () { let u = 0, v = 0; while (u === 0) u = r(); while (v === 0) v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
    r.pick = function (a) { return a[r.int(a.length)]; };
    r.shuffle = function (a) { for (let i = a.length - 1; i > 0; i--) { const j = r.int(i + 1), t = a[i]; a[i] = a[j]; a[j] = t; } return a; };
    return r;
  };

  // ---------- parameters: one flat array with named blocks ----------
  function Params() { this.blocks = {}; this.list = []; this.n = 0; }
  Params.prototype.add = function (name, rows, cols, init) { const b = { name: name, off: this.n, r: rows, c: cols, init: init }; this.blocks[name] = b; this.list.push(b); this.n += rows * cols; return b; };
  Params.prototype.alloc = function () { this.p = new Float64Array(this.n); this.g = new Float64Array(this.n); };
  ATT.Params = Params;

  // orthogonal n×n matrix (Gram–Schmidt on a Gaussian matrix), as App. B.1 uses for recurrent weights
  ATT.orthogonal = function (n, r) {
    const Q = []; for (let i = 0; i < n; i++) { const v = new Float64Array(n); for (let j = 0; j < n; j++) v[j] = r.normal(); Q.push(v); }
    for (let i = 0; i < n; i++) { const v = Q[i]; for (let k = 0; k < i; k++) { let d = 0; for (let j = 0; j < n; j++) d += v[j] * Q[k][j]; for (let j = 0; j < n; j++) v[j] -= d * Q[k][j]; } let s = 0; for (let j = 0; j < n; j++) s += v[j] * v[j]; s = Math.sqrt(s) || 1; for (let j = 0; j < n; j++) v[j] /= s; }
    return Q;
  };

  // ---------- the tape ----------
  // A node is {v, g}: value and gradient (g is null when not recording). Ops push a closure that adds into the inputs' g.
  function Tape(rec) { this.rec = !!rec; this.ops = []; }
  Tape.prototype.node = function (v) { return { v: v, g: this.rec ? new Float64Array(v.length) : null }; };
  Tape.prototype.backward = function () { for (let i = this.ops.length - 1; i >= 0; i--) this.ops[i](); };
  ATT.Tape = Tape;

  // y = Σ_k W_k x_k + b. terms: [[block, node], ...]; b: block (rows×1) or null.
  ATT.lin = function (T, P, terms, b) {
    const R = terms.length ? terms[0][0].r : b.r, y = new Float64Array(R), p = P.p;
    if (b) for (let i = 0; i < R; i++) y[i] = p[b.off + i];
    for (let k = 0; k < terms.length; k++) {
      const W = terms[k][0], x = terms[k][1].v, C = W.c; let o = W.off;
      for (let i = 0; i < R; i++, o += C) { let s = 0; for (let j = 0; j < C; j++) s += p[o + j] * x[j]; y[i] += s; }
    }
    const out = T.node(y);
    if (T.rec) T.ops.push(function () {
      const dy = out.g, g = P.g;
      if (b) for (let i = 0; i < R; i++) g[b.off + i] += dy[i];
      for (let k = 0; k < terms.length; k++) {
        const W = terms[k][0], xn = terms[k][1], x = xn.v, dx = xn.g, C = W.c; let o = W.off;
        for (let i = 0; i < R; i++, o += C) { const d = dy[i]; if (d === 0) continue; for (let j = 0; j < C; j++) { g[o + j] += d * x[j]; if (dx) dx[j] += d * p[o + j]; } }
      }
    });
    return out;
  };
  // a row of an embedding matrix
  ATT.emb = function (T, P, E, id) {
    const m = E.c, v = new Float64Array(m);
    if (id >= 0) for (let j = 0; j < m; j++) v[j] = P.p[E.off + id * m + j];
    const out = T.node(v);
    if (T.rec && id >= 0) T.ops.push(function () { for (let j = 0; j < m; j++) P.g[E.off + id * m + j] += out.g[j]; });
    return out;
  };
  function unary(T, a, f, df) {
    const n = a.v.length, v = new Float64Array(n); for (let i = 0; i < n; i++) v[i] = f(a.v[i]);
    const out = T.node(v);
    if (T.rec) T.ops.push(function () { if (a.g) for (let i = 0; i < n; i++) a.g[i] += out.g[i] * df(v[i]); });
    return out;
  }
  const sigm = function (x) { return 1 / (1 + Math.exp(-x)); };
  ATT.sigm = sigm;
  ATT.sig = function (T, a) { return unary(T, a, sigm, function (y) { return y * (1 - y); }); };
  ATT.tanh = function (T, a) { return unary(T, a, Math.tanh, function (y) { return 1 - y * y; }); };
  ATT.mul = function (T, a, b) {
    const n = a.v.length, v = new Float64Array(n); for (let i = 0; i < n; i++) v[i] = a.v[i] * b.v[i];
    const out = T.node(v);
    if (T.rec) T.ops.push(function () { for (let i = 0; i < n; i++) { if (a.g) a.g[i] += out.g[i] * b.v[i]; if (b.g) b.g[i] += out.g[i] * a.v[i]; } });
    return out;
  };
  // h' = (1 − z) ∘ h + z ∘ h~   (the GRU's interpolation)
  ATT.mix = function (T, z, h, c) {
    const n = z.v.length, v = new Float64Array(n); for (let i = 0; i < n; i++) v[i] = (1 - z.v[i]) * h.v[i] + z.v[i] * c.v[i];
    const out = T.node(v);
    if (T.rec) T.ops.push(function () { for (let i = 0; i < n; i++) { const d = out.g[i]; z.g[i] += d * (c.v[i] - h.v[i]); if (h.g) h.g[i] += d * (1 - z.v[i]); c.g[i] += d * z.v[i]; } });
    return out;
  };
  ATT.cat = function (T, a, b) {
    const n = a.v.length, m = b.v.length, v = new Float64Array(n + m); v.set(a.v, 0); v.set(b.v, n);
    const out = T.node(v);
    if (T.rec) T.ops.push(function () { for (let i = 0; i < n; i++) if (a.g) a.g[i] += out.g[i]; for (let i = 0; i < m; i++) if (b.g) b.g[i] += out.g[n + i]; });
    return out;
  };
  // maxout over adjacent pairs: t_j = max(t~_{2j−1}, t~_{2j})   (App. A.2.2; encdec.py L541–558)
  ATT.maxout = function (T, a) {
    const l = a.v.length >> 1, v = new Float64Array(l), w = new Int32Array(l);
    for (let j = 0; j < l; j++) { const x = a.v[2 * j], y = a.v[2 * j + 1]; if (x >= y) { v[j] = x; w[j] = 2 * j; } else { v[j] = y; w[j] = 2 * j + 1; } }
    const out = T.node(v);
    if (T.rec) T.ops.push(function () { for (let j = 0; j < l; j++) a.g[w[j]] += out.g[j]; });
    out.win = w; return out;
  };
  ATT.softmax = function (x) { let mx = -Infinity; for (let i = 0; i < x.length; i++) if (x[i] > mx) mx = x[i]; const o = new Float64Array(x.length); let z = 0; for (let i = 0; i < x.length; i++) { o[i] = Math.exp(x[i] - mx); z += o[i]; } for (let i = 0; i < x.length; i++) o[i] /= z; return o; };
  // logits = W_o t + b, p = softmax(logits); returns {p, loss = −log p[target]} (target < 0: no loss, inference only)
  ATT.softmaxOut = function (T, P, Wo, bo, t, target) {
    const z = ATT.lin(T.rec ? new Tape(false) : T, P, [[Wo, t]], bo).v, p = ATT.softmax(z);
    const loss = target >= 0 ? -Math.log(Math.max(p[target], 1e-300)) : 0;
    if (T.rec && target >= 0) T.ops.push(function () {
      const K = p.length, C = Wo.c, g = P.g, pp = P.p;
      for (let k = 0; k < K; k++) { const d = p[k] - (k === target ? 1 : 0); g[bo.off + k] += d; const o = Wo.off + k * C; for (let j = 0; j < C; j++) { g[o + j] += d * t.v[j]; t.g[j] += d * pp[o + j]; } }
    });
    return { p: p, loss: loss };
  };

  // ---------- the alignment model + weighted sum (Eqs. 5–6, App. A.1.2) ----------
  // ws = W_a s_{i−1} (node), uh[j] = U_a h_j (nodes, precomputed), H[j] = annotations (nodes), va = block.
  // Returns {alpha, e, c (node)}.
  ATT.attend = function (T, P, ws, uh, H, va) {
    const Tx = H.length, na = ws.v.length, d = H[0].v.length, pv = P.p, vo = va.off;
    const pre = new Array(Tx), e = new Float64Array(Tx);
    for (let j = 0; j < Tx; j++) {
      const q = new Float64Array(na); let s = 0;
      for (let k = 0; k < na; k++) { q[k] = Math.tanh(ws.v[k] + uh[j].v[k]); s += pv[vo + k] * q[k]; }
      pre[j] = q; e[j] = s;
    }
    const alpha = ATT.softmax(e), cv = new Float64Array(d);
    for (let j = 0; j < Tx; j++) { const a = alpha[j], h = H[j].v; for (let k = 0; k < d; k++) cv[k] += a * h[k]; }
    const c = T.node(cv);
    if (T.rec) T.ops.push(function () {
      const dc = c.g, da = new Float64Array(Tx); let sum = 0;
      for (let j = 0; j < Tx; j++) { const h = H[j].v, hg = H[j].g; let s = 0; for (let k = 0; k < d; k++) { s += dc[k] * h[k]; if (hg) hg[k] += alpha[j] * dc[k]; } da[j] = s; sum += alpha[j] * s; }
      for (let j = 0; j < Tx; j++) {
        const de = alpha[j] * (da[j] - sum), q = pre[j];
        if (de === 0) continue;
        for (let k = 0; k < na; k++) { P.g[vo + k] += de * q[k]; const dp = de * pv[vo + k] * (1 - q[k] * q[k]); ws.g[k] += dp; if (uh[j].g) uh[j].g[k] += dp; }
      }
    });
    return { alpha: alpha, e: e, c: c };
  };

  // ---------- the gated hidden unit (App. A.1.1) ----------
  // G: {W, Wz, Wr (n×m), U, Uz, Ur (n×n), C, Cz, Cr (n×cdim) or null, b, bz, br}
  // Returns {h, z, r, hc} (nodes) so widgets can show the gates.
  ATT.gru = function (T, P, G, x, h, c) {
    const zt = [[G.Wz, x], [G.Uz, h]], rt = [[G.Wr, x], [G.Ur, h]];
    if (c && G.C) { zt.push([G.Cz, c]); rt.push([G.Cr, c]); }
    const z = ATT.sig(T, ATT.lin(T, P, zt, G.bz)), r = ATT.sig(T, ATT.lin(T, P, rt, G.br));
    const ht = [[G.W, x], [G.U, ATT.mul(T, r, h)]]; if (c && G.C) ht.push([G.C, c]);
    const hc = ATT.tanh(T, ATT.lin(T, P, ht, G.b));
    return { h: ATT.mix(T, z, h, hc), z: z, r: r, hc: hc };
  };
  function addGRU(P, pre, n, m, cdim) {
    const G = {};
    ['W', 'Wz', 'Wr'].forEach(function (k) { G[k] = P.add(pre + k, n, m, 'w'); });
    ['U', 'Uz', 'Ur'].forEach(function (k) { G[k] = P.add(pre + k, n, n, 'orth'); });
    if (cdim) ['C', 'Cz', 'Cr'].forEach(function (k) { G[k] = P.add(pre + k, n, cdim, 'w'); });
    ['b', 'bz', 'br'].forEach(function (k) { G[k] = P.add(pre + k, n, 1, 'zero'); });
    return G;
  }
  ATT.addGRU = addGRU;

  // ---------- the model ----------
  // o: {Vs, Vt (vocabulary sizes), m (embedding), n (hidden), na (alignment hidden n′), l (maxout units), mode: 'search'|'encdec', seed,
  //     init: {w: std of ordinary weights, a: std of W_a and U_a}}  (paper App. B.1: 0.01 and 0.001)
  ATT.Model = function (o) {
    o = Object.assign({ m: 16, n: 32, na: 32, l: 16, mode: 'search', seed: 1, init: { w: 0.01, a: 0.001 } }, o);
    this.o = o; const P = this.P = new Params(), n = o.n, m = o.m, search = o.mode === 'search';
    this.cdim = search ? 2 * n : n;
    this.Es = P.add('Es', o.Vs, m, 'w'); this.Et = P.add('Et', o.Vt, m, 'w');
    this.F = addGRU(P, 'f.', n, m, 0);
    if (search) this.B = addGRU(P, 'b.', n, m, 0);
    this.D = addGRU(P, 'd.', n, m, this.cdim);
    this.Ws = P.add('Ws', n, n, 'w'); this.bs = P.add('bs', n, 1, 'zero');
    if (search) { this.Wa = P.add('Wa', o.na, n, 'a'); this.Ua = P.add('Ua', o.na, this.cdim, 'a'); this.va = P.add('va', o.na, 1, 'zero'); }
    this.Uo = P.add('Uo', 2 * o.l, n, 'w'); this.Vo = P.add('Vo', 2 * o.l, m, 'w'); this.Co = P.add('Co', 2 * o.l, this.cdim, 'w'); this.bo = P.add('bo', 2 * o.l, 1, 'zero');
    this.Wo = P.add('Wo', o.Vt, o.l, 'w'); this.bWo = P.add('bWo', o.Vt, 1, 'zero');
    P.alloc(); this.reinit(o.seed);
  };
  const MP = ATT.Model.prototype;
  MP.reinit = function (seed) {
    const P = this.P, r = ATT.rng(seed), o = this.o;
    P.list.forEach(function (b) {
      if (b.init === 'orth') { const Q = ATT.orthogonal(b.r, r); for (let i = 0; i < b.r; i++) for (let j = 0; j < b.c; j++) P.p[b.off + i * b.c + j] = Q[i][j]; }
      else if (b.init === 'w' || b.init === 'a') { const s = b.init === 'a' ? o.init.a : o.init.w; for (let i = 0; i < b.r * b.c; i++) P.p[b.off + i] = s * r.normal(); }
      else for (let i = 0; i < b.r * b.c; i++) P.p[b.off + i] = 0;
    });
    this.seen = 0; this.opt = null;
  };
  MP.count = function () { return this.P.n; };

  // Encoder: returns {fw, bw (arrays of nodes), H (annotations), uh (U_a h_j), s0, gates}
  MP.encode = function (T, src, keep) {
    const P = this.P, n = this.o.n, Tx = src.length, X = src.map(function (id) { return ATT.emb(T, P, this.Es, id); }, this);
    let h = T.node(new Float64Array(n)); const fw = [], fg = keep ? [] : null;
    for (let j = 0; j < Tx; j++) { const s = ATT.gru(T, P, this.F, X[j], h, null); h = s.h; fw.push(h); if (keep) fg.push(s); }
    const out = { X: X, fw: fw, fg: fg };
    if (this.o.mode === 'search') {
      let hb = T.node(new Float64Array(n)); const bw = new Array(Tx), bg = keep ? new Array(Tx) : null;
      for (let j = Tx - 1; j >= 0; j--) { const s = ATT.gru(T, P, this.B, X[j], hb, null); hb = s.h; bw[j] = hb; if (keep) bg[j] = s; }
      out.bw = bw; out.bg = bg;
      out.H = fw.map(function (f, j) { return ATT.cat(T, f, bw[j]); });     // Eq. 7: h_j = [→h_j ; ←h_j]
      out.uh = out.H.map(function (hj) { return ATT.lin(T, P, [[this.Ua, hj]], null); }, this);
      out.s0 = ATT.tanh(T, ATT.lin(T, P, [[this.Ws, bw[0]]], this.bs));   // s_0 = tanh(W_s ←h_1)
    } else {
      out.H = null; out.cfix = fw[Tx - 1];                                   // c = →h_Tx
      out.s0 = ATT.tanh(T, ATT.lin(T, P, [[this.Ws, fw[Tx - 1]]], this.bs));
    }
    return out;
  };
  // One decoder step: given s_{i−1} and y_{i−1}, compute c_i, p(y_i), and (if next ≥ 0) s_i after reading `next`.
  MP.step = function (T, enc, s, prevId, target) {
    const P = this.P;
    let c, att = null;
    if (enc.H) { const ws = ATT.lin(T, P, [[this.Wa, s]], null); att = ATT.attend(T, P, ws, enc.uh, enc.H, this.va); c = att.c; }
    else c = enc.cfix;
    const ey = ATT.emb(T, P, this.Et, prevId);                                // zero vector before the first word
    const tt = ATT.lin(T, P, [[this.Uo, s], [this.Vo, ey], [this.Co, c]], this.bo);   // t~_i = U_o s_{i−1} + V_o E y_{i−1} + C_o c_i
    const t = ATT.maxout(T, tt);
    const out = ATT.softmaxOut(T, P, this.Wo, this.bWo, t, target);
    return { c: c, alpha: att ? att.alpha : null, e: att ? att.e : null, p: out.p, loss: out.loss, t: t, tt: tt };
  };
  // the same step with the attention weights given (hard or edited alignments); no gradients
  MP.stepAlpha = function (enc, s, prevId, alpha) {
    const T = new Tape(false), d = enc.H[0].v.length, cv = new Float64Array(d);
    for (let j = 0; j < enc.H.length; j++) for (let k = 0; k < d; k++) cv[k] += alpha[j] * enc.H[j].v[k];
    const c = T.node(cv), ey = ATT.emb(T, this.P, this.Et, prevId);
    const t = ATT.maxout(T, ATT.lin(T, this.P, [[this.Uo, s], [this.Vo, ey], [this.Co, c]], this.bo));
    return { c: c, p: ATT.softmaxOut(T, this.P, this.Wo, this.bWo, t, -1).p };
  };
  MP.advance = function (T, s, id, c, keep) { const g = ATT.gru(T, this.P, this.D, ATT.emb(T, this.P, this.Et, id), s, c); return keep ? g : g.h; };

  // log-likelihood of one pair; with grad = true, adds d(loss)/dθ × scale into P.g. tgt must end with EOS.
  MP.pair = function (src, tgt, grad, scale, keep) {
    const T = new Tape(grad), enc = this.encode(T, src, keep), Ty = tgt.length;
    let s = enc.s0, prev = -1, loss = 0; const A = keep ? [] : null, steps = keep ? [] : null;
    for (let i = 0; i < Ty; i++) {
      const st = this.step(T, enc, s, prev, tgt[i]); loss += st.loss;
      if (keep) { A.push(st.alpha); st.s = s; steps.push(st); }
      if (i < Ty - 1) { if (keep) { st.next = this.advance(T, s, tgt[i], st.c, true); s = st.next.h; } else s = this.advance(T, s, tgt[i], st.c); prev = tgt[i]; }
    }
    if (grad) {
      // seed: each op that produced a loss pushed its own backward; scale is applied by scaling gradients afterwards via a temporary buffer
      if (scale !== 1) { const g0 = this.P.g.slice(); this.P.g.fill(0); T.backward(); for (let k = 0; k < g0.length; k++) this.P.g[k] = g0[k] + scale * this.P.g[k]; }
      else T.backward();
    }
    return { loss: loss, n: Ty, A: A, enc: keep ? enc : null, steps: steps };
  };
  MP.align = function (src, tgt) { return this.pair(src, tgt, false, 1, true).A; };

  // ---------- training ----------
  // Adadelta (Zeiler 2012), as GroundHog's SGD_adadelta.py: E[g²] ← ρE[g²] + (1−ρ)g²; Δ = −√(E[Δ²]+ε)/√(E[g²]+ε)·g; E[Δ²] ← ρE[Δ²] + (1−ρ)Δ²
  ATT.Adadelta = function (n, rho, eps) { this.rho = rho == null ? 0.95 : rho; this.eps = eps == null ? 1e-6 : eps; this.g2 = new Float64Array(n); this.d2 = new Float64Array(n); };
  ATT.Adadelta.prototype.update = function (p, g) {
    const r = this.rho, e = this.eps, g2 = this.g2, d2 = this.d2;
    for (let k = 0; k < p.length; k++) { g2[k] = r * g2[k] + (1 - r) * g[k] * g[k]; const d = -Math.sqrt(d2[k] + e) / Math.sqrt(g2[k] + e) * g[k]; d2[k] = r * d2[k] + (1 - r) * d * d; p[k] += d; }
  };
  ATT.Adam = function (n, lr) { this.lr = lr || 0.01; this.m = new Float64Array(n); this.v = new Float64Array(n); this.t = 0; };
  ATT.Adam.prototype.update = function (p, g) {
    this.t++; const b1 = 0.9, b2 = 0.999, lr = this.lr * Math.sqrt(1 - Math.pow(b2, this.t)) / (1 - Math.pow(b1, this.t));
    for (let k = 0; k < p.length; k++) { this.m[k] = b1 * this.m[k] + (1 - b1) * g[k]; this.v[k] = b2 * this.v[k] + (1 - b2) * g[k] * g[k]; p[k] -= lr * this.m[k] / (Math.sqrt(this.v[k]) + 1e-8); }
  };
  // rescale g so that its L2 norm is at most c (App. B.2: c = 1). Returns the norm before clipping.
  ATT.clip = function (g, c) { let s = 0; for (let k = 0; k < g.length; k++) s += g[k] * g[k]; s = Math.sqrt(s); if (c > 0 && s > c) { const f = c / s; for (let k = 0; k < g.length; k++) g[k] *= f; } return s; };
  // one minibatch update: mean NLL gradient, clip, optimiser step. o: {opt: 'adadelta'|'adam', clip: 1, lr}
  MP.train = function (batch, o) {
    o = o || {}; const P = this.P;
    if (!this.opt) this.opt = o.opt === 'adam' ? new ATT.Adam(P.n, o.lr) : new ATT.Adadelta(P.n, o.rho, o.eps);
    P.g.fill(0); let loss = 0, words = 0;
    for (let b = 0; b < batch.length; b++) { const r = this.pair(batch[b].s, batch[b].t, true, 1, false); loss += r.loss; words += r.n; }
    for (let k = 0; k < P.n; k++) P.g[k] /= batch.length;
    const norm = ATT.clip(P.g, o.clip == null ? 1 : o.clip);
    this.opt.update(P.p, P.g); this.seen += batch.length;
    return { loss: loss / batch.length, perWord: loss / words, norm: norm };
  };
  MP.nll = function (pairs) { let L = 0, W = 0; for (let i = 0; i < pairs.length; i++) { const r = this.pair(pairs[i].s, pairs[i].t, false, 1, false); L += r.loss; W += r.n; } return { perSent: L / pairs.length, perWord: L / W }; };

  // ---------- decoding ----------
  // Beam search in the style of GroundHog sample.py: B hypotheses; a hypothesis that emits EOS leaves the beam (which shrinks);
  // at most maxLen steps; the finished hypothesis with the lowest cost (−log p) wins. o: {noUnk, maxLen, keep}
  MP.beam = function (src, B, o) {
    o = o || {}; const T = new Tape(false), enc = this.encode(T, src, false), maxLen = o.maxLen || 3 * src.length + 2;
    let beam = [{ ids: [], cost: 0, s: enc.s0, A: [] }]; const fin = [];
    let k = B;
    for (let step = 0; step < maxLen && k > 0 && beam.length; step++) {
      const cand = [];
      for (let b = 0; b < beam.length; b++) {
        const h = beam[b], prev = h.ids.length ? h.ids[h.ids.length - 1] : -1, st = this.step(T, enc, h.s, prev, -1);
        for (let v = 0; v < st.p.length; v++) { if (o.noUnk && v === UNK) continue; cand.push({ b: b, v: v, cost: h.cost - Math.log(Math.max(st.p[v], 1e-300)), st: st }); }
      }
      cand.sort(function (a, b) { return a.cost - b.cost; });
      const next = [];
      for (let q = 0; q < Math.min(k, cand.length); q++) {
        const c = cand[q], h = beam[c.b], A = o.keep ? h.A.concat([c.st.alpha]) : h.A;
        if (c.v === EOS) { fin.push({ ids: h.ids.slice(), cost: c.cost, A: A }); k--; }
        else next.push({ ids: h.ids.concat([c.v]), cost: c.cost, s: this.advance(T, h.s, c.v, c.st.c), A: A });
      }
      beam = next;
    }
    if (!fin.length) beam.forEach(function (h) { fin.push({ ids: h.ids, cost: h.cost, A: h.A, cut: true }); });
    fin.sort(function (a, b) { return a.cost - b.cost; });
    return fin;
  };
  MP.translate = function (src, B, o) { return this.beam(src, B || 1, o)[0]; };

  // ---------- gradient check (finite differences) ----------
  MP.gradCheck = function (src, tgt, nProbe, seed) {
    const P = this.P, r = ATT.rng(seed || 7); P.g.fill(0); this.pair(src, tgt, true, 1, false); const g = P.g.slice();
    let worst = 0;
    for (let q = 0; q < (nProbe || 40); q++) {
      const k = r.int(P.n), old = P.p[k], h = 1e-5;
      P.p[k] = old + h; const a = this.pair(src, tgt, false, 1, false).loss; P.p[k] = old - h; const b = this.pair(src, tgt, false, 1, false).loss; P.p[k] = old;
      const num = (a - b) / (2 * h), rel = Math.abs(num - g[k]) / Math.max(1e-7, Math.abs(num) + Math.abs(g[k]));
      if (Math.abs(num) + Math.abs(g[k]) > 1e-9) worst = Math.max(worst, rel);
    }
    return worst;
  };

  // ---------- BLEU (Papineni et al. 2002; corpus level, n = 1..4, one reference, as multi-bleu.perl) ----------
  ATT.ngrams = function (w, n) { const c = new Map(); for (let i = 0; i + n <= w.length; i++) { const k = w.slice(i, i + n).join(' '); c.set(k, (c.get(k) || 0) + 1); } return c; };
  ATT.bleuStats = function (hyp, ref) {
    const r = { match: [0, 0, 0, 0], total: [0, 0, 0, 0], c: hyp.length, r: ref.length };
    for (let n = 1; n <= 4; n++) { const h = ATT.ngrams(hyp, n), f = ATT.ngrams(ref, n); h.forEach(function (k, g) { r.total[n - 1] += k; r.match[n - 1] += Math.min(k, f.get(g) || 0); }); }
    return r;
  };
  ATT.bleu = function (pairs) {
    const s = { match: [0, 0, 0, 0], total: [0, 0, 0, 0], c: 0, r: 0 };
    pairs.forEach(function (q) { const b = ATT.bleuStats(q.hyp, q.ref); for (let n = 0; n < 4; n++) { s.match[n] += b.match[n]; s.total[n] += b.total[n]; } s.c += b.c; s.r += b.r; });
    s.p = s.match.map(function (x, i) { return s.total[i] ? x / s.total[i] : 0; });
    s.bp = s.c > s.r ? 1 : (s.c ? Math.exp(1 - s.r / s.c) : 0);
    s.bleu = s.p.every(function (x) { return x > 0; }) ? 100 * s.bp * Math.exp(s.p.reduce(function (a, x) { return a + Math.log(x) / 4; }, 0)) : 0;
    return s;
  };

  // ---------- storing trained weights compactly (16-bit, base64) ----------
  ATT.pack = function (p) {
    let mx = 0; for (let i = 0; i < p.length; i++) mx = Math.max(mx, Math.abs(p[i]));
    const a = new Int16Array(p.length); for (let i = 0; i < p.length; i++) a[i] = Math.round(p[i] / mx * 32767);
    const b = new Uint8Array(a.buffer); let s = ''; for (let i = 0; i < b.length; i++) s += String.fromCharCode(b[i]);
    return { mx: mx, d: (typeof btoa === 'function' ? btoa(s) : Buffer.from(s, 'binary').toString('base64')) };
  };
  ATT.unpack = function (model, q) {
    const s = typeof atob === 'function' ? atob(q.d) : Buffer.from(q.d, 'base64').toString('binary');
    const b = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) b[i] = s.charCodeAt(i);
    const a = new Int16Array(b.buffer); for (let i = 0; i < a.length; i++) model.P.p[i] = a[i] / 32767 * q.mx;
    return model;
  };
})(typeof window !== 'undefined' ? window : globalThis);
