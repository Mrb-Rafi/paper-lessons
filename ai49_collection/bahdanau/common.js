/* common.js: this book's glue between the toy (ATT, TOY) and the widgets (window.BA).
   - BA.model(name): a stored, trained toy model ('search20', 'search12', 'encdec20', 'encdec12'), from toy-weights.js.
   - BA.fresh(mode, seed): an untrained toy of the same size.
   - BA.trace(model, en, fr): every intermediate value of one sentence pair (encoder states, gates, α, c, deep output), for the widgets.
   - BA.say(model, en, B): translate English words, returning French words and the α rows. */
(function () {
  'use strict';
  const BA = window.BA = {};
  BA.CFG = { m: 16, n: 32, na: 32, l: 16, init: { w: 0.1, a: 0.01 } };
  const cache = {};
  BA.has = function (name) { return !!(window.BA_W && window.BA_W[name]); };
  BA.model = function (name) {
    if (cache[name]) return cache[name];
    const mode = name.indexOf('search') === 0 ? 'search' : 'encdec';
    const m = new ATT.Model(Object.assign({ Vs: TOY.src.size, Vt: TOY.tgt.size, mode: mode, seed: 11 }, BA.CFG));
    if (!BA.has(name)) throw new Error('stored toy model ' + name + ' is missing');
    ATT.unpack(m, window.BA_W[name]); m.stored = name;
    return (cache[name] = m);
  };
  BA.fresh = function (mode, seed, cfg) { return new ATT.Model(Object.assign({ Vs: TOY.src.size, Vt: TOY.tgt.size, mode: mode, seed: seed || 1 }, BA.CFG, cfg || {})); };
  BA.split = function (s) { return String(s).trim().split(/\s+/).filter(Boolean); };
  BA.say = function (m, en, B) { const r = m.translate(TOY.src.enc(en), B || 1, { keep: true }); return { fr: TOY.tgt.dec(r.ids), ids: r.ids, A: r.A, cost: r.cost }; };
  // a full forward trace with teacher forcing on the reference (or given) French
  BA.trace = function (m, en, fr) {
    const p = TOY.fromWords(en, fr), r = m.pair(p.s, p.t, false, 1, true);
    return { en: en, fr: fr.concat(['<end>']), enc: r.enc, steps: r.steps, A: r.A, loss: r.loss };
  };
  // log p(y | x) of a French sentence, word by word
  BA.wordProbs = function (m, en, fr) {
    const p = TOY.fromWords(en, fr), r = m.pair(p.s, p.t, false, 1, true);
    return r.steps.map(function (st, i) { return st.p[p.t[i]]; });
  };
  BA.v = function (node) { return Array.from(node.v || node); };
  // the toy's example sentences used across the book
  BA.EX = {
    area: 'the agreement likes the European economic area .',
    man: 'the man sees the white house .',
    cat: 'the cat sees the dog .',
    short: 'the black cat likes the green tree .',
    long: 'the cat likes the red woman and the red areas want the trees in the black European city .',
    longer: 'the man sees the red car and the women like the economic book and the black dog finds the French school in the city .'
  };
  BA.ref = function (en) { // the toy language's own French for an English toy sentence (by re-parsing NPs); falls back to the model
    return BA.refOf[en] || null;
  };
  BA.refOf = {};
})();
