/* toy.js: "Petit monde long", the toy English→French language of this book (window.TOY). A toy, not WMT'14.
   It is built to contain the two phenomena the paper discusses in §5.2.1:
   - adjective–noun reordering: "the European economic area" → "la zone économique européenne" (Fig. 3a): English A1 A2 N becomes N A2 A1;
   - articles that depend on the next word: "the" → le / la / l' / les, decided by the noun's gender, number and first letter (Fig. 3d, "the man" → "l' homme").
   Sentences are clauses "NP verb NP [with/in NP]" joined by "and", ending in ".", so lengths run from 5 to 60 words. */
(function (root) {
  'use strict';
  const TOY = root.TOY = {};
  // noun: [english, english plural, french, french plural, gender, starts with a vowel]
  const NOUNS = [
    ['cat', 'cats', 'chat', 'chats', 'm', 0], ['dog', 'dogs', 'chien', 'chiens', 'm', 0], ['man', 'men', 'homme', 'hommes', 'm', 1],
    ['woman', 'women', 'femme', 'femmes', 'f', 0], ['house', 'houses', 'maison', 'maisons', 'f', 0], ['tree', 'trees', 'arbre', 'arbres', 'm', 1],
    ['car', 'cars', 'voiture', 'voitures', 'f', 0], ['city', 'cities', 'ville', 'villes', 'f', 0], ['area', 'areas', 'zone', 'zones', 'f', 0],
    ['bank', 'banks', 'banque', 'banques', 'f', 0], ['school', 'schools', 'école', 'écoles', 'f', 1], ['plane', 'planes', 'avion', 'avions', 'm', 1],
    ['book', 'books', 'livre', 'livres', 'm', 0], ['agreement', 'agreements', 'accord', 'accords', 'm', 1]
  ];
  // adjective: english → french forms [m, f, m pl, f pl]
  const ADJ = {
    green: ['vert', 'verte', 'verts', 'vertes'], red: ['rouge', 'rouge', 'rouges', 'rouges'], black: ['noir', 'noire', 'noirs', 'noires'],
    white: ['blanc', 'blanche', 'blancs', 'blanches'], European: ['européen', 'européenne', 'européens', 'européennes'],
    economic: ['économique', 'économique', 'économiques', 'économiques'], French: ['français', 'française', 'français', 'françaises']
  };
  // verbs: english [singular, plural] → french [singular, plural]
  const VERBS = [[['sees', 'see'], ['voit', 'voient']], [['likes', 'like'], ['aime', 'aiment']], [['finds', 'find'], ['trouve', 'trouvent']], [['wants', 'want'], ['veut', 'veulent']]];
  const PREPS = [['with', 'avec'], ['in', 'dans']];
  TOY.NOUNS = NOUNS; TOY.ADJ = ADJ; TOY.VERBS = VERBS;

  // the French article for a noun phrase: les (plural), l' (singular, vowel), le / la (singular by gender)
  TOY.article = function (noun, plural) { return plural ? 'les' : noun[5] ? "l'" : noun[4] === 'm' ? 'le' : 'la'; };
  // a noun phrase. adjs: list of English adjectives in English order. Returns {en: [...], fr: [...], links: [[enIndex, frIndex], ...]}
  TOY.np = function (noun, plural, adjs) {
    adjs = adjs || [];
    const en = ['the'].concat(adjs, [plural ? noun[1] : noun[0]]);
    const form = (noun[4] === 'f' ? 1 : 0) + (plural ? 2 : 0);
    const frAdj = adjs.slice().reverse().map(function (a) { return ADJ[a][form]; });   // A1 A2 N → N A2 A1
    const fr = [TOY.article(noun, plural), plural ? noun[3] : noun[2]].concat(frAdj);
    const L = en.length, links = [[0, 0], [L - 1, 0], [L - 1, 1]];                       // the article looks at "the" and at the noun
    adjs.slice().reverse().forEach(function (a, k) { links.push([L - 2 - k, 2 + k]); });
    return { en: en, fr: fr, links: links, plural: plural };
  };
  function npRandom(r) {
    const noun = r.pick(NOUNS), plural = r() < 0.3, k = r() < 0.45 ? 0 : r() < 0.7 ? 1 : 2, keys = Object.keys(ADJ), adjs = [];
    while (adjs.length < k) { const a = r.pick(keys); if (adjs.indexOf(a) < 0) adjs.push(a); }
    return TOY.np(noun, plural, adjs);
  }
  // one clause: NP verb NP [prep NP]
  function clause(r) {
    const a = npRandom(r), v = r.pick(VERBS), b = npRandom(r), en = [], fr = [], links = [];
    const push = function (p) { const e0 = en.length, f0 = fr.length; p.en.forEach(function (w) { en.push(w); }); p.fr.forEach(function (w) { fr.push(w); }); p.links.forEach(function (l) { links.push([e0 + l[0], f0 + l[1]]); }); };
    push(a); links.push([en.length, fr.length]); en.push(v[0][a.plural ? 1 : 0]); fr.push(v[1][a.plural ? 1 : 0]); push(b);
    if (r() < 0.35) { const pp = r.pick(PREPS); links.push([en.length, fr.length]); en.push(pp[0]); fr.push(pp[1]); push(npRandom(r)); }
    return { en: en, fr: fr, links: links };
  }
  // a sentence with roughly `len` English words (clauses joined by "and", then ".")
  TOY.sentence = function (r, len) {
    const en = [], fr = [], links = [];
    do {
      if (en.length) { links.push([en.length, fr.length]); en.push('and'); fr.push('et'); }
      const c = clause(r), e0 = en.length, f0 = fr.length;
      c.en.forEach(function (w) { en.push(w); }); c.fr.forEach(function (w) { fr.push(w); }); c.links.forEach(function (l) { links.push([e0 + l[0], f0 + l[1]]); });
    } while (en.length + 6 < len);
    links.push([en.length, fr.length]); en.push('.'); fr.push('.');
    return { en: en, fr: fr, links: links };
  };

  // the toy language's exact French for any English word list that follows its grammar; {fr, links} or {error}
  TOY.translate = function (en) {
    if (!en.length) return { error: 'type a toy sentence first' };
    const fr = [], links = []; let i = 0;
    const nounOf = function (w) { for (let k = 0; k < NOUNS.length; k++) { if (NOUNS[k][0] === w) return [NOUNS[k], false]; if (NOUNS[k][1] === w) return [NOUNS[k], true]; } return null; };
    const verbOf = function (w) { for (let k = 0; k < VERBS.length; k++) { const q = VERBS[k][0].indexOf(w); if (q >= 0) return [VERBS[k], q]; } return null; };
    while (i < en.length) {
      const w = en[i];
      if (w === 'the') {
        const adjs = []; let j = i + 1;
        while (j < en.length && ADJ[en[j]]) { adjs.push(en[j]); j++; }
        const nn = j < en.length ? nounOf(en[j]) : null;
        if (!nn) return { error: 'after “the” the toy expects adjectives and then a noun (at word ' + (j + 1) + ')' };
        const np = TOY.np(nn[0], nn[1], adjs), f0 = fr.length;
        np.fr.forEach(function (x) { fr.push(x); }); np.links.forEach(function (l) { links.push([i + l[0], f0 + l[1]]); });
        i = j + 1; continue;
      }
      const vb = verbOf(w);
      if (vb) { links.push([i, fr.length]); fr.push(vb[0][1][vb[1]]); i++; continue; }
      const simple = { and: 'et', '.': '.', with: 'avec', in: 'dans' }[w];
      if (simple) { links.push([i, fr.length]); fr.push(simple); i++; continue; }
      return { error: '“' + w + '” is not a word of the toy language' };
    }
    return { fr: fr, links: links };
  };

  // vocabularies: id 0 = <end> (EOS), 1 = [UNK]
  function vocab(words) { const w = ['<end>', '[UNK]'].concat(words), idx = {}; w.forEach(function (x, i) { idx[x] = i; }); return { words: w, idx: idx, size: w.length, enc: function (s) { return s.map(function (x) { return idx[x] == null ? 1 : idx[x]; }); }, dec: function (ids) { return ids.filter(function (i) { return i !== 0; }).map(function (i) { return w[i]; }); } }; }
  const enW = ['the', 'and', '.', 'with', 'in'], frW = ['le', 'la', "l'", 'les', 'et', '.', 'avec', 'dans'];
  NOUNS.forEach(function (n) { enW.push(n[0], n[1]); frW.push(n[2], n[3]); });
  Object.keys(ADJ).forEach(function (a) { enW.push(a); ADJ[a].forEach(function (f) { if (frW.indexOf(f) < 0) frW.push(f); }); });
  VERBS.forEach(function (v) { enW.push(v[0][0], v[0][1]); frW.push(v[1][0], v[1][1]); });
  TOY.src = vocab(enW); TOY.tgt = vocab(frW);

  // a training/test pair with ids (target ends with <end>)
  TOY.pair = function (r, len) { const s = TOY.sentence(r, len); s.s = TOY.src.enc(s.en); s.t = TOY.tgt.enc(s.fr).concat([0]); return s; };
  // a sentence length drawn from [lo, hi] (inclusive), uniformly
  TOY.stream = function (seed, lo, hi) { const r = TOY.rng ? TOY.rng(seed) : root.ATT.rng(seed); return function () { let p; do { p = TOY.pair(r, lo + r.int(hi - lo + 1)); } while (p.en.length > hi); return p; }; };
  // a fixed test set: `per` sentences for each length bucket
  TOY.testSet = function (seed, lens, per) { const r = root.ATT.rng(seed), out = []; lens.forEach(function (L) { let k = 0; while (k < per) { const p = TOY.pair(r, L); if (Math.abs(p.en.length - L) <= 2) { out.push(p); k++; } } }); return out; };
  TOY.fromWords = function (en, fr) { return { en: en, fr: fr, s: TOY.src.enc(en), t: TOY.tgt.enc(fr).concat([0]) }; };
})(typeof window !== 'undefined' ? window : globalThis);
