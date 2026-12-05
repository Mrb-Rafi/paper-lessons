# Bahdanau Attention: Interactive Web Book

Lesson 7 of [Modern AI in 49 Papers](../). It teaches *Neural Machine Translation by Jointly Learning to Align and Translate* (Bahdanau, Cho & Bengio, ICLR 2015), the paper that introduced attention, from absolute zero. It starts with vectors, dot products, matrices, neurons, softmax, word vectors, gradient descent and the probability of a sentence (Eq. 2). Then it builds recurrent networks (Eq. 1), the gated hidden unit with its update and reset gates, and the bidirectional encoder whose annotations attention reads (Eq. 7). It shows the encoder–decoder's fixed-length bottleneck (Eq. 3) on a working toy. From there it rebuilds the paper's model piece by piece: the alignment model, the softmax weights and the context vector (Eqs. 4–6), the decoder's gated unit, the maxout deep output, the whole RNNsearch traced, its cost and size (App. A). It covers the training recipe (WMT'14 data, 30,000-word shortlist, initialisation, Adadelta, clipping, sorted minibatches, beam search; App. B) and every table and figure (Tables 1–3, Figs. 1–3).

## What's inside

- 49 chapters in 6 parts (Foundations; Reading a sentence; The bottleneck; Learning to align and translate; Training and decoding; The evidence), plus an equation cheat sheet, a glossary and sources.
- 79 interactive widgets. Among them:
  - a live-trained toy RNNsearch whose alignment heatmap forms as you watch;
  - steppers for the alignment score, the softmax, the weighted sum and the gated unit;
  - two trained toy translators (with and without attention) that translate whatever you type;
  - "your own Fig. 3" alignment plots, soft vs hard alignment on French articles, and a "break the attention" experiment;
  - an Adadelta vs Adam race, gradient-clipping and beam-search explorers, a BLEU calculator;
  - explorers for Tables 1–2 and Figs. 2–3, each with the toy's own version next to the paper's.
- 117 self-check quiz questions.

## Sources

- Paper: Dzmitry Bahdanau, Kyunghyun Cho, Yoshua Bengio. *Neural Machine Translation by Jointly Learning to Align and Translate*. ICLR 2015. https://arxiv.org/abs/1409.0473. Quoted from arXiv v7 (19 May 2016), including Appendices A–C.
- Code: the authors' [GroundHog](https://github.com/lisa-groundhog/GroundHog/tree/4d2433b6ff03da63f3619ecb3e8c501901779cdb) (Theano, BSD-3-Clause), named in the paper's footnote 4. It is cited at commit 4d2433b with line numbers, mainly `experiments/nmt/encdec.py`, `state.py`, `sample.py` and `groundhog/trainer/SGD_adadelta.py`. Where the code and the paper differ (decoder word indices, the beam search's extra rules), the book says so.
- Figures: all diagrams are original. Fig. 2 is redrawn from values read by eye (marked ≈). Fig. 3 (a) and (d) are drawn as schematics of the brightest cells. Only short fragments of the long-sentence examples are quoted.

This is an independent educational companion, not an official publication of the authors.

## What is exact and what is a toy

- **Exact:** these match the paper's equations, and their gradients are checked against finite differences (relative error ≈ 10⁻⁷):
  - the gated unit and the bidirectional encoder;
  - the additive alignment model, the weights and the context vector;
  - the maxout deep output.

  Adadelta, clipping, the beam search (in GroundHog's style) and corpus BLEU are implemented as described.
- **Toy:** the data and sizes.
  - Data: "Petit monde long", a made-up English–French language with 50 English and 69 French word types and sentences of 5–60 words.
  - Sizes: 16-number word vectors and 32 hidden units. That gives 31,109 parameters for RNNsearch and 19,205 for RNNencdec.
  - Training: the stored toys were trained with Adam and a larger starting scale than the paper's, because Adadelta was far too slow at this size. The book shows that race.
  - Results: the toys reproduce the bottleneck, attention's robustness up to the training length, and learned reordering. One result does not reproduce, and the book says so: toy RNNsearch-12 does not beat toy RNNencdec-20 overall.

## Files

- `index.html`: the book.
- `attn.js`: the model (vector autograd, GRU, bidirectional encoder, additive attention, maxout output), Adadelta, Adam, clipping, beam search and BLEU.
- `toy.js`: the toy English–French language. `common.js`: shared helpers for the widgets.
- `toy-weights.js`, `toy-results.js`: four stored trained toys and their results.
- `ui.js` and `widgets-*.js`: drawing helpers and widgets.
