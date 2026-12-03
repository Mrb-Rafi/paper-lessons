# Seq2Seq: Interactive Web Book

Lesson 6 of [Modern AI in 49 Papers](../), and the first lesson of Part B. It teaches *Sequence to Sequence Learning with Neural Networks* (Sutskever, Vinyals & Le, NIPS 2014) from absolute zero. It starts with words as vectors, softmax, gradient descent, language models and perplexity, then builds recurrent networks, backpropagation through time and the LSTM gate by gate. From there it rebuilds the paper: the encoder and its vector, the decoder (Eq. 1), the end-of-sentence symbol, the 384 million parameters, the reversed source, the training recipe, clipping, beam search (Eq. 2), ensembles, rescoring, and every table and figure (Tables 1–3, Figs. 1–3).

## What's inside

- 43 chapters in 5 parts (Foundations; Networks with memory; The sequence-to-sequence model; Training and decoding; The evidence), plus an equation cheat sheet, a glossary and sources.
- 87 interactive widgets, among them live training races (forward against reversed source, LSTM against plain RNN, clipped against unclipped), a real LSTM encoder–decoder that translates in the page, beam search drawn step by step, a miniature statistical translator with rescoring, a BLEU calculator, and explorers for Tables 1–3 and Figs. 2–3.
- 116 self-check quiz questions.

## Sources

- Paper: Ilya Sutskever, Oriol Vinyals, Quoc V. Le. *Sequence to Sequence Learning with Neural Networks*. NIPS 2014. https://arxiv.org/abs/1409.3215. Quoted from the proceedings version; differences in arXiv v3 (384M parameters, 8,000-dimensional state) are pointed out.
- Code: the authors released none. The book cites [TensorFlow v0.11.0](https://github.com/tensorflow/tensorflow/blob/v0.11.0/tensorflow/python/ops/seq2seq.py) (Apache-2.0) and its translation example with line numbers, and lists where it differs.
- Figures: all diagrams are original. Figs. 2 and 3 are redrawn from values read by eye (marked ≈); only short fragments of Table 3 are quoted.

This is an independent educational companion, not an official publication of the authors.

## What is exact and what is a toy

- **Exact:** LSTM and RNN equations and gradients (checked against finite differences), Eq. (1), the training recipe, clipping, beam search, BLEU, and the parameter count.
- **Toy:** the data and sizes. "Petit monde", 4,850 made-up English–French training pairs (43 and 47 words), and a word-for-word language; the main translator has 32 cells and 15,584 parameters. Two phenomena do not (fully) reproduce and the book says so: extra layers do not help the toy, and its sentence vectors cluster by meaning only in part.

## Files

- `index.html`: the book.
- `s2s.js`: the model, gradients, beam search, BLEU and toy corpora. `smt.js`: a miniature statistical translator.
- `toy-weights.js`, `toy-results.js`: stored trained toys and results of longer runs.
- `ui.js` and `widgets-*.js`: drawing helpers and widgets.
