/* Print mode: open index.html?print to get the PDF layout of the same book.
   - every static widget is started at once (so its default worked example is printed)
   - drill-type widgets are replaced by a pointer to the web book
   - each chapter's quiz becomes numbered MCQs with an answer key at the end of the chapter
   - the mock-test chapter gets a fixed 50-question paper (seeded) with an answer key
   - a printed table of contents is inserted after the cover */
(function () {
  'use strict';
  if (!/[?&]print\b/.test(location.search)) return;
  document.documentElement.classList.add('print');
  const Book = window.Book, el = Book.el;
  const WEB = 'https://mrb-rafi.github.io/paper-lessons/vu_sicip_prep/';
  const interactiveOnly = { heroDemo: 1, layerQuiz: 1, subnetDrill: 1, portDrill: 1, mockExam: 1, iosDemo: 1 };
  const L = 'abcd';

  function printQuiz(items, host, startNo, title) {
    host.innerHTML = '';
    el('div', { class: 'qh', text: title }, host);
    const ol = el('ol', { class: 'pq', start: startNo }, host);
    items.forEach(function (it) {
      const li = el('li', null, ol);
      el('div', { class: 'q', html: it.q }, li);
      const o = el('div', { class: 'po' }, li);
      it.o.forEach(function (x, j) { el('span', { html: '(' + L[j] + ') ' + x }, o); });
    });
  }
  function answerKey(items, host, startNo) {
    const box = el('div', { class: 'akey' }, host);
    el('div', { class: 'qh', text: 'Answer key' }, box);
    const ol = el('ol', { start: startNo }, box);
    items.forEach(function (it) { el('li', { html: '<b>(' + L[it.a] + ')</b> ' + (it.e || '') }, ol); });
  }

  document.addEventListener('DOMContentLoaded', function () {
    const bank = Book.bank(); // read the question bank before the quizzes are rewritten below
    // widgets
    document.querySelectorAll('[data-widget]').forEach(function (w) {
      const name = w.getAttribute('data-widget');
      w._started = true;
      if (interactiveOnly[name]) {
        w.innerHTML = '<div class="wt">Interactive drill</div><div class="wd">This exercise (' + name.replace(/([A-Z])/g, ' $1').toLowerCase() + ') runs in the web book: <a href="' + WEB + '">' + WEB + '</a></div>';
        if (name === 'heroDemo') w.closest('.hero-demo').style.display = 'none';
        return;
      }
      try { Book.widgets[name](w); } catch (e) { w.innerHTML = '<div class="note">(' + name + ')</div>'; }
    });
    // quizzes → MCQs + answer key per chapter
    document.querySelectorAll('section.chapter').forEach(function (ch) {
      const q = ch.querySelector('.quiz');
      if (!q) return;
      let items = [];
      try { items = JSON.parse(q.querySelector('script[type="application/json"]').textContent); } catch (e) { return; }
      printQuiz(items, q, 1, 'Practice MCQs');
      answerKey(items, ch, 1);
    });
    // mock paper
    const mock = document.getElementById('ch-mock');
    if (mock) {
      const rnd = Book.rng(2026);
      const byCh = {};
      Book.shuffle(bank, rnd).forEach(function (x) { (byCh[x.ch] = byCh[x.ch] || []).push(x); });
      const keys = Object.keys(byCh); let paper = [];
      while (paper.length < Math.min(50, bank.length)) keys.forEach(function (k) { if (byCh[k].length && paper.length < 50) paper.push(byCh[k].pop()); });
      paper = Book.shuffle(paper, rnd);
      const intro = el('p', { html: '<b>Mock paper A</b> — 50 questions, 50 minutes. The questions are drawn from the chapter banks (so a few will look familiar); cover the answer key and treat it as a real test. More random papers, with a timer and per-topic score, are in the web book.' }, mock);
      const host = el('div', { class: 'quiz' }, mock);
      printQuiz(paper, host, 1, 'Mock paper A');
      answerKey(paper.map(function (x) { return Object.assign({}, x, { e: (x.e || '') + ' [Ch. ' + x.chNum + ']' }); }), mock, 1);
      void intro;
    }
    // printed table of contents
    const hero = document.getElementById('top');
    const toc = el('div', { class: 'ptoc' });
    el('h2', { text: 'Contents' }, toc);
    const cols = el('div', { class: 'cols' }, toc);
    let n = 0, part = null, ul = null;
    document.querySelectorAll('section.chapter').forEach(function (ch) {
      const p = ch.getAttribute('data-part');
      if (p !== part) { part = p; const grp = el('div', { style: 'break-inside:avoid' }, cols); el('h3', { text: p }, grp); ul = el('ol', { class: 'plain' }, grp); }
      const num = ch.hasAttribute('data-nonum') ? '' : (++n) + '. ';
      el('li', { text: num + ch.getAttribute('data-title') }, ul);
    });
    hero.parentNode.insertBefore(toc, hero.nextSibling);
    const web = el('p', { class: 'meta', html: 'Interactive version with calculators, drills and a timed mock test: <a href="' + WEB + '">' + WEB + '</a>' }, hero);
    void web;
    Book.tex(document.body);
  });
})();
