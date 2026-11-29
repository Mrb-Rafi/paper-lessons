/* Print mode: open index.html?print to get the PDF layout of the same book.
   - only the subnet calculator is printed (as a worked example); other widgets are hidden
   - each chapter's quiz becomes numbered MCQs with an answer key at the end of the chapter
   - the mock-test chapter points to the timed web version
   - a printed table of contents is inserted after the cover */
(function () {
  'use strict';
  if (!/[?&]print\b/.test(location.search)) return;
  document.documentElement.classList.add('print');
  const Book = window.Book, el = Book.el;
  const WEB = 'https://mrb-rafi.github.io/paper-lessons/vu_sicip_prep/';
  const printed = { subnetCalc: 1 }; // the only widget worth printing (a worked subnetting example)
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
      if (!printed[name]) {
        if (name === 'heroDemo') w.closest('.hero-demo').style.display = 'none';
        w.style.display = 'none';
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
    // mock test: the PDF only points to the timed version in the web book (a printed paper would repeat the chapter MCQs)
    const mock = document.getElementById('ch-mock');
    if (mock) el('p', { html: 'The timed mock test (random papers from all chapters, per-topic score) runs in the web book: <a href="' + WEB + '#ch-mock">' + WEB + '#ch-mock</a>. On paper: cover the answer keys and redo each chapter’s MCQs.' }, mock);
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
