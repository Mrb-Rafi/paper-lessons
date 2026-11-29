/* Widgets for Parts III–IV (ports, mock test). */
(function () {
  'use strict';
  const Book = window.Book, W = Book.widgets, el = Book.el, S = Book.svg;

  // ---------------------------------------------------------------- port flashcards
  W.portDrill = function (host) {
    Book.head(host, 'Port number drill', 'Type the port for each service (or the service for each port). 15 cards.');
    const cards = [['FTP data', '20'], ['FTP control', '21'], ['SSH', '22'], ['Telnet', '23'], ['SMTP', '25'], ['DNS', '53'], ['DHCP server', '67'], ['DHCP client', '68'], ['TFTP', '69'], ['HTTP', '80'], ['POP3', '110'], ['NTP', '123'], ['IMAP', '143'], ['SNMP', '161'], ['SNMP trap', '162'], ['BGP', '179'], ['LDAP', '389'], ['HTTPS', '443'], ['Syslog', '514'], ['RDP', '3389'], ['TACACS+', '49']];
    let deck, k, score;
    const card = el('div', { class: 'big-item' }, host);
    const c = el('div', { class: 'controls' }, host);
    const inp = el('input', { type: 'text', style: 'width:10em' }, el('label', { text: 'answer ' }, c));
    Book.button(c, 'Check', check, 'primary');
    Book.button(c, 'Restart', start);
    const out = el('div', { class: 'note' }, host);
    inp.addEventListener('keydown', function (e) { if (e.key === 'Enter') check(); });
    function start() { deck = Book.shuffle(cards).slice(0, 15).map(function (x) { return Math.random() < 0.5 ? { q: x[0] + ' → port?', a: x[1] } : { q: 'Port ' + x[1] + ' → service?', a: x[0] }; }); k = 0; score = 0; show(); out.textContent = ''; }
    function show() { card.textContent = k < deck.length ? deck[k].q : 'Done: ' + score + ' / ' + deck.length; inp.value = ''; }
    function norm(s) { return s.toLowerCase().replace(/[^a-z0-9+]/g, ''); }
    function check() {
      if (k >= deck.length) return;
      const ans = deck[k].a, got = inp.value;
      const ok = norm(got) === norm(ans) || (isNaN(+ans) && norm(ans).indexOf(norm(got)) === 0 && norm(got).length >= 3);
      if (ok) score++;
      out.textContent = (ok ? '✅ ' : '❌ ') + deck[k].q.replace('?', '') + ' ' + ans + ' · score ' + score + ' / ' + (k + 1);
      k++; show();
    }
    start();
  };

  // ---------------------------------------------------------------- mock exam
  W.mockExam = function (host) {
    Book.head(host, 'Mock test', 'Choose the length and start. One minute per question; unanswered questions count as wrong. Optional negative marking.');
    const bank = Book.bank();
    const c = el('div', { class: 'controls' }, host);
    let N = 50, neg = 0;
    Book.select(c, 'questions', [25, 50], N, function (v) { N = +v; });
    Book.select(c, 'negative marking', [{ value: 0, label: 'none' }, { value: 0.25, label: '−0.25 per wrong' }, { value: 0.5, label: '−0.5 per wrong' }], neg, function (v) { neg = +v; });
    const startBtn = Book.button(c, 'Start mock test', start, 'primary');
    const best = Book.store.get('mockbest', null);
    const info = el('div', { class: 'note', text: 'Question bank: ' + bank.length + ' questions from ' + new Set(bank.map(function (q) { return q.ch; })).size + ' chapters.' + (best ? ' Your best so far: ' + best + '%.' : '') }, host);
    const bar = el('div', { class: 'mock-bar' }, host);
    const paper = el('div', { class: 'mock-paper' }, host);
    const result = el('div', null, host);
    let qs, ans, timer, left;
    function start() {
      // stratified: spread questions over chapters
      const byCh = {};
      Book.shuffle(bank).forEach(function (q) { (byCh[q.ch] = byCh[q.ch] || []).push(q); });
      const chs = Book.shuffle(Object.keys(byCh)); qs = [];
      while (qs.length < Math.min(N, bank.length)) chs.forEach(function (k) { if (byCh[k].length && qs.length < N) qs.push(byCh[k].pop()); });
      qs = Book.shuffle(qs);
      ans = qs.map(function () { return -1; });
      paper.innerHTML = ''; result.innerHTML = '';
      qs.forEach(function (q, i) {
        const box = el('div', { class: 'mq' }, paper);
        el('div', { class: 'q', html: (i + 1) + '. ' + q.q }, box);
        const opts = el('div', { class: 'opts' }, box);
        q.o.forEach(function (o, j) {
          const b = el('button', { class: 'opt', html: String.fromCharCode(65 + j) + '. ' + o }, opts);
          b.addEventListener('click', function () {
            if (timer === null) return;
            ans[i] = j; Array.from(opts.children).forEach(function (x, m) { x.classList.toggle('picked', m === j); }); tick(true);
          });
        });
      });
      Book.button(paper, 'Submit answers', finish, 'primary');
      Book.tex(paper);
      left = qs.length * 60; startBtn.disabled = true;
      timer = setInterval(tick, 1000); tick(true);
      paper.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
    function tick(noDec) {
      if (!noDec) left--;
      const done = ans.filter(function (a) { return a >= 0; }).length;
      bar.textContent = '⏱ ' + Math.floor(left / 60) + ':' + String(left % 60).padStart(2, '0') + ' left · answered ' + done + ' / ' + qs.length;
      bar.classList.add('on');
      if (left <= 0) finish();
    }
    function finish() {
      if (timer === null) return;
      clearInterval(timer); timer = null; startBtn.disabled = false; bar.classList.remove('on');
      let right = 0, wrong = 0; const per = {};
      qs.forEach(function (q, i) {
        const p = per[q.ch] = per[q.ch] || { t: q.chTitle, n: q.chNum, r: 0, c: 0 };
        p.c++;
        const box = paper.children[i], opts = box.querySelector('.opts');
        opts.children[q.a].classList.add('right');
        if (ans[i] === q.a) { right++; p.r++; }
        else { if (ans[i] >= 0) { wrong++; opts.children[ans[i]].classList.add('wrong'); } }
        el('div', { class: 'fb', html: (ans[i] === q.a ? '✅ ' : ans[i] < 0 ? '⏭ Not answered. ' : '❌ ') + (q.e || '') + ' <a href="#' + q.ch + '">Chapter ' + q.chNum + '</a>' }, box);
      });
      Book.tex(paper);
      const score = right - neg * wrong, pct = Math.round(100 * score / qs.length);
      const b = Book.store.get('mockbest', null); if (b === null || pct > b) Book.store.set('mockbest', pct);
      const rows = Object.keys(per).map(function (k) { return per[k]; }).sort(function (a, b) { return a.r / a.c - b.r / b.c; })
        .map(function (p) { return '<tr><td>' + p.n + '. ' + p.t + '</td><td>' + p.r + ' / ' + p.c + '</td><td>' + Math.round(100 * p.r / p.c) + '%</td></tr>'; }).join('');
      result.innerHTML = '<div class="mock-score">Score: <b>' + score + ' / ' + qs.length + '</b> (' + pct + '%) · ' + right + ' right, ' + wrong + ' wrong, ' + (qs.length - right - wrong) + ' skipped</div>' +
        '<table><tr><th>Chapter (weakest first)</th><th>Right</th><th>%</th></tr>' + rows + '</table><div class="note">Answers and explanations are shown under each question above.</div>';
      info.textContent = 'Best so far: ' + Book.store.get('mockbest', pct) + '%.';
      result.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  };
})();
