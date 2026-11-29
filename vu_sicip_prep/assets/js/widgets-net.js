/* Shared helpers (question bank, seeded shuffle, MCQ) and Part I widgets. */
(function () {
  'use strict';
  const Book = window.Book, W = Book.widgets, el = Book.el, S = Book.svg;

  // ---------------------------------------------------------------- shared: the question bank
  // Every chapter quiz is JSON inside .quiz > script. The bank collects them with their chapter.
  Book.bank = function () {
    if (Book._bank) return Book._bank;
    const out = [];
    let n = 0;
    document.querySelectorAll('section.chapter').forEach(function (ch) {
      if (!ch.hasAttribute('data-nonum')) n++;
      ch.querySelectorAll('.quiz script[type="application/json"]').forEach(function (s) {
        let items = [];
        try { items = JSON.parse(s.textContent); } catch (e) { /* skip */ }
        items.forEach(function (it, i) {
          out.push(Object.assign({ ch: ch.id, chTitle: ch.getAttribute('data-title'), chNum: n, id: ch.id + ':' + i }, it));
        });
      });
    });
    Book._bank = out;
    return out;
  };
  // seeded random (mulberry32) so print output is reproducible
  Book.rng = function (seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0; a = a + 0x6D2B79F5 | 0;
      let t = Math.imul(a ^ a >>> 15, 1 | a);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
  };
  Book.shuffle = function (arr, rnd) {
    const a = arr.slice(); rnd = rnd || Math.random;
    for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); const t = a[i]; a[i] = a[j]; a[j] = t; }
    return a;
  };
  // render one MCQ inside host; onAnswer(correct)
  Book.mcq = function (host, it, onAnswer) {
    el('div', { class: 'q', html: it.q }, host);
    const opts = el('div', { class: 'opts' }, host);
    const fb = el('div', { class: 'fb' }, host);
    let done = false;
    it.o.forEach(function (o, i) {
      const b = el('button', { class: 'opt', html: o }, opts);
      b.addEventListener('click', function () {
        if (done) return; done = true;
        if (i === it.a) { b.classList.add('right'); fb.innerHTML = '✅ ' + (it.e || 'Correct!'); }
        else { b.classList.add('wrong'); opts.children[it.a].classList.add('right'); fb.innerHTML = '❌ ' + (it.e || ''); }
        Book.tex(fb);
        if (onAnswer) onAnswer(i === it.a);
      });
    });
    Book.tex(host);
  };

  // ---------------------------------------------------------------- hero: 5 random questions
  W.heroDemo = function (host) {
    Book.head(host, 'Five-question warm-up', 'Random questions from across the book. How many can you get before reading anything?');
    const box = el('div', { class: 'quiz hero-quiz' }, host);
    const status = el('div', { class: 'note' }, host);
    const again = Book.button(host, 'New set of 5', function () { start(); });
    let score, k, qs;
    function start() {
      qs = Book.shuffle(Book.bank()).slice(0, 5); score = 0; k = 0; show();
    }
    function show() {
      box.innerHTML = '';
      if (k >= qs.length) {
        box.innerHTML = '<div class="q">You scored ' + score + ' / 5.</div><div class="fb">' +
          (score >= 4 ? 'Strong start. Use the mock test to find weak topics.' : 'Normal before studying. Start with Chapter 1, or jump to whichever topic the questions came from.') + '</div>';
        return;
      }
      el('div', { class: 'qh', text: 'Question ' + (k + 1) + ' of 5 · from “' + qs[k].chTitle + '”' }, box);
      Book.mcq(box, qs[k], function (ok) {
        if (ok) score++;
        const nx = Book.button(box, k < 4 ? 'Next →' : 'See score', function () { k++; show(); }, 'primary');
        nx.style.marginTop = '8px';
      });
      status.textContent = 'Score so far: ' + score;
    }
    again.style.marginTop = '8px';
    start();
  };

  // ---------------------------------------------------------------- encapsulation
  W.encapDemo = function (host) {
    Book.head(host, 'Encapsulation, one layer at a time', 'Step down the sender’s stack (each layer adds a header) and up the receiver’s (each removes one).');
    const layers = [
      { n: 'Application', h: 'HTTP data', pdu: 'Data', cls: 'l7' },
      { n: 'Transport', h: 'TCP hdr (ports 49152 → 80)', pdu: 'Segment', cls: 'l4' },
      { n: 'Network', h: 'IP hdr (192.168.1.10 → 93.184.216.34)', pdu: 'Packet', cls: 'l3' },
      { n: 'Data link', h: 'Eth hdr (MACs) … FCS', pdu: 'Frame', cls: 'l2' },
      { n: 'Physical', h: '0101 1100 …', pdu: 'Bits', cls: 'l1' }
    ];
    let k = 0;
    const c = el('div', { class: 'controls' }, host);
    Book.button(c, '◀ Up (decapsulate)', function () { k = Math.max(0, k - 1); draw(); });
    Book.button(c, 'Down (encapsulate) ▶', function () { k = Math.min(4, k + 1); draw(); }, 'primary');
    const box = el('div', { class: 'encap' }, host), out = el('div', { class: 'note' }, host);
    function draw() {
      box.innerHTML = '';
      layers.forEach(function (L, i) {
        const row = el('div', { class: 'erow' + (i === k ? ' cur' : '') + (i > k ? ' dim' : '') }, box);
        el('span', { class: 'lab', text: L.n }, row);
        const pk = el('span', { class: 'pk' }, row);
        if (i === 4) { el('span', { class: 'seg l1', text: '01011100 10110001 …' }, pk); return; }
        for (let j = i; j >= 1; j--) if (j < 4) el('span', { class: 'seg ' + layers[j].cls, text: layers[j].h.split(' (')[0] }, pk);
        if (i === 3) { pk.innerHTML = ''; el('span', { class: 'seg l2', text: 'Eth hdr' }, pk); el('span', { class: 'seg l3', text: 'IP hdr' }, pk); el('span', { class: 'seg l4', text: 'TCP hdr' }, pk); el('span', { class: 'seg l7', text: 'data' }, pk); el('span', { class: 'seg l2', text: 'FCS' }, pk); return; }
        el('span', { class: 'seg l7', text: 'data' }, pk);
        el('span', { class: 'pdu', text: L.pdu }, row);
      });
      out.innerHTML = 'Now at the <b>' + layers[k].n + '</b> layer: the unit is a <b>' + layers[k].pdu + '</b>. ' +
        ['The application produces the message.', 'TCP adds source and destination <b>ports</b> (process-to-process).', 'IP adds source and destination <b>IP addresses</b> (host-to-host).', 'Ethernet adds <b>MAC addresses</b> in a header and a CRC-32 <b>FCS</b> trailer (hop-to-hop).', 'The NIC turns the frame into a <b>signal</b> on the medium.'][k];
    }
    draw();
  };

  // ---------------------------------------------------------------- which layer?
  W.layerQuiz = function (host) {
    Book.head(host, 'Which layer?', 'Click the OSI layer for each item. 20 items, shuffled.');
    const items = [['Router', 3], ['Switch', 2], ['Hub', 1], ['Repeater', 1], ['Bridge', 2], ['IP address', 3], ['MAC address', 2], ['Port number', 4], ['TCP', 4], ['UDP', 4], ['HTTP', 7], ['DNS', 7], ['Encryption / compression', 6], ['Dialog control', 5], ['Framing', 2], ['Routing', 3], ['Line coding', 1], ['ICMP', 3], ['Segment', 4], ['Packet', 3], ['Frame', 2], ['FTP', 7], ['JPEG / ASCII translation', 6], ['NIC cable connector', 1]];
    const names = ['', 'Physical', 'Data link', 'Network', 'Transport', 'Session', 'Presentation', 'Application'];
    let list, k, score;
    const card = el('div', { class: 'big-item' }, host);
    const btns = el('div', { class: 'controls' }, host);
    const out = el('div', { class: 'note' }, host);
    for (let L = 7; L >= 1; L--) (function (L) { Book.button(btns, L + ' ' + names[L], function () { answer(L); }); })(L);
    Book.button(host, 'Restart', start);
    function start() { list = Book.shuffle(items).slice(0, 20); k = 0; score = 0; show(); }
    function show() { card.textContent = k < list.length ? list[k][0] : 'Done: ' + score + ' / ' + list.length; }
    function answer(L) {
      if (k >= list.length) return;
      const ok = L === list[k][1];
      if (ok) score++;
      out.innerHTML = (ok ? '✅ ' : '❌ ') + '<b>' + list[k][0] + '</b> → layer ' + list[k][1] + ' (' + names[list[k][1]] + '). Score ' + score + ' / ' + (k + 1);
      k++; show();
    }
    start();
  };

  // ---------------------------------------------------------------- cables
  W.cableDemo = function (host) {
    Book.head(host, 'Which cable?', 'Choose the two things you are connecting (classic rule, no Auto-MDIX).');
    const dev = ['PC', 'Switch', 'Router', 'Hub', 'Server', 'Router console port'];
    const group = { PC: 'host', Router: 'host', Server: 'host', Switch: 'net', Hub: 'net' };
    let a = 'PC', b = 'Switch';
    const c = el('div', { class: 'controls' }, host);
    Book.select(c, 'From', dev, a, function (v) { a = v; draw(); });
    Book.select(c, 'To', dev, b, function (v) { b = v; draw(); });
    const out = el('div', { class: 'out' }, host);
    function draw() {
      if (a === 'Router console port' || b === 'Router console port') {
        out.textContent = (a === b) ? 'Not a real connection.' : 'Rollover (console) cable: pins 1↔8, 2↔7 … reversed. Used from a PC (serial/USB adapter) to a device console port for first configuration.';
        return;
      }
      const same = group[a] === group[b];
      out.textContent = (same ? 'CROSSOVER cable' : 'STRAIGHT-THROUGH cable') + '\n' +
        a + ' is ' + (group[a] === 'host' ? 'host-like (MDI: sends on 1,2)' : 'network-like (MDI-X: sends on 3,6)') + '; ' +
        b + ' is ' + (group[b] === 'host' ? 'host-like (MDI)' : 'network-like (MDI-X)') + '.\n' +
        (same ? 'Like devices → crossover: one end T568A, other T568B (1↔3, 2↔6).' : 'Unlike devices → straight-through: same standard (T568B) on both ends.');
    }
    draw();
  };

  // ---------------------------------------------------------------- switch learning
  W.switchDemo = function (host) {
    Book.head(host, 'A switch learning MAC addresses', 'Send frames between PCs and watch the MAC table fill and flooding stop.');
    const pcs = [{ n: 'PC-A', mac: 'AA:AA', port: 1 }, { n: 'PC-B', mac: 'BB:BB', port: 2 }, { n: 'PC-C', mac: 'CC:CC', port: 3 }, { n: 'PC-D', mac: 'DD:DD', port: 4 }];
    let src = 0, dst = 1, table = {};
    const c = el('div', { class: 'controls' }, host);
    const opts = pcs.map(function (p, i) { return { value: i, label: p.n }; }).concat([{ value: 9, label: 'broadcast FF:FF' }]);
    Book.select(c, 'From', opts.slice(0, 4), src, function (v) { src = +v; });
    Book.select(c, 'To', opts, dst, function (v) { dst = +v; });
    Book.button(c, 'Send frame', send, 'primary');
    Book.button(c, 'Clear table', function () { table = {}; log.textContent = 'Table cleared.'; render(); });
    const tb = el('div', null, host), log = el('div', { class: 'out' }, host);
    function render() {
      const keys = Object.keys(table);
      tb.innerHTML = '<table><tr><th>MAC address</th><th>Port</th></tr>' + (keys.length ? keys.map(function (k) { return '<tr><td>' + k + '</td><td>Fa0/' + table[k] + '</td></tr>'; }).join('') : '<tr><td colspan="2">(empty)</td></tr>') + '</table>';
    }
    function send() {
      const s = pcs[src];
      if (dst === src) { log.textContent = 'Source and destination are the same PC.'; return; }
      const learned = !table[s.mac];
      table[s.mac] = s.port;
      let msg = (learned ? 'Learned ' + s.mac + ' on Fa0/' + s.port + '. ' : s.mac + ' already known. ');
      if (dst === 9) msg += 'Destination is broadcast → FLOOD out of every port except Fa0/' + s.port + '.';
      else {
        const d = pcs[dst];
        msg += table[d.mac] ? 'Destination ' + d.mac + ' is in the table → FORWARD only out of Fa0/' + table[d.mac] + '.' : 'Destination ' + d.mac + ' unknown → FLOOD out of all ports except Fa0/' + s.port + '.';
      }
      log.textContent = msg; render();
    }
    render(); log.textContent = 'Try: A → B (flood), then B → A (forward, B learned).';
  };
})();
