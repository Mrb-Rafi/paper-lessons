/* Widgets for Parts I–II (network foundations, data link). Each registers on Book.widgets. */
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

  // ---------------------------------------------------------------- topologies
  W.topologyDemo = function (host) {
    Book.head(host, 'Topologies side by side', 'Pick a topology and the number of devices. Counts are computed live.');
    const c = el('div', { class: 'controls' }, host);
    let topo = 'mesh', n = 5;
    Book.select(c, 'Topology', ['mesh', 'star', 'bus', 'ring'], topo, function (v) { topo = v; draw(); });
    Book.slider(c, 'devices n', 3, 10, 1, n, function (v) { n = v; draw(); });
    const pic = el('div', null, host), out = el('div', { class: 'out' }, host);
    function draw() {
      pic.innerHTML = '';
      const svg = S('svg', { viewBox: '0 0 420 220' }, pic);
      const cx = 210, cy = 110, R = 80;
      const pts = [];
      for (let i = 0; i < n; i++) { const a = -Math.PI / 2 + 2 * Math.PI * i / n; pts.push([cx + R * Math.cos(a) * 1.6, cy + R * Math.sin(a)]); }
      const line = function (a, b) { S('line', { x1: a[0], y1: a[1], x2: b[0], y2: b[1], stroke: 'var(--accent)', 'stroke-width': 2 }, svg); };
      let links, ports;
      if (topo === 'mesh') { for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) line(pts[i], pts[j]); links = n * (n - 1) / 2; ports = (n - 1) + ' per device'; }
      if (topo === 'star') { pts.forEach(function (p) { line(p, [cx, cy]); }); S('rect', { x: cx - 22, y: cy - 14, width: 44, height: 28, rx: 6, fill: 'var(--teal)' }, svg); S('text', { x: cx, y: cy + 4, 'text-anchor': 'middle', 'font-size': 11, fill: '#fff', text: 'switch' }, svg); links = n; ports = '1 per device + ' + n + ' on the switch'; }
      if (topo === 'ring') { for (let i = 0; i < n; i++) line(pts[i], pts[(i + 1) % n]); links = n; ports = '2 per device'; }
      if (topo === 'bus') {
        pts.length = 0; for (let i = 0; i < n; i++) pts.push([40 + i * (340 / (n - 1)), i % 2 ? 160 : 60]);
        S('line', { x1: 20, y1: 110, x2: 400, y2: 110, stroke: 'var(--accent)', 'stroke-width': 5 }, svg);
        pts.forEach(function (p) { line(p, [p[0], 110]); }); links = '1 backbone + ' + n + ' drop lines'; ports = '1 per device (taps)';
      }
      pts.forEach(function (p, i) { S('circle', { cx: p[0], cy: p[1], r: 12, fill: 'var(--panel)', stroke: 'var(--ink-soft)', 'stroke-width': 1.5 }, svg); S('text', { x: p[0], y: p[1] + 4, 'text-anchor': 'middle', 'font-size': 11, class: 'svg-text', text: 'PC' + (i + 1) }, svg); });
      const fail = { mesh: 'one link fails → only that pair loses its direct path; traffic can reroute.', star: 'the central switch fails → the whole network stops; one cable fails → only that PC.', bus: 'the backbone breaks → all communication stops.', ring: 'one link breaks → a single (unidirectional) ring stops; a dual ring survives.' }[topo];
      out.textContent = 'Links: ' + links + '\nPorts: ' + ports + '\nIf ' + fail;
    }
    draw();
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

  // ---------------------------------------------------------------- Nyquist / Shannon
  W.capacityCalc = function (host) {
    Book.head(host, 'Nyquist and Shannon calculator', 'Set the bandwidth, the number of levels and the SNR.');
    const c = el('div', { class: 'controls' }, host);
    let B = 1e6, L = 4, snrDb = 18;
    Book.slider(c, 'bandwidth B (kHz)', 1, 20000, 1, B / 1e3, function (v) { B = v * 1e3; draw(); }, function (v) { return v + ' kHz'; });
    Book.slider(c, 'levels L', 2, 256, 1, L, function (v) { L = v; draw(); });
    Book.slider(c, 'SNR (dB)', 0, 60, 1, snrDb, function (v) { snrDb = v; draw(); }, function (v) { return v + ' dB'; });
    const out = el('div', { class: 'out' }, host);
    const fmt = function (x) { return x >= 1e6 ? (x / 1e6).toFixed(3) + ' Mbps' : x >= 1e3 ? (x / 1e3).toFixed(2) + ' kbps' : x.toFixed(1) + ' bps'; };
    function draw() {
      const snr = Math.pow(10, snrDb / 10);
      const ny = 2 * B * Math.log2(L), sh = B * Math.log2(1 + snr);
      const Lmax = Math.pow(2, sh / (2 * B));
      out.textContent =
        'Nyquist:  2 × B × log2(L) = 2 × ' + B + ' × ' + Math.log2(L).toFixed(3) + ' = ' + fmt(ny) + '\n' +
        'SNR = 10^(' + snrDb + '/10) = ' + snr.toFixed(1) + '\n' +
        'Shannon:  B × log2(1 + SNR) = ' + fmt(sh) + '\n' +
        (ny > sh ? '⚠ Nyquist rate exceeds Shannon capacity: this many levels cannot be used reliably at this SNR.' : '✓ Nyquist rate is within the Shannon capacity.') +
        '\nLargest useful L at this SNR ≈ ' + Lmax.toFixed(1);
    }
    draw();
  };

  // ---------------------------------------------------------------- line coding
  W.lineCoding = function (host) {
    Book.head(host, 'Line coding waveforms', 'Type bits (0/1). Each row is drawn by the scheme’s rule; dashed lines mark bit boundaries.');
    const c = el('div', { class: 'controls' }, host);
    const inp = el('input', { type: 'text', value: '01001110', maxlength: 16, style: 'width:12em' }, el('label', { text: 'bits ' }, c));
    const pic = el('div', { class: 'scroll-x' }, host);
    inp.addEventListener('input', draw);
    const schemes = [
      ['Unipolar NRZ', function (b) { return b.map(function (x) { return [x ? 1 : 0, x ? 1 : 0]; }); }],
      ['Polar NRZ-L', function (b) { return b.map(function (x) { return [x ? -1 : 1, x ? -1 : 1]; }); }],
      ['Polar NRZ-I', function (b) { let l = 1; return b.map(function (x) { if (x) l = -l; return [l, l]; }); }],
      ['Polar RZ', function (b) { return b.map(function (x) { return [x ? 1 : -1, 0]; }); }],
      ['Manchester (IEEE)', function (b) { return b.map(function (x) { return x ? [-1, 1] : [1, -1]; }); }],
      ['Diff. Manchester', function (b) { let l = 1; return b.map(function (x) { if (!x) l = -l; const r = [l, -l]; l = -l; return r; }); }],
      ['Bipolar AMI', function (b) { let l = -1; return b.map(function (x) { if (!x) return [0, 0]; l = -l; return [l, l]; }); }],
      ['Pseudoternary', function (b) { let l = -1; return b.map(function (x) { if (x) return [0, 0]; l = -l; return [l, l]; }); }],
      ['MLT-3', function (b) { const seq = [0, 1, 0, -1]; let k = 0; return b.map(function (x) { if (x) k = (k + 1) % 4; return [seq[k], seq[k]]; }); }]
    ];
    function draw() {
      const bits = inp.value.replace(/[^01]/g, '').split('').map(Number).slice(0, 16);
      pic.innerHTML = '';
      if (!bits.length) return;
      const bw = 40, lw = 130, rh = 46, W0 = lw + bits.length * bw + 10, H0 = 26 + schemes.length * rh;
      const svg = S('svg', { viewBox: '0 0 ' + W0 + ' ' + H0, style: 'min-width:' + Math.min(W0, 640) + 'px' }, pic);
      bits.forEach(function (x, i) {
        S('text', { x: lw + i * bw + bw / 2, y: 16, 'text-anchor': 'middle', 'font-size': 13, 'font-weight': 700, class: 'svg-text', text: x }, svg);
        S('line', { x1: lw + i * bw, x2: lw + i * bw, y1: 20, y2: H0, stroke: 'var(--line)', 'stroke-dasharray': '3 3' }, svg);
      });
      schemes.forEach(function (s, r) {
        const y0 = 26 + r * rh + rh / 2, amp = 14;
        S('text', { x: 4, y: y0 + 4, 'font-size': 12, class: 'svg-text', text: s[0] }, svg);
        S('line', { x1: lw, x2: W0 - 10, y1: y0, y2: y0, stroke: 'var(--line)' }, svg);
        const lv = s[1](bits); let d = '', prev = null;
        lv.forEach(function (h, i) {
          h.forEach(function (v, j) {
            const x = lw + i * bw + j * bw / 2, y = y0 - v * amp;
            d += (prev === null ? 'M' + x + ' ' + y : ' L' + x + ' ' + y) + ' L' + (x + bw / 2) + ' ' + y; prev = v;
          });
        });
        S('path', { d: d, fill: 'none', stroke: Book.palette[r % 8], 'stroke-width': 2.2 }, svg);
      });
    }
    draw();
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

  // ---------------------------------------------------------------- Hamming
  W.hammingDemo = function (host) {
    Book.head(host, 'Hamming distance and code power', 'Compare two words, then see what a given minimum distance can detect and correct.');
    const c = el('div', { class: 'controls' }, host);
    const x = el('input', { type: 'text', value: '10101', style: 'width:9em' }, el('label', { text: 'word x ' }, c));
    const y = el('input', { type: 'text', value: '11110', style: 'width:9em' }, el('label', { text: 'word y ' }, c));
    let dmin = 3, m = 7;
    const c2 = el('div', { class: 'controls' }, host);
    Book.slider(c2, 'd_min', 1, 9, 1, dmin, function (v) { dmin = v; draw(); });
    Book.slider(c2, 'data bits m', 1, 64, 1, m, function (v) { m = v; draw(); });
    const out = el('div', { class: 'out' }, host);
    x.addEventListener('input', draw); y.addEventListener('input', draw);
    function draw() {
      const a = x.value.replace(/[^01]/g, ''), b = y.value.replace(/[^01]/g, '');
      let line;
      if (a.length !== b.length || !a.length) line = 'Words must have the same length.';
      else {
        let xr = '', d = 0;
        for (let i = 0; i < a.length; i++) { const q = a[i] !== b[i]; xr += q ? '1' : '0'; if (q) d++; }
        line = a + ' XOR ' + b + ' = ' + xr + '  →  d(x, y) = ' + d;
      }
      let r = 1; while (Math.pow(2, r) < m + r + 1) r++;
      out.textContent = line + '\n\nd_min = ' + dmin + ': detects up to ' + (dmin - 1) + ' error(s), corrects up to ' + Math.floor((dmin - 1) / 2) + ' error(s).' +
        '\nHamming code for m = ' + m + ' data bits needs r = ' + r + ' parity bits (2^' + r + ' = ' + Math.pow(2, r) + ' ≥ m + r + 1 = ' + (m + r + 1) + ') → codeword ' + (m + r) + ' bits.';
    }
    draw();
  };

  // ---------------------------------------------------------------- CRC long division
  W.crcDemo = function (host) {
    Book.head(host, 'CRC by modulo-2 division', 'Enter data and generator bits. Flip a codeword bit to see the receiver catch it.');
    const c = el('div', { class: 'controls' }, host);
    const d = el('input', { type: 'text', value: '1001', style: 'width:10em' }, el('label', { text: 'data ' }, c));
    const g = el('input', { type: 'text', value: '1011', style: 'width:7em' }, el('label', { text: 'generator ' }, c));
    let flip = -1;
    const c2 = el('div', { class: 'controls' }, host);
    const fl = Book.slider(c2, 'flip codeword bit # (0 = none)', 0, 12, 1, 0, function (v) { flip = v - 1; draw(); }, function (v) { return v ? v : 'none'; });
    const out = el('div', { class: 'out' }, host);
    d.addEventListener('input', draw); g.addEventListener('input', draw);
    function divide(bits, gen, steps) {
      const a = bits.split('').map(Number), G = gen.split('').map(Number);
      for (let i = 0; i + G.length <= a.length; i++) {
        if (a[i]) {
          if (steps) steps.push(' '.repeat(i) + a.slice(i, i + G.length).join('') + '\n' + ' '.repeat(i) + gen + '  XOR');
          for (let j = 0; j < G.length; j++) a[i + j] ^= G[j];
        }
      }
      return a.slice(a.length - (G.length - 1)).join('');
    }
    function draw() {
      const data = d.value.replace(/[^01]/g, '').slice(0, 16), gen = g.value.replace(/[^01]/g, '').replace(/^0+/, '').slice(0, 9);
      if (!data || gen.length < 2) { out.textContent = 'Need data and a generator of at least 2 bits starting with 1.'; return; }
      const r = gen.length - 1, padded = data + '0'.repeat(r), steps = [];
      const rem = divide(padded, gen, steps);
      let cw = data + rem;
      fl.max = cw.length;
      if (flip >= 0 && flip < cw.length) cw = cw.slice(0, flip) + (cw[flip] === '1' ? '0' : '1') + cw.slice(flip + 1);
      const syn = divide(cw, gen);
      out.textContent = 'Append ' + r + ' zeros: ' + padded + '\n' + steps.join('\n') + '\nRemainder (CRC) = ' + rem +
        '\nCodeword sent = ' + data + rem + '\n\nReceived = ' + cw + (flip >= 0 ? '   (bit ' + (flip + 1) + ' flipped)' : '') +
        '\nReceiver remainder (syndrome) = ' + syn + ' → ' + (/^0+$/.test(syn) ? 'accept (no error detected)' : 'ERROR detected, discard');
    }
    draw();
  };

  // ---------------------------------------------------------------- ALOHA
  W.alohaDemo = function (host) {
    Book.head(host, 'ALOHA throughput', 'Drag the offered load G (frames per frame time). The curves are \\(S = Ge^{-2G}\\) and \\(S = Ge^{-G}\\).');
    let G = 0.5;
    const c = el('div', { class: 'controls' }, host);
    Book.slider(c, 'G', 0.05, 3, 0.05, G, function (v) { G = v; draw(); }, function (v) { return v.toFixed(2); });
    const chart = el('div', null, host), out = el('div', { class: 'out' }, host);
    function draw() {
      const p = [], s = [];
      for (let g = 0; g <= 3.001; g += 0.05) { p.push([g, g * Math.exp(-2 * g)]); s.push([g, g * Math.exp(-g)]); }
      Book.chart.lines(chart, [
        { name: 'slotted', color: Book.palette[0], points: s, marker: 'none' },
        { name: 'pure', color: Book.palette[1], points: p, marker: 'none' },
        { color: 'var(--ink)', points: [[G, G * Math.exp(-2 * G)], [G, G * Math.exp(-G)]], noline: true }
      ], { xmin: 0, xmax: 3, ymin: 0, ymax: 0.4, xticks: [0, 0.5, 1, 1.5, 2, 2.5, 3], xlabel: 'G (offered load)', ylabel: 'S (throughput)', ydec: 2 });
      out.textContent = 'Pure ALOHA:    S = ' + (G * Math.exp(-2 * G)).toFixed(3) + '  (' + (100 * G * Math.exp(-2 * G)).toFixed(1) + '% of frame times carry a success; max 18.4% at G = 0.5)\n' +
        'Slotted ALOHA: S = ' + (G * Math.exp(-G)).toFixed(3) + '  (' + (100 * G * Math.exp(-G)).toFixed(1) + '%; max 36.8% at G = 1)';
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
