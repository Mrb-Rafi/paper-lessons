/* Widgets for Parts IV–VI (transport, services, IOS, computer fundamentals, mock test). */
(function () {
  'use strict';
  const Book = window.Book, W = Book.widgets, el = Book.el, S = Book.svg;

  // ---------------------------------------------------------------- TCP handshake
  W.handshakeDemo = function (host) {
    Book.head(host, 'TCP open and close', 'Step through a connection. Sequence numbers are toy values (real ones start at random).');
    const steps = [
      ['C', 'SYN', 'seq=100', 'Client asks to open, picks initial sequence number 100.'],
      ['S', 'SYN + ACK', 'seq=300, ack=101', 'Server agrees, picks 300, acknowledges 100 + 1.'],
      ['C', 'ACK', 'seq=101, ack=301', 'Connection ESTABLISHED (3-way handshake done).'],
      ['C', 'data (bytes 101–600)', 'seq=101', 'Client sends 500 bytes.'],
      ['S', 'ACK', 'ack=601', 'Server acknowledges the next byte it expects: 601.'],
      ['C', 'FIN', 'seq=601', 'Client has finished sending.'],
      ['S', 'ACK', 'ack=602', 'Server acknowledges the FIN (half-closed).'],
      ['S', 'FIN', 'seq=301', 'Server has finished too.'],
      ['C', 'ACK', 'ack=302', 'Connection closed (client waits in TIME-WAIT).']
    ];
    let k = 0;
    const c = el('div', { class: 'controls' }, host);
    Book.button(c, '◀ Back', function () { k = Math.max(0, k - 1); draw(); });
    Book.button(c, 'Next ▶', function () { k = Math.min(steps.length, k + 1); draw(); }, 'primary');
    const pic = el('div', null, host), out = el('div', { class: 'note' }, host);
    function draw() {
      pic.innerHTML = '';
      const H = 40 + steps.length * 30;
      const svg = S('svg', { viewBox: '0 0 520 ' + H }, pic);
      S('text', { x: 90, y: 18, 'text-anchor': 'middle', 'font-size': 13, 'font-weight': 700, class: 'svg-text', text: 'Client' }, svg);
      S('text', { x: 430, y: 18, 'text-anchor': 'middle', 'font-size': 13, 'font-weight': 700, class: 'svg-text', text: 'Server' }, svg);
      S('line', { x1: 90, x2: 90, y1: 26, y2: H, stroke: 'var(--muted)' }, svg);
      S('line', { x1: 430, x2: 430, y1: 26, y2: H, stroke: 'var(--muted)' }, svg);
      for (let i = 0; i < k; i++) {
        const s = steps[i], y = 36 + i * 30, fromC = s[0] === 'C';
        const x1 = fromC ? 90 : 430, x2 = fromC ? 430 : 90;
        S('line', { x1: x1, x2: x2, y1: y, y2: y + 18, stroke: i === k - 1 ? 'var(--accent)' : 'var(--ink-soft)', 'stroke-width': 2 }, svg);
        S('circle', { cx: x2, cy: y + 18, r: 3.5, fill: 'var(--ink-soft)' }, svg);
        S('text', { x: 260, y: y + 6, 'text-anchor': 'middle', 'font-size': 12, 'font-weight': 700, class: 'svg-text', text: s[1] + '  (' + s[2] + ')' }, svg);
      }
      out.textContent = k ? 'Step ' + k + ': ' + steps[k - 1][3] : 'Press Next to start.';
    }
    draw();
  };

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

  // ---------------------------------------------------------------- DNS resolution
  W.dnsDemo = function (host) {
    Book.head(host, 'Resolving a name, step by step', 'Iterative resolution by a local resolver for a client’s recursive query (cache empty).');
    const name = 'courses.vu.edu.bd';
    const steps = [
      ['Client → Resolver', 'Recursive query: “A record for ' + name + '?”'],
      ['Resolver → Root server', 'Asks a root server (.)'],
      ['Root → Resolver', 'Referral: “ask the .bd TLD servers” (NS records)'],
      ['Resolver → .bd TLD', 'Asks the .bd servers'],
      ['.bd → Resolver', 'Referral: “ask the edu.bd / vu.edu.bd name servers”'],
      ['Resolver → vu.edu.bd authoritative', 'Asks the authoritative server for the zone'],
      ['Authoritative → Resolver', 'Answer: A record (an IPv4 address) with a TTL'],
      ['Resolver → Client', 'Final answer; resolver caches it for TTL seconds']
    ];
    let k = 0;
    const c = el('div', { class: 'controls' }, host);
    Book.button(c, 'Next step ▶', function () { k = Math.min(steps.length, k + 1); draw(); }, 'primary');
    Book.button(c, 'Reset', function () { k = 0; draw(); });
    const out = el('div', { class: 'out' }, host);
    function draw() {
      out.textContent = k ? steps.slice(0, k).map(function (s, i) { return (i + 1) + '. ' + s[0] + ': ' + s[1]; }).join('\n') : 'Press “Next step”. (Server names are illustrative; the order of the steps is what matters.)';
    }
    draw();
  };

  // ---------------------------------------------------------------- IOS mode simulator
  W.iosDemo = function (host) {
    Book.head(host, 'Mini IOS mode trainer', 'Type commands (enable, configure terminal, interface g0/0, ip address …, no shutdown, line vty 0 4, exit, end, show ip interface brief, copy running-config startup-config). Abbreviations like “conf t” work.');
    const term = el('pre', { class: 'term' }, host);
    const c = el('div', { class: 'controls' }, host);
    const inp = el('input', { type: 'text', style: 'width:26em;max-width:100%', placeholder: 'type a command and press Enter' }, c);
    let mode = 'user', ifc = { 'g0/0': { ip: 'unassigned', up: false }, 'g0/1': { ip: 'unassigned', up: false } }, cur = null, saved = false, lines = ['Router con0 is now available', 'Press RETURN to get started.', ''];
    const prompt = function () { return { user: 'Router>', priv: 'Router#', conf: 'Router(config)#', 'if': 'Router(config-if)#', line: 'Router(config-line)#' }[mode]; };
    function say(s) { lines.push(s); }
    function run(cmd) {
      const c0 = cmd.trim().toLowerCase().replace(/\s+/g, ' ');
      say(prompt() + ' ' + cmd);
      const is = function (re) { return re.test(c0); };
      if (!c0) return;
      if (is(/^(en|ena|enab|enabl|enable)$/) && mode === 'user') { mode = 'priv'; return; }
      if (is(/^(conf t|configure terminal|config t|conf term)$/)) { if (mode !== 'priv') return say('% Invalid input: enter privileged EXEC mode first (enable).'); mode = 'conf'; say('Enter configuration commands, one per line.  End with CNTL/Z.'); return; }
      if (is(/^(int|interface) (g|gi|gigabitethernet)\s?0\/[01]$/)) { if (mode !== 'conf' && mode !== 'if') return say('% Use this in global configuration mode.'); cur = 'g0/' + c0.slice(-1); mode = 'if'; return; }
      if (is(/^ip add(ress)? \d+\.\d+\.\d+\.\d+ \d+\.\d+\.\d+\.\d+$/)) { if (mode !== 'if') return say('% Use this in interface configuration mode.'); const p = c0.split(' '); ifc[cur].ip = p[2]; return; }
      if (is(/^no shut(down)?$/)) { if (mode !== 'if') return say('% Use this in interface configuration mode.'); ifc[cur].up = true; say('%LINK-5-CHANGED: Interface GigabitEthernet' + cur.slice(1) + ', changed state to up'); return; }
      if (is(/^shut(down)?$/)) { if (mode !== 'if') return say('% Use this in interface configuration mode.'); ifc[cur].up = false; return; }
      if (is(/^line (vty 0 (4|15)|con(sole)? 0)$/)) { if (mode !== 'conf' && mode !== 'line') return say('% Use this in global configuration mode.'); mode = 'line'; return; }
      if (is(/^hostname /)) { if (mode !== 'conf') return say('% Use this in global configuration mode.'); return say('(hostname changes the prompt on a real router; this trainer keeps “Router”)'); }
      if (is(/^(exit)$/)) { mode = { 'if': 'conf', line: 'conf', conf: 'priv', priv: 'user', user: 'user' }[mode]; return; }
      if (is(/^(end)$/)) { if (mode === 'user' || mode === 'priv') return; mode = 'priv'; return; }
      if (is(/^(sh|show) (ip int(erface)? br(ief)?)$/)) {
        if (mode !== 'priv') return say('% In configuration mode prefix with “do”, e.g. do show ip interface brief; in user mode this works on real IOS too.');
        say('Interface              IP-Address      OK? Method Status                Protocol');
        Object.keys(ifc).forEach(function (k) { const i = ifc[k]; say(('GigabitEthernet' + k.slice(1)).padEnd(23) + i.ip.padEnd(16) + 'YES manual ' + (i.up ? 'up                    up' : 'administratively down down')); });
        return;
      }
      if (is(/^(copy run(ning-config)? start(up-config)?|wr|write( memory)?)$/)) { if (mode !== 'priv') return say('% Use this in privileged EXEC mode.'); saved = true; say('Building configuration...\n[OK]'); return; }
      if (is(/^(reload)$/)) { if (mode !== 'priv') return say('% Use this in privileged EXEC mode.'); if (!saved) Object.keys(ifc).forEach(function (k) { ifc[k] = { ip: 'unassigned', up: false }; }); mode = 'user'; say(saved ? 'Reloaded: startup-config (NVRAM) restored your settings.' : 'Reloaded WITHOUT saving: running-config in RAM was lost!'); return; }
      say('% Invalid input detected (this trainer knows only the commands listed above).');
    }
    function render() { term.textContent = lines.slice(-14).join('\n') + '\n' + prompt() + ' '; term.scrollTop = term.scrollHeight; }
    inp.addEventListener('keydown', function (e) { if (e.key === 'Enter') { run(inp.value); inp.value = ''; render(); } });
    render();
  };

  // ---------------------------------------------------------------- base converter
  W.baseConv = function (host) {
    Book.head(host, 'Number base converter', 'Type a non-negative integer in any base; also shows 8-bit two’s complement of −n for n ≤ 128.');
    const c = el('div', { class: 'controls' }, host);
    const inp = el('input', { type: 'text', value: '45', style: 'width:10em' }, el('label', { text: 'number ' }, c));
    let base = 10;
    Book.select(c, 'base', [{ value: 2, label: 'binary' }, { value: 8, label: 'octal' }, { value: 10, label: 'decimal' }, { value: 16, label: 'hex' }], base, function (v) { base = +v; draw(); });
    const out = el('div', { class: 'out' }, host);
    inp.addEventListener('input', draw);
    function draw() {
      const s = inp.value.trim();
      const valid = { 2: /^[01]+$/, 8: /^[0-7]+$/, 10: /^\d+$/, 16: /^[0-9a-fA-F]+$/ }[base];
      if (!valid.test(s)) { out.textContent = 'Not a valid base-' + base + ' number.'; return; }
      const v = parseInt(s, base);
      let t = 'Decimal: ' + v + '\nBinary:  ' + v.toString(2) + '\nOctal:   ' + v.toString(8) + '\nHex:     ' + v.toString(16).toUpperCase();
      if (v >= 1 && v <= 128) t += '\n\n−' + v + ' in 8-bit two’s complement: ' + ((256 - v).toString(2).padStart(8, '0')) + '  (invert ' + v.toString(2).padStart(8, '0') + ' and add 1)';
      out.textContent = t;
    }
    draw();
  };

  // ---------------------------------------------------------------- mock exam
  W.mockExam = function (host) {
    Book.head(host, 'Mock test', 'Choose the length and start. One minute per question; unanswered questions count as wrong. Optional negative marking.');
    const bank = Book.bank();
    const c = el('div', { class: 'controls' }, host);
    let N = 50, neg = 0;
    Book.select(c, 'questions', [25, 50, 100], N, function (v) { N = +v; });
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
