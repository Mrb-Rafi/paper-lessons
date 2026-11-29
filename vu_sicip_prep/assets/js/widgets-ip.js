/* Widgets for Part III (IPv4, subnetting, VLSM, IPv6, routing). */
(function () {
  'use strict';
  const Book = window.Book, W = Book.widgets, el = Book.el;

  // ---------------------------------------------------------------- IPv4 helpers (unsigned 32-bit ints)
  const IP = Book.ip = {
    parse: function (s) {
      const p = String(s).trim().split('.');
      if (p.length !== 4) return null;
      let v = 0;
      for (let i = 0; i < 4; i++) { if (!/^\d{1,3}$/.test(p[i]) || +p[i] > 255) return null; v = v * 256 + (+p[i]); }
      return v;
    },
    str: function (v) { return [v >>> 24, (v >>> 16) & 255, (v >>> 8) & 255, v & 255].join('.'); },
    mask: function (pfx) { return pfx === 0 ? 0 : (0xFFFFFFFF << (32 - pfx)) >>> 0; },
    net: function (v, pfx) { return (v & IP.mask(pfx)) >>> 0; },
    bcast: function (v, pfx) { return (IP.net(v, pfx) | (~IP.mask(pfx) >>> 0)) >>> 0; },
    bin: function (v) { return [v >>> 24, (v >>> 16) & 255, (v >>> 8) & 255, v & 255].map(function (o) { return ('00000000' + o.toString(2)).slice(-8); }).join('.'); },
    cls: function (v) { const o = v >>> 24; return o === 0 ? 'reserved (0)' : o < 127 ? 'A' : o === 127 ? 'loopback (127)' : o < 192 ? 'B' : o < 224 ? 'C' : o < 240 ? 'D (multicast)' : 'E (reserved)'; },
    kind: function (v) {
      const o1 = v >>> 24, o2 = (v >>> 16) & 255;
      if (o1 === 10 || (o1 === 172 && o2 >= 16 && o2 <= 31) || (o1 === 192 && o2 === 168)) return 'private (RFC 1918)';
      if (o1 === 127) return 'loopback';
      if (o1 === 169 && o2 === 254) return 'link-local / APIPA';
      if (o1 === 100 && o2 >= 64 && o2 <= 127) return 'carrier-grade NAT (100.64/10)';
      if (o1 >= 224 && o1 <= 239) return 'multicast';
      if (o1 >= 240) return 'reserved';
      return 'public';
    }
  };

  // ---------------------------------------------------------------- binary converter
  W.binaryConv = function (host) {
    Book.head(host, 'Octet converter', 'Type an address, or click the bits of one octet to build a number.');
    const c = el('div', { class: 'controls' }, host);
    const inp = el('input', { type: 'text', value: '172.16.45.14', style: 'width:12em' }, el('label', { text: 'IPv4 address ' }, c));
    const out = el('div', { class: 'out' }, host);
    inp.addEventListener('input', draw);
    const bitsBox = el('div', { class: 'bitrow' }, host), bout = el('div', { class: 'note' }, host);
    let octet = 0;
    [128, 64, 32, 16, 8, 4, 2, 1].forEach(function (w) {
      const b = el('button', { class: 'bit', text: '0', title: String(w) }, bitsBox);
      el('span', { class: 'w', text: w }, b);
      b.addEventListener('click', function () { octet ^= w; paint(); });
    });
    function paint() {
      Array.from(bitsBox.children).forEach(function (b, i) { const on = (octet >> (7 - i)) & 1; b.firstChild.textContent = on; b.classList.toggle('on', !!on); });
      bout.innerHTML = 'Octet = <b>' + octet + '</b> = <code>' + ('00000000' + octet.toString(2)).slice(-8) + '</code> = 0x' + octet.toString(16).toUpperCase();
    }
    function draw() {
      const v = IP.parse(inp.value);
      if (v === null) { out.textContent = 'Not a valid dotted-decimal IPv4 address.'; return; }
      out.textContent = 'Binary: ' + IP.bin(v) + '\nClass:  ' + IP.cls(v) + '\nType:   ' + IP.kind(v);
    }
    draw(); paint();
  };

  // ---------------------------------------------------------------- subnet calculator
  W.subnetCalc = function (host) {
    Book.head(host, 'Subnet calculator', 'Enter an address and prefix; every value below is computed with the block-size method and checked in binary.');
    const c = el('div', { class: 'controls' }, host);
    const inp = el('input', { type: 'text', value: '192.168.10.77', style: 'width:12em' }, el('label', { text: 'address ' }, c));
    let pfx = 26;
    Book.slider(c, 'prefix /', 1, 32, 1, pfx, function (v) { pfx = v; draw(); }, function (v) { return '/' + v; });
    const out = el('div', { class: 'out' }, host);
    inp.addEventListener('input', draw);
    function draw() {
      const v = IP.parse(inp.value);
      if (v === null) { out.textContent = 'Not a valid IPv4 address.'; return; }
      const m = IP.mask(pfx), n = IP.net(v, pfx), b = IP.bcast(v, pfx), h = 32 - pfx;
      const oi = Math.min(3, Math.floor(pfx / 8)); // interesting octet index
      const moct = (m >>> (24 - 8 * oi)) & 255;
      const hosts = h >= 2 ? Math.pow(2, h) - 2 : (h === 1 ? 2 : 1);
      const lines = [
        'Mask:        ' + IP.str(m) + '  (/' + pfx + ')',
        'Wildcard:    ' + IP.str(~m >>> 0),
        pfx % 8 && pfx < 32 ? 'Block size:  256 − ' + moct + ' = ' + (256 - moct) + ' in octet ' + (oi + 1) : 'Block size:  whole octet boundary',
        'Network:     ' + IP.str(n),
        'Broadcast:   ' + IP.str(b),
        h >= 2 ? 'Host range:  ' + IP.str(n + 1) + ' – ' + IP.str(b - 1) : (h === 1 ? 'Host range:  ' + IP.str(n) + ' – ' + IP.str(b) + ' (/31 point-to-point)' : 'Host route (single address)'),
        'Usable hosts: ' + hosts.toLocaleString() + (h >= 2 ? '  (2^' + h + ' − 2)' : ''),
        '',
        'Address  ' + IP.bin(v),
        'Mask     ' + IP.bin(m),
        'AND →    ' + IP.bin(n)
      ];
      out.textContent = lines.join('\n');
    }
    draw();
  };

  // ---------------------------------------------------------------- subnetting drill
  W.subnetDrill = function (host) {
    Book.head(host, 'Subnetting drill', 'Random questions, like the exam. Aim for under 60 seconds each.');
    const c = el('div', { class: 'controls' }, host);
    Book.button(c, 'New question', next, 'primary');
    const stat = el('span', { class: 'note' }, c);
    const box = el('div', { class: 'quiz' }, host);
    let right = 0, total = 0, t0 = 0;
    const R = function (a, b) { return a + Math.floor(Math.random() * (b - a + 1)); };
    function next() {
      box.innerHTML = '';
      const first = [10, 172, 192, 200, 131, 66][R(0, 5)];
      const v = ((first << 24) >>> 0) + R(0, 255) * 65536 + R(0, 255) * 256 + R(1, 254);
      const pfx = first >= 192 ? R(25, 30) : R(17, 29);
      const n = IP.net(v, pfx), b = IP.bcast(v, pfx);
      const kinds = ['net', 'bc', 'hosts', 'first', 'last', 'mask'];
      const k = kinds[R(0, kinds.length - 1)];
      let q, ans, wrong;
      const sh = function (x) { return IP.str(x >>> 0); };
      const size = b - n + 1, other = n >= size ? n - size : n + 2 * size;
      if (k === 'net') { q = 'Network address of ' + IP.str(v) + '/' + pfx + '?'; ans = sh(n); wrong = [sh(n + size), sh(other), sh(n + 1)]; }
      if (k === 'bc') { q = 'Broadcast address of ' + IP.str(v) + '/' + pfx + '?'; ans = sh(b); wrong = [sh(b - 1), sh(b + size), sh(other + size - 1)]; }
      if (k === 'hosts') { const h = 32 - pfx; q = 'Usable hosts in a /' + pfx + ' subnet?'; ans = String(Math.pow(2, h) - 2); wrong = [String(Math.pow(2, h)), String(Math.pow(2, h - 1) - 2), String(Math.pow(2, h + 1) - 2)]; }
      if (k === 'first') { q = 'First usable host of ' + IP.str(v) + '/' + pfx + '?'; ans = sh(n + 1); wrong = [sh(n), sh(n + 2), sh(b - 1)]; }
      if (k === 'last') { q = 'Last usable host of ' + IP.str(v) + '/' + pfx + '?'; ans = sh(b - 1); wrong = [sh(b), sh(n + 1), sh(b - 2)]; }
      if (k === 'mask') { q = 'Dotted subnet mask for /' + pfx + '?'; ans = sh(IP.mask(pfx)); wrong = [sh(IP.mask(pfx - 1)), sh(IP.mask(pfx + 1)), sh(IP.mask(pfx > 24 ? pfx - 8 : pfx + 8))]; }
      const opts = [ans]; wrong.forEach(function (w) { if (opts.indexOf(w) < 0) opts.push(w); });
      while (opts.length < 4) { const fake = sh(n + R(2, 9)); if (opts.indexOf(fake) < 0) opts.push(fake); }
      const sorted = Book.shuffle(opts);
      t0 = Date.now();
      Book.mcq(box, { q: q, o: sorted, a: sorted.indexOf(ans), e: 'Network ' + sh(n) + ', broadcast ' + sh(b) + ', mask ' + sh(IP.mask(pfx)) + ', block ' + (b - n + 1 >= 256 ? (b - n + 1) / 256 + ' in the 3rd octet' : (b - n + 1)) + '.' }, function (ok) {
        total++; if (ok) right++;
        stat.textContent = right + ' / ' + total + ' correct · last answer ' + ((Date.now() - t0) / 1000).toFixed(0) + ' s';
      });
    }
    next();
  };

  // ---------------------------------------------------------------- VLSM planner
  W.vlsmPlanner = function (host) {
    Book.head(host, 'VLSM planner', 'Enter a base network and host counts (comma-separated). Largest first, each block aligned to its size.');
    const c = el('div', { class: 'controls' }, host);
    const base = el('input', { type: 'text', value: '172.16.0.0/16', style: 'width:11em' }, el('label', { text: 'network ' }, c));
    const req = el('input', { type: 'text', value: 'Sales 400, Marketing 180, Admin 12, IT 8', style: 'width:22em' }, el('label', { text: 'needs ' }, c));
    const out = el('div', { class: 'scroll-x' }, host);
    base.addEventListener('input', draw); req.addEventListener('input', draw);
    function draw() {
      const m = base.value.trim().match(/^([\d.]+)\/(\d{1,2})$/);
      const v = m && IP.parse(m[1]);
      if (!m || v === null) { out.innerHTML = '<div class="note">Write the network as a.b.c.d/prefix.</div>'; return; }
      const bp = +m[2], start = IP.net(v, bp), end = IP.bcast(v, bp);
      const items = req.value.split(',').map(function (s, i) {
        const mm = s.trim().match(/^(.*?)\s*(\d+)$/);
        return mm ? { name: mm[1] || ('Subnet ' + (i + 1)), hosts: +mm[2] } : null;
      }).filter(Boolean).sort(function (a, b) { return b.hosts - a.hosts; });
      let next = start, rows = '', ok = true;
      items.forEach(function (it) {
        let h = 2; while (Math.pow(2, h) - 2 < it.hosts) h++;
        const size = Math.pow(2, h), pfx = 32 - h;
        next = Math.ceil(next / size) * size;
        const bc = next + size - 1;
        if (bc > end || pfx < bp) { ok = false; rows += '<tr><td>' + it.name + '</td><td>' + it.hosts + '</td><td colspan="5">does not fit</td></tr>'; return; }
        rows += '<tr><td>' + it.name + '</td><td>' + it.hosts + '</td><td>/' + pfx + ' (' + (size - 2) + ')</td><td>' + IP.str(IP.mask(pfx)) + '</td><td>' + IP.str(next) + '</td><td>' + IP.str(next + 1) + ' – ' + IP.str(bc - 1) + '</td><td>' + IP.str(bc) + '</td></tr>';
        next = bc + 1;
      });
      out.innerHTML = '<table><tr><th>Name</th><th>Hosts</th><th>Prefix (usable)</th><th>Mask</th><th>Network</th><th>Range</th><th>Broadcast</th></tr>' + rows + '</table>' +
        '<div class="note">' + (ok ? 'Next free address: ' + IP.str(next >>> 0) + '.' : 'Some subnets do not fit in ' + base.value + '.') + '</div>';
    }
    draw();
  };

  // ---------------------------------------------------------------- IPv6 compress / expand / EUI-64
  W.ipv6Demo = function (host) {
    Book.head(host, 'IPv6 shortener and EUI-64', 'Type any valid IPv6 address (full or shortened), or a MAC address for EUI-64.');
    const c = el('div', { class: 'controls' }, host);
    const inp = el('input', { type: 'text', value: '2001:0DB8:0000:0000:0000:FF00:0042:8329', style: 'width:26em;max-width:100%' }, el('label', { text: 'IPv6 ' }, c));
    const c2 = el('div', { class: 'controls' }, host);
    const mac = el('input', { type: 'text', value: '00:1A:2B:3C:4D:5E', style: 'width:12em' }, el('label', { text: 'MAC ' }, c2));
    const out = el('div', { class: 'out' }, host);
    inp.addEventListener('input', draw); mac.addEventListener('input', draw);
    function expand(s) {
      s = s.trim().toLowerCase();
      if (!/^[0-9a-f:]+$/.test(s) || (s.match(/::/g) || []).length > 1) return null;
      let parts;
      if (s.indexOf('::') >= 0) {
        const lr = s.split('::'), L = lr[0] ? lr[0].split(':') : [], R = lr[1] ? lr[1].split(':') : [];
        const miss = 8 - L.length - R.length; if (miss < 1) return null;
        parts = L.concat(Array(miss).fill('0'), R);
      } else parts = s.split(':');
      if (parts.length !== 8 || parts.some(function (p) { return !/^[0-9a-f]{1,4}$/.test(p); })) return null;
      return parts.map(function (p) { return ('0000' + p).slice(-4); });
    }
    function compress(full) {
      const g = full.map(function (p) { return p.replace(/^0+(?=.)/, ''); });
      let best = -1, bl = 0;
      for (let i = 0; i < 8;) { if (g[i] === '0') { let j = i; while (j < 8 && g[j] === '0') j++; if (j - i > bl) { bl = j - i; best = i; } i = j; } else i++; }
      if (bl < 2) return g.join(':');
      return g.slice(0, best).join(':') + '::' + g.slice(best + bl).join(':');
    }
    function type(full) {
      const f = parseInt(full[0], 16);
      if (full.join('') === '0'.repeat(31) + '1') return 'loopback ::1';
      if (full.join('') === '0'.repeat(32)) return 'unspecified ::';
      if ((f & 0xffc0) === 0xfe80) return 'link-local (FE80::/10)';
      if ((f & 0xff00) === 0xff00) return 'multicast (FF00::/8)';
      if ((f & 0xfe00) === 0xfc00) return 'unique local (FC00::/7)';
      if ((f & 0xe000) === 0x2000) return 'global unicast (2000::/3)' + (full[0] === '2001' && full[1] === '0db8' ? ', documentation range 2001:DB8::/32' : '');
      return 'other / reserved';
    }
    function draw() {
      const full = expand(inp.value);
      let t = full ? 'Full:       ' + full.join(':').toUpperCase() + '\nShortened:  ' + compress(full).toUpperCase() + '\nType:       ' + type(full) : 'Not a valid IPv6 address (remember: “::” at most once, 8 groups of ≤ 4 hex digits).';
      const m = mac.value.replace(/[^0-9a-fA-F]/g, '');
      if (m.length === 12) {
        const b0 = (parseInt(m.slice(0, 2), 16) ^ 2).toString(16).padStart(2, '0');
        const eui = (b0 + m.slice(2, 6) + 'fffe' + m.slice(6)).match(/.{4}/g).join(':');
        t += '\n\nEUI-64 from MAC ' + mac.value + ':\n  split → ' + m.slice(0, 6) + ' | ' + m.slice(6) + ', insert FFFE, flip bit 7 (' + m.slice(0, 2) + ' → ' + b0 + ')\n  interface ID = ' + eui.toUpperCase() + '\n  link-local   = ' + compress(expand('fe80::' + eui)).toUpperCase();
      }
      out.textContent = t;
    }
    draw();
  };

  // ---------------------------------------------------------------- longest prefix match
  W.routeLookup = function (host) {
    Book.head(host, 'Routing table lookup', 'Enter a destination. The router lists every matching route, then picks the longest prefix.');
    const routes = [
      { p: '0.0.0.0/0', via: '203.0.113.1 (S*, default)', ad: 1 },
      { p: '10.0.0.0/8', via: '192.168.1.2 (O, OSPF)', ad: 110 },
      { p: '10.1.0.0/16', via: '192.168.1.6 (D, EIGRP)', ad: 90 },
      { p: '10.1.1.0/24', via: '192.168.1.10 (S, static)', ad: 1 },
      { p: '10.1.1.128/25', via: '192.168.1.14 (R, RIP)', ad: 120 },
      { p: '172.16.0.0/12', via: '192.168.1.18 (O, OSPF)', ad: 110 },
      { p: '192.168.1.0/24', via: 'directly connected G0/0 (C)', ad: 0 }
    ];
    const c = el('div', { class: 'controls' }, host);
    const inp = el('input', { type: 'text', value: '10.1.1.5', style: 'width:11em' }, el('label', { text: 'destination ' }, c));
    const tb = el('div', { class: 'scroll-x' }, host), out = el('div', { class: 'out' }, host);
    inp.addEventListener('input', draw);
    function draw() {
      const v = IP.parse(inp.value);
      let best = null, rows = '';
      routes.forEach(function (r) {
        const a = r.p.split('/'), pf = +a[1], match = v !== null && IP.net(v, pf) === IP.parse(a[0]);
        if (match && (!best || pf > best.pf)) best = { r: r, pf: pf };
        rows += '<tr class="' + (match ? 'm' : '') + '"><td>' + r.p + '</td><td>' + r.via + '</td><td>' + r.ad + '</td><td>' + (v === null ? '' : match ? '✓ matches' : '—') + '</td></tr>';
      });
      tb.innerHTML = '<table class="rt"><tr><th>Prefix</th><th>Next hop</th><th>AD</th><th>Match?</th></tr>' + rows + '</table>';
      out.textContent = v === null ? 'Enter a valid IPv4 address.' : 'Chosen: ' + best.r.p + ' via ' + best.r.via + ' — the longest (/' + best.pf + ') of the matching prefixes. AD is only compared between sources offering the SAME prefix.';
    }
    draw();
  };
})();
