/* UI of the decision simulator. All numbers come from sim-core.js applied to data.json. */
(function () {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const SVG = 'http://www.w3.org/2000/svg';
  const num = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 });
  const fmtMoney = (x) => (x < 0 ? '−' : '') + num.format(Math.abs(Math.round(x)));
  const fmtPct = (x, d = 0) => (Number.isFinite(x) ? (x * 100).toFixed(d) + '%' : '—');
  const SERIES = [
    { key: 'value', label: 'Expected value (risk × booking value)', color: 'var(--series-1)' },
    { key: 'risk', label: 'Cancellation risk only', color: 'var(--series-2)' },
    { key: 'random', label: 'Random selection (average)', color: 'var(--reference)', dash: true },
  ];

  let prep;
  let followRule = false;   // true: coverage follows the decision rule exactly

  function el(tag, attrs = {}, text) {
    const node = tag.startsWith('svg:') ? document.createElementNS(SVG, tag.slice(4)) : document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function params() {
    return { c: +$('c').value, e: +$('e').value / 100, m: +$('m').value / 100, r: +$('r').value / 100 };
  }

  function setPreset(name, scenarios) {
    const s = scenarios[name];
    $('c').value = s.cost_per_contact;
    $('e').value = Math.round(s.effectiveness * 100);
    $('m').value = Math.round(s.margin_rate * 100);
    $('r').value = Math.round(s.replacement_probability * 100);
    document.querySelectorAll('#presets button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.name === name)));
  }

  function clearPreset() {
    document.querySelectorAll('#presets button').forEach((b) => b.setAttribute('aria-pressed', 'false'));
  }

  function strategy() {
    return document.querySelector('input[name=strategy]:checked').value;
  }

  function update() {
    const pr = params();
    const ruleK = SimCore.thresholdK(prep, pr);
    const k = followRule ? ruleK : SimCore.k_for(prep, +$('cov').value / 100);
    if (followRule) $('cov').value = Math.round((ruleK / prep.n) * 100);
    const res = SimCore.evaluate(prep, strategy(), k, pr);
    const rule = SimCore.evaluate(prep, 'value', ruleK, pr);

    $('c-out').textContent = pr.c.toFixed(1);
    $('e-out').textContent = fmtPct(pr.e);
    $('m-out').textContent = fmtPct(pr.m);
    $('r-out').textContent = fmtPct(pr.r);
    $('cov-out').textContent = followRule ? fmtPct(k / prep.n, 1) + ' (decision rule)' : $('cov').value + '%';

    $('t-net').textContent = fmtMoney(res.expected_net_benefit);
    $('t-net-note').textContent = res.expected_net_benefit >= 0
      ? 'Positive under these assumptions'
      : 'Negative: contacting these bookings costs more than it is expected to save';
    $('t-k').textContent = num.format(res.targeted_bookings);
    $('t-k-note').textContent = fmtPct(res.targeted_bookings / prep.n, 1) + ' of test bookings';
    $('t-prev').textContent = num.format(Math.round(res.expected_prevented_cancellations));
    $('t-cost').textContent = fmtMoney(res.total_intervention_cost);
    $('t-contrib').textContent = fmtMoney(res.expected_incremental_contribution);
    $('t-be').textContent = res.expected_break_even_effectiveness > 1 ? '> 100%' : fmtPct(res.expected_break_even_effectiveness, 1);
    $('t-rule').textContent = fmtMoney(rule.expected_net_benefit);
    $('t-rule-note').textContent = ruleK === 0
      ? 'No booking has positive expected profit: contact nobody'
      : 'Contact ' + num.format(ruleK) + ' bookings (' + fmtPct(ruleK / prep.n, 1) + '), ranked by expected value';
    $('t-oc').textContent = fmtMoney(res.outcome_conditioned_net_benefit);

    drawChart(pr, k / prep.n, ruleK / prep.n, rule.expected_net_benefit);
    drawTable(pr, ruleK);
  }

  function drawChart(pr, cov, ruleCov, ruleValue) {
    const W = 760, H = 340, m = { l: 64, r: 24, t: 16, b: 40 };
    const pts = SimCore.curve(prep, pr, 100);
    const vals = pts.flatMap((d) => SERIES.map((s) => d[s.key]));
    let lo = Math.min(0, ...vals), hi = Math.max(0, ...vals);
    if (hi - lo < 1) { hi += 1; lo -= 1; }
    const pad = (hi - lo) * 0.06; lo -= pad; hi += pad;
    const x = (c) => m.l + c * (W - m.l - m.r);
    const y = (v) => m.t + (hi - v) / (hi - lo) * (H - m.t - m.b);

    const svg = el('svg:svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Expected net benefit by coverage for three ranking strategies' });
    // gridlines + y ticks
    const ticks = niceTicks(lo, hi, 5);
    ticks.forEach((t) => {
      svg.append(el('svg:line', { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t), stroke: t === 0 ? 'var(--axis)' : 'var(--grid)', 'stroke-width': 1 }));
      svg.append(el('svg:text', { x: m.l - 8, y: y(t) + 4, 'text-anchor': 'end', 'font-size': 12, fill: 'var(--text-secondary)', style: 'font-variant-numeric: tabular-nums' }, compact(t)));
    });
    [0, 0.25, 0.5, 0.75, 1].forEach((c) => {
      svg.append(el('svg:text', { x: x(c), y: H - m.b + 18, 'text-anchor': 'middle', 'font-size': 12, fill: 'var(--text-secondary)' }, Math.round(c * 100) + '%'));
    });
    svg.append(el('svg:text', { x: m.l + (W - m.l - m.r) / 2, y: H - 4, 'text-anchor': 'middle', 'font-size': 12, fill: 'var(--text-secondary)' }, 'Share of test bookings contacted (highest-ranked first)'));

    // lines + end labels
    SERIES.forEach((s) => {
      const d = pts.map((p, i) => (i ? 'L' : 'M') + x(p.coverage).toFixed(1) + ',' + y(p[s.key]).toFixed(1)).join('');
      svg.append(el('svg:path', { d, fill: 'none', stroke: s.color, 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round', ...(s.dash ? { 'stroke-dasharray': '5 4' } : {}) }));
    });

    // current choice + decision rule
    svg.append(el('svg:line', { x1: x(cov), x2: x(cov), y1: m.t, y2: H - m.b, stroke: 'var(--text-primary)', 'stroke-width': 1 }));
    const cur = SimCore.evaluate(prep, strategy(), SimCore.k_for(prep, cov), pr).expected_net_benefit;
    svg.append(el('svg:circle', { cx: x(cov), cy: y(cur), r: 5, fill: strategy() === 'value' ? 'var(--series-1)' : 'var(--series-2)', stroke: 'var(--surface-1)', 'stroke-width': 2 }));
    svg.append(el('svg:circle', { cx: x(ruleCov), cy: y(ruleValue), r: 7, fill: 'none', stroke: 'var(--text-primary)', 'stroke-width': 2 }));
    const right = x(ruleCov) > W * 0.7;
    svg.append(el('svg:text', { x: x(ruleCov) + (right ? -12 : 12), y: y(ruleValue) - 10, 'text-anchor': right ? 'end' : 'start',
      'font-size': 12.5, fill: 'var(--text-primary)' }, 'Decision rule'));

    // crosshair + tooltip
    const cross = el('svg:line', { y1: m.t, y2: H - m.b, stroke: 'var(--axis)', 'stroke-width': 1, visibility: 'hidden' });
    svg.append(cross);
    const hit = el('svg:rect', { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: 'transparent', tabindex: 0, 'aria-label': 'Chart area: hover or use arrow keys for values' });
    svg.append(hit);
    const box = $('chart');
    box.replaceChildren(svg, tooltipNode());
    const tip = box.querySelector('.tooltip');
    let idx = Math.round(cov * 100);
    const show = (i, clientX) => {
      idx = Math.max(0, Math.min(100, i));
      const p = pts[idx];
      cross.setAttribute('x1', x(p.coverage)); cross.setAttribute('x2', x(p.coverage)); cross.setAttribute('visibility', 'visible');
      tip.replaceChildren(el('div', { style: 'color:var(--text-secondary);margin-bottom:4px' }, 'Contact top ' + idx + '% (' + num.format(SimCore.k_for(prep, p.coverage)) + ' bookings)'));
      SERIES.forEach((s) => {
        const row = el('div', { class: 'row' });
        const key = el('i'); key.style.setProperty('--k', s.color);
        row.append(key, el('b', {}, fmtMoney(p[s.key])), el('span', {}, s.label));
        tip.append(row);
      });
      const rect = svg.getBoundingClientRect();
      const px = (x(p.coverage) / W) * rect.width;
      tip.style.display = 'block';
      tip.style.left = Math.min(px + 12, rect.width - 230) + 'px';
      tip.style.top = '12px';
    };
    hit.addEventListener('pointermove', (ev) => {
      const rect = svg.getBoundingClientRect();
      const sx = ((ev.clientX - rect.left) / rect.width) * W;
      show(Math.round(((sx - m.l) / (W - m.l - m.r)) * 100));
    });
    hit.addEventListener('pointerleave', () => { tip.style.display = 'none'; cross.setAttribute('visibility', 'hidden'); });
    hit.addEventListener('focus', () => show(idx));
    hit.addEventListener('blur', () => { tip.style.display = 'none'; cross.setAttribute('visibility', 'hidden'); });
    hit.addEventListener('keydown', (ev) => {
      if (ev.key === 'ArrowRight') { show(idx + 1); ev.preventDefault(); }
      if (ev.key === 'ArrowLeft') { show(idx - 1); ev.preventDefault(); }
    });
  }

  function tooltipNode() {
    return el('div', { class: 'tooltip', role: 'status' });
  }

  function drawTable(pr, ruleK) {
    const t = $('table');
    const head = el('tr');
    ['Coverage', ...SERIES.map((s) => s.label)].forEach((h) => head.append(el('th', { scope: 'col' }, h)));
    const rows = [0.05, 0.1, 0.2, 0.3, 0.5].map((c) => ({ label: 'Top ' + c * 100 + '%', k: SimCore.k_for(prep, c) }));
    rows.push({ label: 'Decision rule (' + fmtPct(ruleK / prep.n, 1) + ')', k: ruleK });
    const body = rows.map((r) => {
      const tr = el('tr');
      tr.append(el('td', {}, r.label));
      SERIES.forEach((s) => tr.append(el('td', {}, fmtMoney(SimCore.evaluate(prep, s.key, r.k, pr).expected_net_benefit))));
      return tr;
    });
    t.replaceChildren(el('caption', { style: 'text-align:left;color:var(--text-secondary);font-size:13px' }, 'Expected net benefit (ADR units)'), head, ...body);
  }

  function niceTicks(lo, hi, n) {
    const step0 = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const step = [1, 2, 2.5, 5, 10].map((f) => f * mag).find((s) => s >= step0);
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(Math.abs(v) < 1e-9 ? 0 : v);
    return out;
  }

  function compact(v) {
    const a = Math.abs(v);
    if (a >= 1e6) return (v / 1e6).toFixed(1) + 'M';
    if (a >= 1e3) return (v / 1e3).toFixed(0) + 'K';
    return v.toFixed(0);
  }

  function init(data) {
    prep = SimCore.prepare(data);
    $('n-bookings').textContent = num.format(prep.n);
    $('population').textContent = data.meta.population + ' (n = ' + num.format(prep.n) + ', ' + fmtPct(data.meta.cancel_rate, 1) + ' canceled)';
    const presets = $('presets');
    Object.keys(data.scenarios).forEach((name) => {
      const b = el('button', { type: 'button', 'data-name': name, 'aria-pressed': 'false' }, name);
      b.addEventListener('click', () => { setPreset(name, data.scenarios); update(); });
      presets.append(b);
    });
    $('legend').replaceChildren(...SERIES.map((s) => {
      const sp = el('span', s.dash ? { class: 'dash' } : {}, s.label); sp.style.setProperty('--k', s.color); return sp;
    }));
    setPreset('Base', data.scenarios);
    $('cov').value = 20;
    ['c', 'e', 'm', 'r'].forEach((id) => $(id).addEventListener('input', () => { clearPreset(); update(); }));
    $('cov').addEventListener('input', () => { followRule = false; update(); });
    document.querySelectorAll('input[name=strategy]').forEach((n) => n.addEventListener('change', () => { followRule = false; update(); }));
    $('use-rule').addEventListener('click', () => {
      document.querySelector('input[name=strategy][value=value]').checked = true;
      followRule = true;
      update();
    });
    update();
  }

  fetch('data.json')
    .then((r) => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
    .then(init)
    .catch((err) => {
      const msg = el('p', { class: 'error' }, 'Could not load data.json (' + err.message + '). Serve this folder over HTTP, e.g. python -m http.server.');
      document.querySelector('.main').prepend(msg);
    });
})();
