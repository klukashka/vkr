'use strict';
const el = (id) => document.getElementById(id);
const number = (x) => x.toLocaleString('ru-RU', { maximumFractionDigits: 3 });
const pct = (x) => (100 * x).toFixed(1).replace('.', ',') + ' %';
const read = (id) => el(id).valueAsNumber;
let model,
  historyRows = [],
  timer = null,
  remaining = 0;
function settings() {
  return {
    nodes: read('nodes'),
    resources: read('resources'),
    bits: read('bits'),
    noise: read('noise') / 100,
    seed: read('seed'),
    maximum: read('maximum'),
    fractional: el('fractional').value === 'yes',
    explore: read('explore') / 100,
  };
}
function stop() {
  clearTimeout(timer);
  timer = null;
  remaining = 0;
  el('run').textContent = 'Старт';
  el('batch').disabled = el('step').disabled = !G.edges.length;
}
function reset() {
  stop();
  if (!el('settings').reportValidity()) return false;
  if (G.nodes.length < 2) return false;
  model = new ResourceModel(settings(), G.edges);
  el('who').innerHTML = model.nodes.map((_, i) => '<option value="' + i + '">Узел ' + i + '</option>').join('');
  historyRows = [];
  refresh();
  return true;
}
function ensure() {
  if (!G.edges.length) return false;
  if (!el('settings').reportValidity()) return false;
  return JSON.stringify(settings()) === JSON.stringify(model.c) || reset();
}
function renderWords() {
  const a = model.nodes[+el('who').value],
    top = a.words.map(strongest),
    distances = [];
  const rows = top.map((item, i) => {
    if (item) for (let j = 0; j < i; j++) if (top[j]) distances.push(hamming(item.word, top[j].word));
    const peers = item?.peers.size || 0;
    return (
      '<tr><td>R' +
      i +
      '</td><td>' +
      (item ? bits(item.word) : '—') +
      '</td><td>' +
      number(item?.weight || 0) +
      '</td><td>' +
      peers +
      '</td></tr>'
    );
  });
  el('words').innerHTML =
    '<thead><tr><th>Ресурс</th><th>Главное слово</th><th>Вес записи</th><th>Число партнёров</th></tr></thead><tbody>' +
    rows.join('') +
    '</tbody>';
  el('info').textContent =
    'Число смен потребности — ' +
    number(a.changes) +
    '. Минимальное расстояние Хэмминга — ' +
    (top.every(Boolean) ? Math.min(...distances) : 'словарь неполный') +
    '.';
}
function renderStocks() {
  const { nodes, ids, lot } = model;
  const sums = ids.map((i) => nodes.reduce((s, a) => s + a.stock[i], 0));
  const row = (a, i) =>
    '<tr data-i="' +
    i +
    '" class="' +
    (a.options.length ? '' : 'inactive ') +
    (i === +el('who').value ? 'chosen' : '') +
    '"><td><button aria-label="Словарь узла ' +
    i +
    '">' +
    i +
    '</button></td>' +
    a.stock.map((v) => '<td class="' + (v === a.value ? 'minimum' : '') + '">' + number(v / lot) + '</td>').join('') +
    '</tr>';
  const box = el('stocks').parentElement,
    offset = box.scrollTop;
  el('stocks').innerHTML =
    '<thead><tr><th>Узел</th>' +
    ids.map((i) => '<th>R' + i + '</th>').join('') +
    '</tr></thead><tbody>' +
    nodes.map(row).join('') +
    '</tbody>';
  box.scrollTop = offset;
  el('balance').textContent = 'Всего в системе · ' + sums.map((v, i) => 'R' + i + ' = ' + number(v / lot)).join(' · ');
  renderWords();
}
function bits(w) {
  return w === null ? 'молчание' : w.toString(2).padStart(model.c.bits, '0');
}
function meeting() {
  const last = model.last;
  el('outcome').textContent = last ? (last.done ? 'Обмен состоялся' : 'Без обмена') : '';
  if (!last) {
    el('last').textContent = 'Нажмите «+1 встреча», чтобы разобрать первый шаг.';
    return;
  }
  const { i, j, x, y, rx, ry, u, v, an, bn, av, bv } = last;
  const signal = (from, to, w, heard, offer) => {
    const original = bits(w);
    const result = bits(heard)
      .split('')
      .map((bit, k) => (bit === original[k] ? bit : '<em>' + bit + '</em>'))
      .join('');
    return (
      '<div class="signal"><b>' +
      from +
      ' → ' +
      to +
      '</b><code>' +
      original +
      (w === heard ? '' : ' → ' + result) +
      '</code><span>' +
      (offer === null ? 'нет предложения' : 'отдаёт R' + offer + ' при согласии обоих') +
      '</span></div>'
    );
  };
  const outcome = (id, need, before) => {
    const a = model.nodes[id];
    return (
      'Узел ' +
      id +
      ' · минимум R' +
      need +
      ' = ' +
      number(before / model.lot) +
      (last.done ? ' → R' + a.need + ' = ' + number(a.value / model.lot) : '')
    );
  };
  el('last').innerHTML =
    signal(i, j, x, ry, u) +
    signal(j, i, y, rx, v) +
    '<div class="hint">' +
    outcome(i, an, av) +
    '<br>' +
    outcome(j, bn, bv) +
    '</div>';
}
function drawCurve() {
  if (!historyRows.length || G.nodes.length < 2) return;
  const metric = el('metric').value,
    r = historyRows.at(-1);
  const style = getComputedStyle(document.body),
    color = (k) => style.getPropertyValue('--' + k).trim();
  const canvas = el('curve'),
    ctx = canvas.getContext('2d'),
    scale = window.devicePixelRatio || 1;
  const W = canvas.clientWidth,
    H = canvas.clientHeight;
  canvas.width = W * scale;
  canvas.height = H * scale;
  ctx.scale(scale, scale);
  const accuracy = metric === 'accuracy',
    upper = accuracy
      ? 1
      : Math.max(1, ...historyRows.map((a) => Math.max(a[metric], a[metric === 'gain' ? 'silentGain' : 'control'])));
  const series = accuracy
    ? [
        ['accuracy', 'Все пары', 'series1', []],
        ...(model.held.size ? [['unseen', 'Пары, исключённые из обучения', 'series2', [10, 5]]] : []),
        ['shuffled', 'Перестановка слов', 'series3', [2, 5]],
      ]
    : [
        [metric, 'Со связью', 'series1', []],
        [metric === 'gain' ? 'silentGain' : 'control', 'Без связи', 'series2', [10, 5]],
      ];
  const x = (t) => 53 + ((W - 84) * t) / Math.max(1, r.steps),
    y = (v) => H - 28 - ((H - 46) * v) / upper;
  ctx.font = '11px system-ui';
  ctx.fillStyle = color('muted');
  ctx.textAlign = 'right';
  for (let i = 0; i <= 4; i++) {
    const v = (upper * i) / 4;
    ctx.fillText(accuracy ? i * 25 + '%' : number(Math.round(v)), 48, y(v) + 4);
    ctx.strokeStyle = color('line');
    ctx.beginPath();
    ctx.moveTo(53, y(v));
    ctx.lineTo(W - 30, y(v));
    ctx.stroke();
  }
  ctx.textAlign = 'center';
  const labels = W < 380 ? 2 : 4;
  for (let i = 0; i <= Math.min(labels, r.steps); i++) {
    const t = Math.round((r.steps * i) / Math.min(labels, r.steps || 1));
    ctx.fillText(number(t), x(t), H - 8);
  }
  for (const [field, , col, dash] of series) {
    ctx.beginPath();
    ctx.lineWidth = 2.8;
    ctx.setLineDash(dash);
    ctx.lineCap = col === 'series3' ? 'round' : 'butt';
    ctx.strokeStyle = ctx.fillStyle = color(col);
    for (const row of historyRows) ctx.lineTo(x(row.steps), y(row[field]));
    ctx.stroke();
    ctx.beginPath();
    const end = x(r.steps),
      value = y(r[field]);
    if (col === 'series1') ctx.arc(end, value, 4, 0, Math.PI * 2);
    else if (col === 'series2') ctx.rect(end - 3.5, value - 3.5, 7, 7);
    else {
      ctx.moveTo(end, value - 5);
      ctx.lineTo(end - 4, value + 3);
      ctx.lineTo(end + 4, value + 3);
    }
    ctx.fill();
  }
  el('key').innerHTML = series
    .map(
      ([field, name, col]) =>
        '<span class="' + col + '">' + name + ' ' + (accuracy ? pct(r[field]) : number(r[field])) + '</span>',
    )
    .join('');
  el('explain').textContent = accuracy
    ? 'Число встреч по горизонтали. Случайный уровень ' +
      pct(1 / (model.c.resources - 1)) +
      '. Число пар вне обучения — ' +
      model.held.size +
      '.'
    : 'Число встреч по горизонтали.';
}
function refresh() {
  const r = model.measure();
  historyRows.push(r);
  el('summary').innerHTML = [
    [number(r.steps), 'Число встреч'],
    [number(r.trades), 'Число сделок'],
    [pct(r.accuracy), 'Точность по всем парам'],
    [r.unseen === null ? '—' : pct(r.unseen), 'Точность на исключённых парах'],
  ]
    .map(([v, k]) => '<div class="tile"><div class="v">' + v + '</div><div class="k">' + k + '</div></div>')
    .join('');
  el('changed').textContent = 'Узлы со сменой потребности · ' + r.changed + ' из ' + model.c.nodes;
  G.active = model.last ? [model.last.i, model.last.j] : null;
  draw();
  el('status').textContent = !G.edges.length
    ? 'Нет связей'
    : r.available
      ? 'Пар с выгодным обменом · ' + r.available
      : 'Равновесие';
  renderStocks();
  meeting();
  drawCurve();
}
function tick() {
  const n = Math.min(remaining, 5000);
  model.advance(n);
  remaining -= n;
  refresh();
  if (!remaining || historyRows.at(-1).available === 0) stop();
  else timer = setTimeout(tick, remaining === Infinity ? 150 : 0);
}
function play(n) {
  if (timer !== null) {
    stop();
    return;
  }
  if (!ensure()) return;
  remaining = n;
  el('run').textContent = 'Пауза';
  el('batch').disabled = el('step').disabled = true;
  timer = setTimeout(tick, 0);
}
el('run').onclick = () => play(Infinity);
el('step').onclick = () => {
  if (ensure()) {
    model.advance(1);
    refresh();
  }
};
el('settings').onsubmit = (e) => {
  e.preventDefault();
  play(read('batchSize'));
};
el('settings').onchange = (e) => {
  if (e.target.id === 'nodes') generateNetwork();
  else if (e.target.id !== 'batchSize') reset();
};
el('restart').onclick = reset;
el('defaults').onclick = () => {
  el('settings').reset();
  el('preset').value = 'study';
  generateNetwork();
};
el('who').onchange = renderStocks;
el('stocks').onclick = (e) => {
  const row = e.target.closest('[data-i]');
  if (row) {
    el('who').value = row.dataset.i;
    renderStocks();
  }
};
el('metric').onchange = drawCurve;
el('export').onclick = () => {
  const edges = model.edges.map((pair) => pair.join('-')).join('|');
  const rows = historyRows.map((r) => ({ ...model.c, edges, ...r }));
  const csv = [Object.keys(rows[0]), ...rows.map(Object.values)].map((r) => r.join(',')).join('\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }));
  a.download = 'exchange-' + model.c.seed + '.csv';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
function generateNetwork() {
  if (!el('nodes').reportValidity()) return;
  const preset = el('preset').value,
    n = read('nodes');
  genGraph(preset === 'study' ? ResourceModel.studyEdges(n) : preset, n);
  setTool('move');
}
el('genBtn').onclick = generateNetwork;
cv.addEventListener('graphchange', () => {
  stop();
  G.active = null;
  const n = G.nodes.length;
  if (n >= 2) el('nodes').value = n;
  for (const block of document.querySelectorAll('.grid > :not(.network):not(.controls)')) block.hidden = n < 2;
  el('graphHelp').textContent =
    n < 2
      ? 'Для встречи нужны хотя бы два узла. Добавьте узлы на поле или сгенерируйте граф.'
      : !G.edges.length
        ? 'Добавьте ребро, перетащив указатель от одного узла к другому.'
        : 'Оранжевым выделена последняя встреча. Чтобы добавить ребро, протяните линию между узлами. В режиме «Удалить» нажмите на узел или ребро.';
  if (!n) setTool('node');
  if (n >= 2) reset();
  else draw();
  for (const id of ['run', 'step', 'batch']) el(id).disabled = !G.edges.length;
});
new ResizeObserver(draw).observe(cv);
generateNetwork();
for (let i = 0; i < 5; i++) {
  model.advance(1000);
  refresh();
}
new ResizeObserver(drawCurve).observe(el('curve'));
