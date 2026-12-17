'use strict';
// ---------- graph model ----------
let G = { nodes: [], edges: [] }; // nodes:{x,y} normalized 0..1 ; edges:[i,j]
let coverage = null; // per-node coverage after a run
let tool = 'move';
const cv = document.getElementById('graph'),
  ctx = cv.getContext('2d');

function edgeKey(a, b) {
  return a < b ? a + '-' + b : b + '-' + a;
}
function hasEdge(a, b) {
  return G.edges.some((e) => edgeKey(e[0], e[1]) === edgeKey(a, b));
}

function genGraph(topo, N, random = Math.random) {
  const rndInt = (n) => Math.floor(random() * n);
  G.nodes = [];
  G.edges = [];
  G.active = null;
  coverage = null;
  for (let i = 0; i < N; i++) {
    const a = (2 * Math.PI * i) / N;
    G.nodes.push({ x: 0.5 + 0.38 * Math.cos(a), y: 0.5 + 0.38 * Math.sin(a) });
  }
  const add = (a, b) => {
    if (a !== b && !hasEdge(a, b)) G.edges.push([a, b]);
  };
  if (Array.isArray(topo)) G.edges = topo;
  else if (N === 2 || topo === 'complete') {
    for (let i = 0; i < N; i++) for (let j = i + 1; j < N; j++) add(i, j);
  } else if (topo === 'ring') {
    for (let i = 0; i < N; i++) add(i, (i + 1) % N);
  } else if (topo === 'smallworld') {
    for (let i = 0; i < N; i++)
      for (let d = 1; d <= 2; d++) {
        if (random() < 0.1) add(i, rndInt(N));
        else add(i, (i + d) % N);
      }
  } else if (topo === 'random') {
    const p = Math.min(1, 4 / (N - 1));
    for (let i = 0; i < N; i++) for (let j = i + 1; j < N; j++) if (random() < p) add(i, j);
    for (let i = 0; i < N; i++) if (!G.edges.some((e) => e[0] === i || e[1] === i)) add(i, (i + 1) % N);
  } else if (topo === 'scalefree') {
    const m = 2,
      targets = [];
    for (let i = 0; i <= m; i++) {
      for (let j = 0; j < i; j++) add(i, j);
    }
    for (let i = 0; i <= m; i++) for (let k = 0; k < m; k++) targets.push(i);
    for (let v = m + 1; v < N; v++) {
      const chosen = new Set();
      let guard = 0;
      while (chosen.size < Math.min(m, v) && guard++ < 999) chosen.add(targets[rndInt(targets.length)]);
      for (const t of chosen) {
        add(v, t);
        targets.push(t);
        targets.push(v);
      }
    }
  }
  draw();
  updateHint();
}

function draw() {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = cv.clientWidth,
    h = cv.clientHeight;
  cv.width = w * dpr;
  cv.height = h * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const css = getComputedStyle(document.body);
  const line = css.getPropertyValue('--line').trim(),
    muted = css.getPropertyValue('--muted').trim(),
    accent = css.getPropertyValue('--accent').trim(),
    ink = css.getPropertyValue('--ink').trim();
  const X = (n) => n.x * w,
    Y = (n) => n.y * h;
  ctx.lineWidth = 1.3;
  ctx.strokeStyle = line;
  for (const [a, b] of G.edges) {
    ctx.beginPath();
    ctx.moveTo(X(G.nodes[a]), Y(G.nodes[a]));
    ctx.lineTo(X(G.nodes[b]), Y(G.nodes[b]));
    ctx.stroke();
  }
  if (G.active && G.active.every((i) => G.nodes[i])) {
    const [a, b] = G.active;
    ctx.beginPath();
    ctx.moveTo(X(G.nodes[a]), Y(G.nodes[a]));
    ctx.lineTo(X(G.nodes[b]), Y(G.nodes[b]));
    ctx.strokeStyle = css.getPropertyValue('--warn').trim();
    ctx.lineWidth = 3;
    ctx.stroke();
  }
  for (let i = 0; i < G.nodes.length; i++) {
    const n = G.nodes[i],
      x = X(n),
      y = Y(n);
    let fill = G.active?.includes(i) ? css.getPropertyValue('--warn').trim() : accent;
    if (coverage) {
      const c = coverage[i];
      const lo = [108, 119, 131],
        hi = [41, 75, 113];
      fill = `rgb(${Math.round(lo[0] + (hi[0] - lo[0]) * c)},${Math.round(lo[1] + (hi[1] - lo[1]) * c)},${Math.round(lo[2] + (hi[2] - lo[2]) * c)})`;
    }
    ctx.beginPath();
    ctx.arc(x, y, Math.min(13, Math.max(8, (1.14 * Math.min(w, h)) / G.nodes.length)), 0, 7);
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = css.getPropertyValue('--panel').trim();
    ctx.stroke();
    ctx.fillStyle = coverage ? '#fff' : css.getPropertyValue('--panel').trim();
    ctx.font = '600 10px ' + css.getPropertyValue('--mono');
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(i, x, y);
  }
  if (dragFrom != null && tool === 'edge' && dragXY) {
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = accent;
    ctx.beginPath();
    ctx.moveTo(X(G.nodes[dragFrom]), Y(G.nodes[dragFrom]));
    ctx.lineTo(dragXY[0], dragXY[1]);
    ctx.stroke();
    ctx.setLineDash([]);
  }
}
function updateHint() {
  document.getElementById('graphHint').textContent = `Узлов: ${G.nodes.length} · Рёбер: ${G.edges.length}`;
  const legend = document.getElementById('covLegend');
  if (legend) legend.hidden = !coverage;
  cv.dispatchEvent(new Event('graphchange'));
}

// ---------- pointer interaction ----------
let dragFrom = null,
  dragXY = null,
  dragNode = null;
function posOf(ev) {
  const r = cv.getBoundingClientRect();
  return [ev.clientX - r.left, ev.clientY - r.top];
}
function hitNode(px, py) {
  let best = 257,
    index = -1;
  const w = cv.clientWidth,
    h = cv.clientHeight;
  for (let i = G.nodes.length - 1; i >= 0; i--) {
    const dx = px - G.nodes[i].x * w,
      dy = py - G.nodes[i].y * h;
    const dist = dx * dx + dy * dy;
    if (dist < best) {
      best = dist;
      index = i;
    }
  }
  return index;
}
function hitEdge(px, py) {
  let best = 36,
    index = -1;
  const w = cv.clientWidth,
    h = cv.clientHeight;
  for (let k = 0; k < G.edges.length; k++) {
    const [a, b] = G.edges[k];
    const ax = G.nodes[a].x * w,
      ay = G.nodes[a].y * h,
      bx = G.nodes[b].x * w,
      by = G.nodes[b].y * h;
    const L = (bx - ax) ** 2 + (by - ay) ** 2;
    if (L === 0) continue;
    let t = ((px - ax) * (bx - ax) + (py - ay) * (by - ay)) / L;
    t = Math.max(0, Math.min(1, t));
    const dx = px - (ax + t * (bx - ax)),
      dy = py - (ay + t * (by - ay));
    const dist = dx * dx + dy * dy;
    if (dist < best) {
      best = dist;
      index = k;
    }
  }
  return index;
}

cv.addEventListener('pointerdown', (ev) => {
  cv.setPointerCapture(ev.pointerId);
  const [px, py] = posOf(ev);
  const hi = hitNode(px, py);
  if (tool === 'move') {
    if (hi >= 0) dragNode = hi;
  } else if (tool === 'node') {
    if (hi < 0) {
      if (G.nodes.length >= 40) return;
      G.nodes.push({ x: px / cv.clientWidth, y: py / cv.clientHeight });
      coverage = null;
      draw();
      updateHint();
    } else dragNode = hi;
  } else if (tool === 'edge') {
    if (hi >= 0) {
      dragFrom = hi;
      dragXY = [px, py];
    }
  } else if (tool === 'erase') {
    if (hi >= 0) {
      G.edges = G.edges
        .filter((e) => e[0] !== hi && e[1] !== hi)
        .map((e) => [e[0] > hi ? e[0] - 1 : e[0], e[1] > hi ? e[1] - 1 : e[1]]);
      G.nodes.splice(hi, 1);
      coverage = null;
      draw();
      updateHint();
    } else {
      const he = hitEdge(px, py);
      if (he >= 0) {
        G.edges.splice(he, 1);
        coverage = null;
        draw();
        updateHint();
      }
    }
  }
});
cv.addEventListener('pointermove', (ev) => {
  const [px, py] = posOf(ev);
  if (dragNode != null && (tool === 'move' || tool === 'node')) {
    G.nodes[dragNode].x = Math.max(0.03, Math.min(0.97, px / cv.clientWidth));
    G.nodes[dragNode].y = Math.max(0.04, Math.min(0.96, py / cv.clientHeight));
    draw();
  } else if (dragFrom != null && tool === 'edge') {
    dragXY = [px, py];
    draw();
  }
});
cv.addEventListener('pointerup', (ev) => {
  const [px, py] = posOf(ev);
  if (dragFrom != null && tool === 'edge') {
    const hi = hitNode(px, py);
    if (hi >= 0 && hi !== dragFrom && !hasEdge(dragFrom, hi)) {
      G.edges.push([dragFrom, hi]);
      coverage = null;
      updateHint();
    }
    dragFrom = null;
    dragXY = null;
    draw();
  }
  dragNode = null;
});

// ---------- UI wiring ----------
function setTool(t) {
  tool = t;
  document.querySelectorAll('#toolSeg button').forEach((b) => b.classList.toggle('on', b.dataset.tool === t));
}
document.querySelectorAll('#toolSeg button').forEach((b) => (b.onclick = () => setTool(b.dataset.tool)));

cv.addEventListener('pointercancel', () => {
  dragFrom = dragXY = dragNode = null;
  draw();
});
document.getElementById('clearBtn').onclick = () => {
  G = { nodes: [], edges: [] };
  coverage = null;
  draw();
  updateHint();
};
