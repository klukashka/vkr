'use strict';

// Independent streams keep inspections and the silent control out of the learning loop.
function stream(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let n = Math.imul(state ^ (state >>> 15), 1 | state);
    n ^= n + Math.imul(n ^ (n >>> 7), 61 | n);
    return ((n ^ (n >>> 14)) >>> 0) / 4294967296;
  };
}
const pick = (items, rng) => items[Math.floor(rng() * items.length)];
const range = (n) => Array.from({ length: n }, (_, i) => i);
function hamming(x, y) {
  let v = x ^ y,
    d = 0;
  while (v) {
    v &= v - 1;
    d++;
  }
  return d;
}
function strongest(pool) {
  let best = null;
  for (const entry of pool.values()) if (!best || entry.weight > best.weight) best = entry;
  return best;
}
function channel(w, c, rng) {
  if (w === null || !c.noise) return w;
  for (let bit = 0; bit < c.bits; bit++) if (rng() < c.noise) w ^= 1 << bit;
  return w;
}
class ResourceNode {
  constructor(stock, lot) {
    this.stock = stock.slice();
    this.lot = lot;
    this.words = stock.map(() => new Map());
    this.scores = stock.map(() => [0, 0]);
    this.changes = 0;
    this.refresh();
    this.initial = this.value;
  }
  refresh() {
    const old = this.need;
    this.value = Math.min(...this.stock);
    this.need = this.stock.indexOf(this.value);
    this.options = [];
    if (this.stock.lastIndexOf(this.value) === this.need) {
      this.stock.forEach((v, i) => {
        if (v - this.lot > this.value) this.options.push(i);
      });
    }
    if (this.options.length && old !== undefined && old !== this.need) this.changes++;
  }
  send(c, rng, need = this.need, training = true) {
    if (training && !this.options.length) return null;
    const [quiet, speak] = this.scores[need];
    const explore = training && rng() < c.explore;
    if (explore || speak === quiet ? rng() < 0.5 : speak < quiet) return null;
    const known = strongest(this.words[need]);
    return known && !explore ? known.word : Math.floor(rng() * 2 ** c.bits);
  }
  offer(w, c, rng, options = this.options, training = true) {
    if (!options.length) return null;
    if (w === null || (training && rng() < c.explore)) return pick(options, rng);
    let choice = null,
      best = Infinity,
      weight = 0,
      ties = 0;
    for (const i of options) {
      const pool = this.words[i];
      const exact = pool.get(w);
      if (best === 0 && !exact) continue;
      for (const entry of exact ? [exact] : pool.values()) {
        const d = hamming(w, entry.word);
        if (d < best || (d === best && entry.weight > weight)) {
          choice = i;
          best = d;
          weight = entry.weight;
          ties = 1;
        } else if (d === best && entry.weight === weight && rng() < 1 / ++ties) choice = i;
      }
    }
    return choice ?? pick(options, rng);
  }
  learn(need, gain, sent, heard, give, peer) {
    if (give === null) return;
    const q = this.scores[need],
      action = Number(sent !== null);
    q[action] += 0.2 * (gain - q[action]);
    for (const [i, w] of [
      [need, sent],
      [give, heard],
    ]) {
      if (w === null) continue;
      const pool = this.words[i],
        entry = pool.get(w);
      if (gain > 0) {
        const item = entry ?? { word: w, weight: 0, peers: new Set() };
        item.peers.add(peer);
        item.weight += item.peers.size;
        pool.set(w, item);
      } else if (entry) {
        entry.weight *= 0.8;
        if (entry.weight < 0.05) pool.delete(w);
      }
    }
  }
}
function exchange(a, b, u, v) {
  if (u !== b.need || v !== a.need || !a.options.includes(u) || !b.options.includes(v)) return false;
  a.stock[u] -= a.lot;
  b.stock[u] += a.lot;
  b.stock[v] -= a.lot;
  a.stock[v] += a.lot;
  a.refresh();
  b.refresh();
  return true;
}

class ResourceModel {
  static studyEdges(n) {
    const h = Math.min(Math.floor(n / 2) - 1, Math.max(1, Math.round(n / 10)));
    const edges = [];
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) if (Math.min(j - i, n - j + i) > h) edges.push([i, j]);
    return edges;
  }
  constructor(c, edges = ResourceModel.studyEdges(c.nodes)) {
    this.c = { ...c };
    this.lot = c.fractional ? c.resources : 1;
    this.ids = range(c.resources);
    this.options = this.ids.map((i) => this.ids.filter((j) => j !== i));
    this.pairs = stream(c.seed + 101);
    this.policy = stream(c.seed + 202);
    this.noise = stream(c.seed + 303);
    this.control = stream(c.seed + 404);
    const stocks = stream(c.seed),
      fractions = stream(c.seed + 505);
    this.nodes = range(c.nodes).map(() => {
      const offsets = this.ids.slice();
      for (let i = offsets.length - 1; i > 0; i--) {
        const j = Math.floor(fractions() * (i + 1));
        [offsets[i], offsets[j]] = [offsets[j], offsets[i]];
      }
      return new ResourceNode(
        offsets.map((f) => Math.floor(stocks() * (c.maximum + 1)) * this.lot + (c.fractional ? f : 0)),
        this.lot,
      );
    });
    this.silent = this.nodes.map((a) => new ResourceNode(a.stock, this.lot));
    this.edges = edges.map(([i, j]) => [Math.min(i, j), Math.max(i, j)]);
    const trained = new Set(this.edges.map(([i, j]) => i * c.nodes + j));
    this.held = new Set();
    for (let i = 0; i < c.nodes; i++)
      for (let j = i + 1; j < c.nodes; j++) if (!trained.has(i * c.nodes + j)) this.held.add(i * c.nodes + j);
    this.count = this.trades = this.messages = this.controlTrades = 0;
    this.last = null;
  }
  advance(n) {
    if (!this.edges.length) return;
    const c = this.c;
    for (let t = 0; t < n; t++) {
      const [i, j] = pick(this.edges, this.pairs),
        a = this.nodes[i],
        b = this.nodes[j];
      const left = this.silent[i],
        right = this.silent[j];
      if (exchange(left, right, left.offer(null, c, this.control), right.offer(null, c, this.control)))
        this.controlTrades++;
      const x = a.send(c, this.policy),
        y = b.send(c, this.policy);
      const rx = channel(y, c, this.noise),
        ry = channel(x, c, this.noise);
      const u = a.offer(rx, c, this.policy),
        v = b.offer(ry, c, this.policy);
      const an = a.need,
        bn = b.need,
        av = a.value,
        bv = b.value;
      const done = exchange(a, b, u, v);
      a.learn(an, a.value - av, x, rx, u, j);
      b.learn(bn, b.value - bv, y, ry, v, i);
      this.trades += Number(done);
      this.messages += Number(x !== null) + Number(y !== null);
      this.count++;
      if (t === n - 1) this.last = { i, j, an, bn, x, y, rx, ry, u, v, done, av, bv };
    }
  }
  // Balanced test states: each possible need, all other resources available.
  measure() {
    const c = this.c,
      rng = stream(c.seed + 606 + this.count);
    let hits = 0,
      shuffled = 0,
      fresh = 0,
      tests = 0,
      freshTests = 0;
    for (const [i, a] of this.nodes.entries())
      for (const [j, b] of this.nodes.entries()) {
        if (i === j) continue;
        const unseen = this.held.has(Math.min(i, j) * c.nodes + Math.max(i, j));
        const words = this.ids.map((d) => channel(a.send(c, rng, d, false), c, rng));
        const active = this.ids.filter((d) => words[d] !== null);
        for (const r of this.ids) {
          const actions = words.map((w) => b.offer(w, c, rng, this.options[r], false));
          for (const d of this.options[r]) {
            const correct = Number(actions[d] === d);
            hits += correct;
            tests++;
            if (unseen) {
              fresh += correct;
              freshTests++;
            }
            shuffled +=
              words[d] === null ? correct : active.reduce((s, k) => s + Number(actions[k] === d), 0) / active.length;
          }
        }
      }
    const gain = (nodes) => nodes.reduce((s, a) => s + a.value - a.initial, 0) / this.lot;
    const available = this.edges.filter(
      ([i, j]) =>
        this.nodes[i].options.includes(this.nodes[j].need) && this.nodes[j].options.includes(this.nodes[i].need),
    ).length;
    return {
      steps: this.count,
      trades: this.trades,
      control: this.controlTrades,
      gain: gain(this.nodes),
      silentGain: gain(this.silent),
      accuracy: hits / tests,
      unseen: freshTests ? fresh / freshTests : null,
      shuffled: shuffled / tests,
      available,
      changed: this.nodes.filter((a) => a.changes).length,
    };
  }
}
if (typeof module !== 'undefined') module.exports = { ResourceModel, ResourceNode, exchange, hamming };
