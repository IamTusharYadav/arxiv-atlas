export interface Point {
  x: number;
  y: number;
}
export interface Body {
  id: string;
  cluster: number;
}
export interface Edge {
  source: string;
  target: string;
}

// Constellations sit on an ellipse, wide because the space beside the text usually is.
export function ringPoint(slot: number, count: number): Point {
  if (count <= 1) return { x: 0, y: 0 };
  const angle = Math.PI + (slot * 2 * Math.PI) / count;
  return { x: Math.cos(angle) * 365, y: Math.sin(angle) * 270 };
}

// Which cluster goes in each slot, so that clusters sharing the most links end up neighbours.
// ponytail: greedy chain, not the optimal ring; with at most six clusters it is close enough.
export function ringOrder(count: number, bodies: Body[], edges: Edge[]): number[] {
  const home = new Map(bodies.map((b) => [b.id, b.cluster]));
  const shared = Array.from({ length: count }, () => new Array<number>(count).fill(0));
  for (const e of edges) {
    const a = home.get(e.source);
    const b = home.get(e.target);
    if (a === undefined || b === undefined || a === b) continue;
    shared[a][b] += 1;
    shared[b][a] += 1;
  }
  const order = count > 0 ? [0] : [];
  while (order.length < count) {
    const last = order[order.length - 1];
    let best = -1;
    for (let i = 0; i < count; i++) {
      if (!order.includes(i) && (best < 0 || shared[last][i] > shared[last][best])) best = i;
    }
    order.push(best);
  }
  return order;
}

// A small force layout: papers are pulled to their cluster's home, linked papers together, and
// everything nearby apart. It is deterministic, so the same map always has the same shape.
// ponytail: O(n^2) per tick, about 100 papers per map; use a quadtree if maps grow past ~400.
export function settle(
  bodies: Body[],
  edges: Edge[],
  homes: Point[],
  gap = 34,
  start?: ReadonlyMap<string, Point>,
): Map<string, Point> {
  const nodes = bodies.map((b, i) => {
    const home = homes[b.cluster] ?? { x: 0, y: 0 };
    const from = start?.get(b.id);
    const reach = (20 + (i % 25) * 3) * (gap / 34);
    return {
      id: b.id,
      cluster: b.cluster,
      home,
      // Offsets by the golden angle spread the starting points without randomness.
      x: from?.x ?? home.x + Math.cos(i * 2.4) * reach,
      y: from?.y ?? home.y + Math.sin(i * 2.4) * reach,
      vx: 0,
      vy: 0,
    };
  });
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const pull = 70 * (gap / 34) ** 2;
  const range = 14000 * (gap / 34) ** 2;
  const TICKS = 260;
  for (let t = 0; t < TICKS; t++) {
    for (const n of nodes) {
      n.vx = (n.home.x - n.x) * 0.05;
      n.vy = (n.home.y - n.y) * 0.05;
    }
    for (const e of edges) {
      const a = byId.get(e.source);
      const b = byId.get(e.target);
      if (!a || !b) continue;
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const d = Math.hypot(dx, dy) || 1;
      const s = ((d - gap) / d) * (a.cluster === b.cluster ? 0.06 : 0.004);
      a.vx += dx * s;
      a.vy += dy * s;
      b.vx -= dx * s;
      b.vy -= dy * s;
    }
    for (let i = 0; i < nodes.length; i++) {
      for (let j = i + 1; j < nodes.length; j++) {
        const a = nodes[i];
        const b = nodes[j];
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const d2 = Math.max(dx * dx + dy * dy, 16);
        if (d2 > range) continue;
        const s = pull / d2;
        a.vx -= dx * s;
        a.vy -= dy * s;
        b.vx += dx * s;
        b.vy += dy * s;
      }
    }
    const cooling = 1 - t / TICKS;
    for (const n of nodes) {
      n.x += n.vx * cooling;
      n.y += n.vy * cooling;
    }
  }
  return new Map(nodes.map((n) => [n.id, { x: n.x, y: n.y }]));
}
