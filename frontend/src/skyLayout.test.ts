import { describe, expect, it } from "vitest";
import { ringOrder, ringPoint, settle, type Body } from "./skyLayout";

const bodies: Body[] = Array.from({ length: 40 }, (_, i) => ({ id: `p${i}`, cluster: i % 4 }));

describe("ringOrder", () => {
  it("puts linked clusters side by side and keeps every cluster once", () => {
    const order = ringOrder(4, bodies, [{ source: "p0", target: "p2" }]);
    expect(order.slice(0, 2)).toEqual([0, 2]);
    expect([...order].sort()).toEqual([0, 1, 2, 3]);
  });
  it("handles no clusters", () => {
    expect(ringOrder(0, [], [])).toEqual([]);
  });
});

describe("settle", () => {
  const homes = [0, 1, 2, 3].map((s) => ringPoint(s, 4));
  const at = settle(bodies, [{ source: "p0", target: "missing" }], homes);

  it("keeps each paper nearest its own cluster", () => {
    for (const b of bodies) {
      const p = at.get(b.id)!;
      const d = homes.map((h) => Math.hypot(h.x - p.x, h.y - p.y));
      expect(d.indexOf(Math.min(...d))).toBe(b.cluster);
    }
  });
  it("never stacks two papers on one spot", () => {
    const pts = [...at.values()];
    pts.forEach((a, i) =>
      pts.slice(i + 1).forEach((b) => expect(Math.hypot(a.x - b.x, a.y - b.y)).toBeGreaterThan(8)),
    );
  });
  it("gives the same map the same shape", () => {
    expect(settle(bodies, [], homes)).toEqual(settle(bodies, [], homes));
  });
});
