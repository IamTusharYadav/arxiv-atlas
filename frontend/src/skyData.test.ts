import { expect, it } from "vitest";
import { citedIds } from "./citations";
import { SAVED_MAP } from "./demo";
import { bridges, fromLandscape, withFound } from "./skyData";

const { result } = SAVED_MAP;
const map = fromLandscape(result);

it("puts every paper of a landscape in its direction", () => {
  expect(map.papers).toHaveLength(result.directions.reduce((n, d) => n + d.papers.length, 0));
  expect(new Set(map.papers.map((p) => p.cluster)).size).toBe(result.directions.length);
});

it("counts every link between directions exactly once", () => {
  const home = new Map(map.papers.map((p) => [p.id, p.cluster]));
  const crossing = result.links.filter((l) => home.get(l.source) !== home.get(l.target));
  const found = bridges(result);
  expect(found.reduce((n, b) => n + b.count, 0)).toBe(crossing.length);
  expect(found.map((b) => b.count)).toEqual(found.map((b) => b.count).sort((a, b) => b - a));
  for (const b of found) {
    expect(b.pair[0]).toBeLessThan(b.pair[1]);
    // The closest titles are listed in the same order as the pair.
    b.closest.forEach((title, i) =>
      expect(map.papers.find((p) => p.title === title)?.cluster).toBe(b.pair[i]),
    );
  }
});

it("numbers citations by first appearance", () => {
  expect(citedIds(["a [2601.00002, 2601.00001]", "b [2601.00001] [2601.00003]"])).toEqual([
    "2601.00002",
    "2601.00001",
    "2601.00003",
  ]);
});

it("adds searched papers as one new constellation and leaves the map alone", () => {
  const paper = (arxiv_id: string) => ({ arxiv_id, title: "T", primary_category: "cs.CL", score: 9 });
  const known = map.papers[0].id;
  const link = { source: known, target: "2601.99999", weight: 0.8 };
  const answer = {
    brief: "",
    papers: [paper(known), paper("2601.99999")],
    links: [link, { ...link, source: link.target, target: link.source }],
    trace: [],
    cost_usd: 0,
    cached: false,
    partial: false,
  };
  const wider = withFound(map, [answer, answer]);
  expect(wider.papers.slice(0, map.papers.length)).toEqual(map.papers);
  expect(wider.papers.slice(map.papers.length)).toMatchObject([
    { id: "2601.99999", cluster: map.clusters },
  ]);
  expect(wider.links).toHaveLength(map.links.length + 1);
  expect(withFound(map, [{ ...answer, papers: [paper(known)] }])).toBe(map);
});
