import type { LandscapeResult, QueryResult } from "./api";
import type { GraphData } from "./graphMerge";
import { categoryColor, STAR_COLORS } from "./palette";
import type { SkyMap } from "./sky";

export const directionColor = (i: number) => STAR_COLORS[i % STAR_COLORS.length];

export function fromLandscape(result: LandscapeResult): SkyMap {
  return {
    clusters: result.directions.length,
    links: result.links,
    papers: result.directions.flatMap((d, cluster) =>
      d.papers.map((p) => ({
        id: p.arxiv_id,
        title: p.title,
        cluster,
        color: directionColor(cluster),
      })),
    ),
  };
}

export const answerGraph = (result: QueryResult): GraphData => ({
  nodes: result.papers.map((p) => ({ id: p.arxiv_id, title: p.title, category: p.primary_category })),
  links: result.links ?? [],
});

export function fromGraph({ nodes, links }: GraphData): SkyMap {
  return {
    clusters: 1,
    links,
    papers: nodes.map((n) => ({
      id: n.id,
      title: n.title,
      cluster: 0,
      color: categoryColor(n.category),
    })),
  };
}

export interface Bridge {
  pair: [number, number]; // direction indexes
  count: number;
  ids: Set<string>; // every paper at either end of a link
  closest: [string, string]; // titles of the most similar two papers
}

// Pairs of directions that share similar papers, most connected first.
export function bridges(result: LandscapeResult): Bridge[] {
  const papers = new Map(
    result.directions.flatMap((d, di) => d.papers.map((p) => [p.arxiv_id, { di, title: p.title }])),
  );
  const found = new Map<string, Bridge>();
  for (const l of [...result.links].sort((a, b) => b.weight - a.weight)) {
    let [a, b] = [papers.get(l.source), papers.get(l.target)];
    if (!a || !b || a.di === b.di) continue;
    if (a.di > b.di) [a, b] = [b, a];
    const key = `${a.di}|${b.di}`;
    // Links arrive strongest first, so the one that creates the bridge is the closest pair.
    const bridge = found.get(key) ?? {
      pair: [a.di, b.di],
      count: 0,
      ids: new Set(),
      closest: [a.title, b.title],
    };
    bridge.count += 1;
    bridge.ids.add(l.source).add(l.target);
    found.set(key, bridge);
  }
  return [...found.values()].sort((a, b) => b.count - a.count);
}
