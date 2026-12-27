import { useEffect, useMemo, useRef, useState } from "react";
import { getGraph, type QueryResult } from "./api";
import { CitedMarkdown } from "./citations";
import CiteMark from "./CiteMark";
import FollowUp from "./FollowUp";
import { merge, NODE_CAP } from "./graphMerge";
import PaperCard from "./PaperCard";
import { categoryColor } from "./palette";
import type { Sky } from "./sky";
import { answerGraph, fromGraph } from "./skyData";
import TracePanel from "./TracePanel";

type Related = { kind: "idle" | "loading" } | { kind: "note"; text: string };

// An answer beside the papers it cites. Any paper can pull its closest relatives from the whole
// collection into the sky.
export default function AnswerReader({
  sky,
  question,
  result,
  note,
  selected,
  onSelect,
}: {
  sky: Sky;
  question: string;
  result: QueryResult;
  note?: string;
  selected: string | null;
  onSelect: (id: string | null) => void;
}) {
  const [graph, setGraph] = useState(() => answerGraph(result));
  const [related, setRelated] = useState<Related>({ kind: "idle" });
  const heading = useRef<HTMLHeadingElement>(null);
  const numbers = useMemo(
    () => new Map(result.papers.map((p, i) => [p.arxiv_id, i + 1])),
    [result],
  );

  useEffect(() => {
    window.scrollTo(0, 0);
    heading.current?.focus({ preventScroll: true });
  }, []);
  useEffect(() => {
    sky.selected = selected;
    sky.hovered = null; // the card may close under the pointer, which then never leaves it
    setRelated({ kind: "idle" });
  }, [sky, selected]);
  useEffect(
    () => () => {
      sky.view = {};
      sky.selected = sky.hovered = null;
    },
    [sky],
  );

  async function findRelated(id: string) {
    setRelated({ kind: "loading" });
    try {
      const { data, capped } = merge(graph, await getGraph(id));
      const added = data.nodes.length - graph.nodes.length;
      setGraph(data);
      sky.show(fromGraph(data));
      const full = capped ? ` The sky holds ${NODE_CAP} papers at most.` : "";
      setRelated({
        kind: "note",
        text: (added ? `Added ${added} related papers.` : "Nothing new is related to this one.") + full,
      });
    } catch {
      setRelated({ kind: "note", text: "Could not load related papers. Try again in a moment." });
    }
  }

  const hover = (id: string | null) => (sky.hovered = id);
  const pick = (id: string) => onSelect(id === selected ? null : id);
  const light = (ids: string[]) => {
    sky.view = ids.length ? { ids: new Set(ids) } : {};
  };
  const byId = new Map(graph.nodes.map((n) => [n.id, n]));

  // The brief usually opens with its own title, which then heads the page above the question.
  const own = result.brief.match(/^\s*#{1,3}\s+(.+?)\s*\n/);
  const picked = selected ? byId.get(selected) : undefined;

  return (
    <>
      <main className="reader answer">
        <section className="opening">
          <h1 ref={heading} tabIndex={-1}>
            {own ? own[1] : question}
          </h1>
          {own && <p className="asked">Question: {question}</p>}
          {note && <p className="note">{note}</p>}
          {result.partial && (
            <p className="note">
              This run stopped early, before a full answer was written. Below is the evidence it had
              gathered, grouped by paper.
            </p>
          )}
          <div className="prose">
            <CitedMarkdown
              render={(id) => (
                <CiteMark
                  id={id}
                  number={numbers.get(id) ?? 0}
                  title={byId.get(id)?.title}
                  onPick={pick}
                  onHover={hover}
                />
              )}
            >
              {own ? result.brief.slice(own[0].length) : result.brief}
            </CitedMarkdown>
          </div>
        </section>
        <section>
          <h2>Papers cited</h2>
          {graph.links.length > 0 && (
            <p className="hint">A line in the sky joins two papers with similar abstracts</p>
          )}
          <ol className="rows numbered">
            {result.papers.map((p) => (
              <li key={p.arxiv_id}>
                <button
                  type="button"
                  aria-pressed={selected === p.arxiv_id}
                  onClick={() => pick(p.arxiv_id)}
                  onMouseEnter={() => hover(p.arxiv_id)}
                  onMouseLeave={() => hover(null)}
                >
                  {p.title}
                  <span>
                    <span className="swatch" style={{ background: categoryColor(p.primary_category) }} />
                    {p.primary_category}
                  </span>
                </button>
              </li>
            ))}
          </ol>
        </section>
        <TracePanel trace={result.trace} what="answer" />
      </main>

      {picked && (
        <PaperCard
          paper={{ ...picked, color: categoryColor(picked.category) }}
          meta={`${picked.category}, ${numbers.has(picked.id) ? "cited in the answer" : "related, not cited"}`}
          joined={graph.links
            .filter((l) => l.source === selected || l.target === selected)
            .sort((a, b) => b.weight - a.weight)
            .slice(0, 6)
            .flatMap((l) => {
              const n = byId.get(l.source === selected ? l.target : l.source);
              return n ? [{ ...n, color: categoryColor(n.category) }] : [];
            })}
          onPick={onSelect}
          onHover={hover}
          onClose={() => onSelect(null)}
        >
          <button
            type="button"
            className="btn quiet"
            disabled={related.kind === "loading"}
            onClick={() => void findRelated(picked.id)}
          >
            {related.kind === "loading" ? "Looking" : "Find related"}
          </button>
          {related.kind === "note" && <p role="status">{related.text}</p>}
        </PaperCard>
      )}

      <FollowUp
        scope={{
          name: picked ? "this paper" : "this answer",
          paperIds: picked
            ? [
                picked.id,
                ...graph.links.flatMap((l) =>
                  l.source === picked.id ? [l.target] : l.target === picked.id ? [l.source] : [],
                ),
              ]
            : graph.nodes.map((n) => n.id),
          selected: picked?.id ?? null,
          screen: picked
            ? `Question: ${question}\nOpen paper: ${picked.title}`
            : `Question: ${question}\n${result.brief}`,
        }}
        numbers={numbers}
        titleOf={(id) => byId.get(id)?.title}
        onPick={pick}
        onHover={hover}
        onLight={light}
        onFound={(r) => {
          onSelect(null);
          const { data } = merge(graph, { center: "", nodes: r.papers, links: r.links ?? [] });
          setGraph(data);
          sky.show(fromGraph(data));
        }}
      />
    </>
  );
}
