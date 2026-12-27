import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import type { LandscapePaper, LandscapeResult, QueryResult } from "./api";
import { citedIds, CitedMarkdown, withCitations } from "./citations";
import CiteMark from "./CiteMark";
import FollowUp, { type Scope } from "./FollowUp";
import PaperCard from "./PaperCard";
import { INK } from "./palette";
import { isNarrow, type Sky, type SkyView } from "./sky";
import { bridges, directionColor, foundPapers, fromLandscape, withFound } from "./skyData";
import TracePanel from "./TracePanel";

const FIRST_PAPERS = 4;

const month = (iso: string) =>
  new Date(`${iso}-01T00:00`).toLocaleDateString("en", { month: "short", year: "numeric" });
const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;
const upperFirst = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

const scrollTo = (id: string) =>
  document.getElementById(id)?.scrollIntoView({
    behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth",
  });

// A finished map. The text scrolls on the left and the sky follows it: each section says what
// the camera should be looking at.
export default function MapReader({
  sky,
  result,
  note,
  selected,
  onSelect,
  startAt,
}: {
  sky: Sky;
  result: LandscapeResult;
  note?: string; // set when this is not a live run
  selected: string | null;
  onSelect: (id: string | null) => void;
  startAt: { direction: number } | null; // set by a click on a direction's name in the sky
}) {
  const [full, setFull] = useState(false);
  const [open, setOpen] = useState<Set<number>>(new Set()); // directions showing all papers
  const [over, setOver] = useState<SkyView | null>(null); // while pointing at a single item
  const [lit, setLit] = useState<string[]>([]); // papers behind the last follow-up answer
  const [found, setFound] = useState<QueryResult[]>([]); // follow-ups that searched everything
  const [at, setAt] = useState({ section: 0, routeAt: 0 });
  const main = useRef<HTMLElement>(null);
  const title = useRef<HTMLHeadingElement>(null);

  const papers = useMemo(
    () =>
      new Map(
        result.directions.flatMap((d, di) => d.papers.map((p) => [p.arxiv_id, { ...p, di }])),
      ),
    [result],
  );
  const joins = useMemo(() => bridges(result), [result]);
  const numbers = useMemo(() => {
    const ids = citedIds([
      result.overview,
      ...result.key_ideas,
      ...result.reading_order.map((r) => r.reason),
      ...result.directions.map((d) => d.problem),
      ...result.open_problems,
    ]);
    return new Map(ids.map((id, i) => [id, i + 1]));
  }, [result]);

  const sections = useMemo(() => {
    const all: { id: string; chapter?: string; view: SkyView; show: boolean }[] = [
      { id: "overview", chapter: "Overview", view: {}, show: true },
      {
        id: "start-here",
        chapter: "Start here",
        view: { route: result.reading_order.map((r) => r.arxiv_id) },
        show: result.reading_order.length > 0,
      },
      ...result.directions.map((_, i) => ({
        id: `direction-${i}`,
        chapter: i === 0 ? "Directions" : undefined,
        view: { focus: i },
        show: true,
      })),
      { id: "connections", chapter: "Connections", view: { cross: true }, show: joins.length > 0 },
      {
        id: "open-problems",
        chapter: "Open problems",
        view: { ids: new Set(citedIds(result.open_problems)) },
        show: result.open_problems.length > 0,
      },
    ];
    return all.filter((s) => s.show);
  }, [result, joins]);

  useEffect(() => {
    window.scrollTo(0, 0);
    title.current?.focus({ preventScroll: true });
  }, [result]);
  useEffect(() => {
    if (startAt) scrollTo(`direction-${startAt.direction}`);
  }, [startAt]);

  // Where the reader is: the last section whose heading has passed the reading line. It goes by
  // headings because sections start with a lot of empty space, and the sky should stay on what is
  // being read until the next part is really on screen.
  useEffect(() => {
    let queued = 0;
    const measure = () => {
      queued = 0;
      const passed = (selector: string, line: number) =>
        [...main.current!.querySelectorAll(selector)].filter(
          (el) => el.getBoundingClientRect().top < window.innerHeight * line,
        ).length - 1;
      const narrow = isNarrow();
      const page = document.documentElement;
      // A short last section can run out of page before its heading gets that far.
      const atEnd = window.scrollY > 0 && window.scrollY + window.innerHeight >= page.scrollHeight - 2;
      const section = atEnd
        ? sections.length - 1
        : Math.max(passed(":scope > section > :is(h1, h2)", narrow ? 0.7 : 0.45), 0);
      const routeAt = passed(".route > li", narrow ? 0.7 : 0.55);
      setAt((now) => (now.section === section && now.routeAt === routeAt ? now : { section, routeAt }));
    };
    const onScroll = () => (queued ||= requestAnimationFrame(measure));
    measure();
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onScroll);
    return () => {
      cancelAnimationFrame(queued);
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("resize", onScroll);
    };
  }, [sections]);

  useEffect(() => {
    const view = sections[at.section]?.view;
    // The camera stays in a direction only if everything the answer cites is in it.
    const inside = view?.focus !== undefined && lit.every((id) => papers.get(id)?.di === view.focus);
    const cited = lit.length > 0 && { ids: new Set(lit), focus: inside ? view.focus : undefined };
    sky.view = over ?? (cited || { ...view, routeAt: at.routeAt });
  }, [sky, over, lit, papers, sections, at]);
  useEffect(() => {
    if (found.length) sky.show(withFound(fromLandscape(result), found));
  }, [sky, result, found]);
  useEffect(() => {
    sky.selected = selected;
    sky.hovered = null; // the card may close under the pointer, which then never leaves it
  }, [sky, selected]);
  // Moving on to another section lets go of the picked and cited papers, or the camera would stay on it.
  const pickedIn = useRef(at.section);
  useEffect(() => {
    if (pickedIn.current !== at.section) {
      onSelect(null);
      setLit([]);
    }
    pickedIn.current = at.section;
  }, [at.section, onSelect]);
  useEffect(
    () => () => {
      sky.view = {};
      sky.selected = sky.hovered = null;
    },
    [sky],
  );

  const hover = (id: string | null) => (sky.hovered = id);
  const pick = (id: string) => onSelect(id === selected ? null : id);
  const cite = (id: string) => (
    <CiteMark
      id={id}
      number={numbers.get(id) ?? 0}
      title={papers.get(id)?.title}
      onPick={pick}
      onHover={hover}
    />
  );
  const row = (p: LandscapePaper) => (
    <li key={p.arxiv_id}>
      <button
        type="button"
        aria-pressed={selected === p.arxiv_id}
        onClick={() => pick(p.arxiv_id)}
        onMouseEnter={() => hover(p.arxiv_id)}
        onMouseLeave={() => hover(null)}
      >
        {p.title}
        <span>{month(p.published_month)}</span>
      </button>
    </li>
  );
  const name = (i: number) => (
    <span className="direction-name">
      <span className="swatch" style={{ background: directionColor(i) }} />
      {result.directions[i].name}
    </span>
  );

  // The first sentence is enough to start with; the rest is one click away.
  const lede = result.overview.match(/^.+?[.?!](?=\s+[A-Z])/s)?.[0] ?? result.overview;
  const picked = selected ? papers.get(selected) : undefined;
  const extras = new Map(foundPapers(found).map((p) => [p.arxiv_id, p]));
  const extra = selected && !picked ? extras.get(selected) : undefined;
  const titleOf = (id: string) => (papers.get(id) ?? extras.get(id))?.title;
  const joined = selected
    ? [...result.links, ...found.flatMap((r) => r.links ?? [])]
        .filter((l) => l.source === selected || l.target === selected)
        .sort((a, b) => b.weight - a.weight)
        .map((l) => (l.source === selected ? l.target : l.source))
        .filter((id, i, ids) => titleOf(id) && ids.indexOf(id) === i)
    : [];
  const colorOf = (id: string) => {
    const p = papers.get(id);
    return p ? directionColor(p.di) : INK;
  };

  const scope = ((): Scope => {
    const everything = [...papers.keys(), ...extras.keys()];
    if (selected && titleOf(selected)) {
      return {
        name: "this paper",
        paperIds: [selected, ...joined],
        selected,
        screen: `Map of: ${result.topic}\nOpen paper: ${titleOf(selected)}`,
      };
    }
    const about = (name: string, paperIds: string[], lines: string[]): Scope => ({
      name,
      paperIds,
      selected: null,
      screen: [`Map of: ${result.topic}`, ...lines].join("\n"),
    });
    const { id, view } = sections[at.section] ?? sections[0];
    if (view.focus !== undefined) {
      const d = result.directions[view.focus];
      return about("this direction", d.papers.map((p) => p.arxiv_id), [
        `Direction: ${d.name}`,
        d.problem,
      ]);
    }
    if (id === "start-here") {
      return about("this reading list", view.route!, [
        "Reading list, in order:",
        ...result.reading_order.map((r, i) => `${i + 1}. ${r.title} [${r.arxiv_id}]: ${r.reason}`),
      ]);
    }
    if (id === "connections") {
      return about("these connections", everything, [
        "Directions with closely related papers:",
        ...joins.map((b) => b.pair.map((i) => result.directions[i].name).join(" and ")),
      ]);
    }
    if (id === "open-problems") {
      return about("these open problems", everything, ["Open problems:", ...result.open_problems]);
    }
    return about("this map", everything, [
      result.overview,
      `Directions: ${result.directions.map((d) => d.name).join("; ")}`,
    ]);
  })();
  const chapter = sections.slice(0, at.section + 1).filter((s) => s.chapter).pop();

  return (
    <>
      <nav className="chapters" aria-label="Sections">
        {sections
          .filter((s) => s.chapter)
          .map((s) => (
            <button
              key={s.id}
              type="button"
              aria-current={s === chapter || undefined}
              onClick={() => scrollTo(s.id)}
            >
              {s.chapter}
            </button>
          ))}
      </nav>

      <main className="reader" ref={main}>
        <section id="overview" className="opening">
          <h1 ref={title} tabIndex={-1}>
            {upperFirst(result.topic)}
          </h1>
          {note && <p className="note">{note}</p>}
          <div className={full ? "prose" : "prose lede"}>
            <CitedMarkdown render={cite}>{full ? result.overview : lede}</CitedMarkdown>
            {full && result.key_ideas.length > 0 && (
              <>
                <h2>Key ideas</h2>
                <Points items={result.key_ideas} cite={cite} />
              </>
            )}
          </div>
          <button type="button" className="more" aria-expanded={full} onClick={() => setFull(!full)}>
            {full ? "Show less" : "Read the full summary"}
          </button>
          <p className="hint">
            {plural(papers.size, "paper")} in {plural(result.directions.length, "direction")}. A line
            joins two papers with similar abstracts, not a citation.
          </p>
        </section>

        {result.reading_order.length > 0 && (
          <section id="start-here">
            <h2>Start here</h2>
            <p className="hint">
              {plural(result.reading_order.length, "paper")}, in the order to read them
            </p>
            <ol className="route">
              {result.reading_order.map((r, i) => (
                <li key={r.arxiv_id} data-reached={i <= at.routeAt || undefined}>
                  <button
                    type="button"
                    onClick={() => pick(r.arxiv_id)}
                    onMouseEnter={() => hover(r.arxiv_id)}
                    onMouseLeave={() => hover(null)}
                  >
                    {r.title || r.arxiv_id}
                  </button>
                  <p>{withCitations(r.reason, cite)}</p>
                </li>
              ))}
            </ol>
          </section>
        )}

        {result.directions.map((d, i) => (
          <section key={d.name} id={`direction-${i}`} className="direction">
            <h2>{name(i)}</h2>
            <p className="body">{withCitations(d.problem, cite)}</p>
            <ul className="rows">{(open.has(i) ? d.papers : d.papers.slice(0, FIRST_PAPERS)).map(row)}</ul>
            {d.papers.length > FIRST_PAPERS && !open.has(i) && (
              <button type="button" className="more" onClick={() => setOpen(new Set(open).add(i))}>
                Show all {d.papers.length} papers
              </button>
            )}
          </section>
        ))}

        {joins.length > 0 && (
          <section id="connections">
            <h2>Where directions meet</h2>
            <p className="hint">Papers in different directions with closely related abstracts</p>
            <ul className="joins">
              {joins.map((b) => {
                const light = () => setOver({ ids: b.ids, pair: b.pair });
                return (
                  <li key={b.pair.join()}>
                    <button
                      type="button"
                      onClick={light}
                      onFocus={light}
                      onMouseEnter={light}
                      onBlur={() => setOver(null)}
                      onMouseLeave={() => setOver(null)}
                    >
                      {name(b.pair[0])}
                      {name(b.pair[1])}
                      <span className="body">
                        {plural(b.count, "link")}. Closest: {b.closest[0]} and {b.closest[1]}
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
          </section>
        )}

        {result.open_problems.length > 0 && (
          <section id="open-problems">
            <h2>Open problems</h2>
            <p className="hint">Gaps the papers themselves point to</p>
            <Points
              items={result.open_problems}
              cite={cite}
              onOver={(text) => setOver(text ? { ids: new Set(citedIds([text])) } : null)}
            />
          </section>
        )}
        <TracePanel trace={result.trace} what="map" />
      </main>

      {selected && (picked || extra) && (
        <PaperCard
          paper={{ id: selected, title: titleOf(selected)!, color: colorOf(selected) }}
          meta={
            picked
              ? `${result.directions[picked.di].name}, ${month(picked.published_month)}`
              : `${extra!.primary_category}, found by your question`
          }
          joined={joined
            .slice(0, 6)
            .map((id) => ({ id, title: titleOf(id)!, color: colorOf(id) }))}
          onPick={onSelect}
          onHover={hover}
          onClose={() => onSelect(null)}
        />
      )}

      <FollowUp
        scope={scope}
        numbers={numbers}
        titleOf={titleOf}
        onPick={pick}
        onHover={hover}
        onLight={setLit}
        onFound={(r) => {
          onSelect(null); // or the open card would keep the new stars in the dark
          setFound((now) => [...now, r]);
        }}
      />
    </>
  );
}

// The agent writes these as "Name: explanation [ids]". Setting the name apart makes the list
// scannable; a point without that shape is shown whole.
function Points({
  items,
  cite,
  onOver,
}: {
  items: string[];
  cite: (id: string) => ReactNode;
  onOver?: (item: string | null) => void;
}) {
  return (
    <ul className="points">
      {items.map((item) => {
        const m = item.match(/^([^:[\]]{3,80}):\s+(.+)$/s);
        return (
          <li key={item} onMouseEnter={() => onOver?.(item)} onMouseLeave={() => onOver?.(null)}>
            {m && <strong>{m[1]}</strong>}
            <p className="body">{withCitations(m ? m[2] : item, cite)}</p>
          </li>
        );
      })}
    </ul>
  );
}
