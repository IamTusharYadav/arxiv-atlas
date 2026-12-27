import { useEffect, useRef, useState } from "react";
import {
  finishJob,
  friendly,
  getFollowUpJob,
  getJob,
  postFollowUp,
  postQuery,
  type QueryResult,
  type TraceStep,
} from "./api";
import { citedIds, CitedMarkdown } from "./citations";
import CiteMark from "./CiteMark";
import SearchForm from "./SearchForm";
import { askStage } from "./stages";

// What the reader is looking at when they ask.
export interface Scope {
  name: string; // fits "Ask about ..."
  paperIds: string[];
  selected: string | null;
  screen: string;
}

interface Turn {
  question: string;
  everywhere: boolean; // searched the whole collection, not just the screen
  status: string; // what is happening while there is no answer yet
  answer?: string;
  error?: string;
  covered?: boolean;
  read?: string; // set when only some of the papers on screen were read
  standalone?: string;
}

// The API's limits on what one question may carry.
const MAX_TEXT = 6000;
const MAX_PAPERS = 200;
const MAX_HISTORY = 3;

// A crowded screen is only partly read, and the answer should say so.
function readNote(trace: TraceStep[]): string | undefined {
  const m = trace.find((s) => s.step === "select")?.summary.match(/^(\d+) of (\d+)/);
  if (!m || m[1] === m[2]) return undefined;
  return `From the ${m[1]} papers closest to your question, out of ${m[2]} on screen`;
}

// Asks about whatever is on screen. The conversation lives here and nowhere else, so it is gone
// when the page is.
export default function FollowUp({
  scope,
  numbers,
  titleOf,
  onPick,
  onHover,
  onLight,
  onFound,
}: {
  scope: Scope;
  numbers: Map<string, number>; // citation numbers already used on the page
  titleOf: (id: string) => string | undefined;
  onPick: (id: string) => void;
  onHover: (id: string | null) => void;
  onLight: (ids: string[]) => void; // the papers an answer rests on
  onFound: (result: QueryResult) => void; // a search of everything brought these in
}) {
  const [text, setText] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [open, setOpen] = useState(true);
  const alive = useRef(true);
  const thread = useRef<HTMLDivElement>(null);
  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);

  const last = turns[turns.length - 1];
  const busy = last !== undefined && last.answer === undefined && last.error === undefined;

  // A new question, and then its answer, starts at the top of the panel.
  useEffect(() => {
    const el = thread.current?.querySelector<HTMLElement>(".turn:last-of-type");
    if (el) thread.current!.scrollTop = el.offsetTop - 16;
  }, [turns.length, busy, open]);

  const all = [...numbers.keys()];
  for (const id of citedIds(turns.map((t) => t.answer ?? ""))) if (!numbers.has(id)) all.push(id);

  async function ask(question: string, everywhere = false) {
    if (!question || busy) return;
    const update = (change: Partial<Turn>) =>
      setTurns((now) => [...now.slice(0, -1), { ...now[now.length - 1], ...change }]);
    const history = turns
      .filter((t) => t.answer)
      .slice(-MAX_HISTORY)
      .map((t) => ({ question: t.question, answer: t.answer!.slice(0, MAX_TEXT) }));
    setOpen(true);
    setTurns([
      ...turns.filter((t) => t.error === undefined),
      { question, everywhere, status: everywhere ? "Reading your question" : "Reading these papers" },
    ]);
    const watch = (onProgress: Parameters<typeof finishJob>[2]["onProgress"]) => ({
      alive: () => alive.current,
      onProgress,
    });
    try {
      let answer: string;
      if (everywhere) {
        const result = await finishJob(
          await postQuery(question),
          getJob,
          watch((steps) => update({ status: askStage(steps, null).title })),
        );
        if (!result) return;
        answer = result.brief;
        onFound(result);
        update({ answer });
      } else {
        const result = await finishJob(
          await postFollowUp({
            question,
            paper_ids: scope.paperIds.slice(0, MAX_PAPERS),
            selected: scope.selected,
            screen: scope.screen.slice(0, MAX_TEXT),
            history,
          }),
          getFollowUpJob,
          watch(() => {}),
        );
        if (!result) return;
        answer = result.answer;
        update({
          answer,
          covered: result.covered,
          standalone: result.standalone_question,
          read: readNote(result.trace),
        });
      }
      onLight(citedIds([answer]));
    } catch (err) {
      if (alive.current) update({ error: friendly(err) });
    }
  }

  return (
    <aside className="followup" aria-label="Follow-up questions">
      {turns.length > 0 && (
        <button type="button" className="link" aria-expanded={open} onClick={() => setOpen(!open)}>
          {open ? "Hide answers" : `Show ${turns.length === 1 ? "the answer" : `${turns.length} answers`}`}
        </button>
      )}
      {open && turns.length > 0 && (
        <div className="thread" ref={thread} role="log" tabIndex={0} aria-label="Conversation">
          {turns.map((t, i) => (
            <section
              key={i}
              className="turn"
              onMouseEnter={() => t.answer && onLight(citedIds([t.answer]))}
            >
              <h2>{t.question}</h2>
              {t.answer !== undefined ? (
                <>
                  <div className="prose">
                    <CitedMarkdown
                      render={(id) => (
                        <CiteMark
                          id={id}
                          number={all.indexOf(id) + 1}
                          title={titleOf(id)}
                          onPick={onPick}
                          onHover={onHover}
                        />
                      )}
                    >
                      {t.answer}
                    </CitedMarkdown>
                  </div>
                  <p className="hint">
                    {t.everywhere ? "From a search of all papers" : (t.read ?? "From the papers on screen")}
                  </p>
                </>
              ) : t.error !== undefined ? (
                <p className="failed">{t.error}</p>
              ) : (
                <p className="hint working">{t.status}</p>
              )}
              {t === last && !busy && (
                <div className="card-actions">
                  {t.error !== undefined && (
                    <button
                      type="button"
                      className="btn quiet"
                      onClick={() => void ask(t.question, t.everywhere)}
                    >
                      Try again
                    </button>
                  )}
                  {t.answer !== undefined && citedIds([t.answer]).length > 1 && (
                    <button
                      type="button"
                      className="btn quiet"
                      onClick={() => void ask("Compare the papers you just cited")}
                    >
                      Compare them
                    </button>
                  )}
                  {t.answer !== undefined && !t.everywhere && (
                    <button
                      type="button"
                      className={t.covered ? "btn quiet" : "btn"}
                      onClick={() => void ask(t.standalone || t.question, true)}
                    >
                      Search all papers
                    </button>
                  )}
                </div>
              )}
            </section>
          ))}
        </div>
      )}
      <SearchForm
        mode="followup"
        placeholder={`Ask about ${scope.name}`}
        value={text}
        onChange={setText}
        onSubmit={() => {
          if (busy || !text.trim()) return;
          setText("");
          void ask(text.trim());
        }}
        busy={busy}
      />
    </aside>
  );
}
