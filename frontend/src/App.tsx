import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import AnswerReader from "./AnswerReader";
import {
  ApiError,
  getJob,
  getLandscapeJob,
  getStatus,
  postLandscape,
  postQuery,
  type JobStatus,
  type LandscapeResult,
  type PostOutcome,
  type ProgressStep,
  type QueryResult,
} from "./api";
import { closestDemo, SAVED_MAP } from "./demo";
import Landing from "./Landing";
import MapReader from "./MapReader";
import type { Mode } from "./SearchForm";
import type { Sky, SkyFrame } from "./sky";
import { answerGraph, fromGraph, fromLandscape } from "./skyData";
import SkyStage from "./SkyStage";
import { askStage, directionNames, directionTotal, mapStage } from "./stages";
import StatusPage from "./StatusPage";

const POLL_MS = 2500;
// A few network blips are survivable; a run of them means the API is gone, so stop burning
// the poll loop. The server itself reports a dead worker after 900s of silence.
const MAX_POLL_FAILURES = 5;

type Found =
  | { kind: "map"; result: LandscapeResult; note?: string }
  | { kind: "answer"; result: QueryResult; question: string; note?: string };

type Phase =
  | { kind: "idle" }
  | { kind: "working"; progress: ProgressStep[] }
  | { kind: "drawing"; found: Found } // the result is here and its stars are finding their places
  | { kind: "reading"; found: Found }
  | { kind: "stopped"; title: string; message: string; retry: boolean };

const SAVED_DATE = new Date(`${SAVED_MAP.captured}T00:00`).toLocaleDateString("en", {
  day: "numeric",
  month: "long",
  year: "numeric",
});
const SAVED: Found = {
  kind: "map",
  result: SAVED_MAP.result,
  note: `A saved map from ${SAVED_DATE}, not a live run`,
};

const skyOf = (found: Found) =>
  found.kind === "map" ? fromLandscape(found.result) : fromGraph(answerGraph(found.result));

// The URL hash is the whole router: one extra view, deep-linkable, browser back works, and no
// router dependency for it.
function useHashView(): string {
  const [hash, setHash] = useState(() => window.location.hash);
  useEffect(() => {
    const onHash = () => setHash(window.location.hash);
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);
  return hash;
}

export default function App() {
  const [mode, setMode] = useState<Mode>("map");
  const [text, setText] = useState("");
  const [asked, setAsked] = useState(""); // what the current run was started with
  const [phase, setPhase] = useState<Phase>({ kind: "idle" });
  const [corpus, setCorpus] = useState<number | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [startAt, setStartAt] = useState<{ direction: number } | null>(null);
  const [sky, setSky] = useState<Sky | null>(null);
  const onStatus = useHashView() === "#status";
  // Bumped whenever a run is started or abandoned, so an older poll loop stops writing state.
  const run = useRef(0);
  const startedAt = useRef(0);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    getStatus()
      .then((s) => setCorpus(s.corpus_size))
      .catch(() => setCorpus(null)); // a detail in the header; the page works without it
  }, []);

  // "/" focuses the search box from anywhere except another text field.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "/" || e.ctrlKey || e.metaKey || e.altKey || !inputRef.current) return;
      if (e.target instanceof HTMLElement && e.target.closest("input, textarea")) return;
      e.preventDefault();
      inputRef.current.focus();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const progress = phase.kind === "working" ? phase.progress : null;
  const found = phase.kind === "drawing" || phase.kind === "reading" ? phase.found : null;

  // The sky follows the phase.
  useEffect(() => {
    if (!sky) return;
    if (phase.kind === "idle") sky.show(fromLandscape(SAVED_MAP.result));
    if (phase.kind === "working") sky.scatter();
    // On the kind alone: progress updates must not scatter the stars again.
  }, [sky, phase.kind]);

  const drawing = phase.kind === "drawing" ? phase.found : null;
  useEffect(() => {
    if (!sky || !drawing) return;
    const wait = sky.show(skyOf(drawing), true);
    const timer = setTimeout(() => setPhase({ kind: "reading", found: drawing }), wait);
    return () => clearTimeout(timer);
  }, [sky, drawing]);

  // While a search runs the sky shows what it has found so far: as many lit stars as there are
  // papers, and a constellation for each direction as it gets its name.
  useEffect(() => {
    if (!sky || !progress) return;
    const latest = progress.filter((s) => s.step === "retriever" || s.step === "reranker").pop();
    const papers = Number(latest?.summary.match(/\d+/)?.[0] ?? 0);
    if (papers) sky.lit = Math.min(papers / 100, 1);
    const total = directionTotal(progress);
    if (total) {
      let fresh = 0;
      directionNames(progress).forEach((_, i) => {
        if (sky.gather(i, total, fresh)) fresh += 1;
      });
    }
  }, [sky, progress]);

  const frame: SkyFrame =
    phase.kind === "idle" ? "landing" : phase.kind === "reading" ? "read" : "waiting";
  useEffect(() => {
    if (sky) sky.frame = frame;
  }, [sky, frame]);

  const names = useMemo(() => {
    if (progress) return directionNames(progress);
    if (phase.kind === "idle") return SAVED_MAP.result.directions.map((d) => d.name);
    return found?.kind === "map" ? found.result.directions.map((d) => d.name) : [];
  }, [phase.kind, progress, found]);

  const home = () => {
    run.current += 1;
    setSelected(null);
    setText("");
    setPhase({ kind: "idle" });
    window.scrollTo(0, 0);
  };
  const openSaved = () => {
    run.current += 1;
    setMode("map");
    setStartAt(null);
    setPhase({ kind: "reading", found: SAVED });
  };

  async function submit(given?: string) {
    const q = (given ?? text).trim();
    if (!q) return;
    const id = ++run.current;
    startedAt.current = Date.now();
    setAsked(q);
    setSelected(null);
    setStartAt(null);
    setPhase({ kind: "working", progress: [] });
    try {
      if (mode === "map") {
        const result = await drive(id, await postLandscape(q), getLandscapeJob);
        if (!result) return;
        if (result.declined) {
          setPhase({
            kind: "stopped",
            title: "No map for this one",
            message: result.overview,
            retry: false,
          });
          return;
        }
        const note = result.cached ? "Reused from a recent run on a very similar topic" : undefined;
        setPhase({ kind: "drawing", found: { kind: "map", result, note } });
      } else {
        const result = await drive(id, await postQuery(q), getJob);
        if (!result) return;
        const note = result.cached ? "Reused from a recent, very similar question" : undefined;
        setPhase({ kind: "drawing", found: { kind: "answer", result, question: q, note } });
      }
    } catch (err) {
      if (id !== run.current) return;
      // 503 is the agent declining: the daily cap (the drain backstop), an exhausted loop, or
      // a worker that could not start. Questions have saved answers to fall back on; maps say so.
      if (err instanceof ApiError && err.status === 503 && mode === "ask") {
        const demo = closestDemo(q);
        const same = demo.question.toLowerCase() === q.toLowerCase();
        setPhase({
          kind: "drawing",
          found: {
            kind: "answer",
            result: demo.result,
            question: demo.question,
            note: same
              ? "Live answers are paused right now, so this is a saved answer to your question."
              : `Live answers are paused right now. This is a saved answer to a different question than yours, which was: ${q}`,
          },
        });
        return;
      }
      setPhase({ kind: "stopped", title: "That did not work", message: friendly(err), retry: true });
    }
  }

  // Polls a job to its end. Returns null when the run was abandoned meanwhile.
  async function drive<T>(
    id: number,
    outcome: PostOutcome<T>,
    get: (jobId: string) => Promise<JobStatus<T>>,
  ): Promise<T | null> {
    if (id !== run.current) return null;
    if (outcome.kind === "done") return outcome.result;
    let failures = 0;
    for (;;) {
      await sleep(POLL_MS);
      if (id !== run.current) return null;
      let job;
      try {
        job = await get(outcome.jobId);
        failures = 0;
      } catch (err) {
        if (++failures >= MAX_POLL_FAILURES) throw err;
        continue;
      }
      if (id !== run.current) return null;
      if (job.status === "done" && job.result) return job.result;
      if (job.status === "error") throw new Error(job.error ?? "The run failed.");
      setPhase({ kind: "working", progress: job.progress });
    }
  }

  const select = useCallback((id: string | null) => setSelected(id), []);
  const stage = progress && (mode === "map" ? mapStage : askStage)(progress, corpus);

  return (
    <>
      <SkyStage
        onReady={setSky}
        frame={frame}
        names={names}
        onName={(direction) => {
          if (phase.kind === "idle") openSaved();
          setSelected(null);
          setStartAt({ direction });
        }}
        onPaper={(id) => {
          if (id && phase.kind === "idle") openSaved();
          setSelected(id);
        }}
      />
      <header className="topbar" data-reading={phase.kind === "reading" || undefined}>
        <a className="brand" href="#" onClick={home}>
          ArXiv Atlas
        </a>
        {!onStatus && phase.kind !== "idle" && (
          <button type="button" className="link" onClick={home}>
            New search
          </button>
        )}
        {(onStatus || found?.kind !== "map") && (
          <nav>
            {corpus !== null && <span>{corpus.toLocaleString("en")} papers</span>}
            {onStatus ? <a href="#">Back to search</a> : <a href="#status">Status</a>}
          </nav>
        )}
      </header>

      {onStatus ? (
        <main className="page">
          <StatusPage />
        </main>
      ) : (
        <>
          {phase.kind === "idle" && (
            <Landing
              mode={mode}
              onMode={(m) => {
                setMode(m);
                inputRef.current?.focus();
              }}
              value={text}
              onChange={setText}
              onSubmit={(given) => void submit(given)}
              onOpenSaved={openSaved}
              inputRef={inputRef}
            />
          )}
          {(stage || drawing) && (
            <main className="waiting">
              <p className="asked">{asked}</p>
              <div role="status">
                <h1>{stage ? stage.title : "Drawing it together"}</h1>
                <p>{stage ? stage.detail : "Joining papers with similar abstracts"}</p>
              </div>
              <div className="waiting-foot">
                {stage ? (
                  <Elapsed since={startedAt.current} />
                ) : (
                  <button
                    type="button"
                    className="link"
                    onClick={() => {
                      sky?.finish();
                      if (drawing) setPhase({ kind: "reading", found: drawing });
                    }}
                  >
                    Skip
                  </button>
                )}
              </div>
            </main>
          )}
          {phase.kind === "stopped" && (
            <main className="waiting" role="alert">
              <p className="asked">{asked}</p>
              <h1>{phase.title}</h1>
              <p>{phase.message}</p>
              <div className="waiting-foot">
                {phase.retry && (
                  <button type="button" className="btn" onClick={() => void submit(asked)}>
                    Try again
                  </button>
                )}
                <button type="button" className={phase.retry ? "btn quiet" : "btn"} onClick={home}>
                  New search
                </button>
              </div>
            </main>
          )}
          {sky && phase.kind === "reading" && phase.found.kind === "map" && (
            <MapReader
              sky={sky}
              result={phase.found.result}
              note={phase.found.note}
              selected={selected}
              onSelect={select}
              startAt={startAt}
            />
          )}
          {sky && phase.kind === "reading" && phase.found.kind === "answer" && (
            <AnswerReader
              sky={sky}
              question={phase.found.question}
              result={phase.found.result}
              note={phase.found.note}
              selected={selected}
              onSelect={select}
            />
          )}
        </>
      )}
    </>
  );
}

function Elapsed({ since }: { since: number }) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, []);
  return <span className="elapsed">{Math.max(0, Math.round((now - since) / 1000))}s</span>;
}

function friendly(err: unknown): string {
  if (err instanceof ApiError && err.status === 429) {
    const wait = err.retryAfterS ? ` Try again in ${err.retryAfterS}s.` : "";
    return `Too many searches at once.${wait}`;
  }
  // fetch reports a network failure as a TypeError, whose message means nothing to a reader.
  if (err instanceof Error && !(err instanceof TypeError)) return err.message;
  return "Could not reach the server.";
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}
