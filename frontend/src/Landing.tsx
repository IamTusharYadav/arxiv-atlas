import type { Ref } from "react";
import { DEMO_RUNS, SAVED_MAP } from "./demo";
import SearchForm, { type Mode } from "./SearchForm";

const COPY = {
  map: {
    headline: "Every field has a shape",
    sub: "Name a research topic and watch it form from recent arXiv papers: the main directions, how they connect, and where to start reading.",
    other: "Ask a question instead",
    // Broad enough that every direction fills up.
    examples: [
      { label: "Efficient inference", text: "efficient inference for large language models" },
      { label: "Jailbreak defenses", text: "prompt injection and jailbreak defenses" },
      { label: "Fine-tuning", text: "parameter-efficient fine-tuning" },
    ],
  },
  ask: {
    headline: "Every claim has a source",
    sub: "Ask a question and get a short answer from recent arXiv papers, with each claim tied to the paper it came from.",
    other: "Map a topic instead",
    examples: [
      { label: "Tool-use benchmarks", text: DEMO_RUNS[0].question },
      { label: "Chain of thought or retrieval", text: DEMO_RUNS[1].question },
    ],
  },
};

export default function Landing({
  mode,
  onMode,
  value,
  onChange,
  onSubmit,
  onOpenSaved,
  inputRef,
}: {
  mode: Mode;
  onMode: (mode: Mode) => void;
  value: string;
  onChange: (value: string) => void;
  onSubmit: (text?: string) => void;
  onOpenSaved: () => void;
  inputRef: Ref<HTMLTextAreaElement>;
}) {
  const copy = COPY[mode];
  return (
    <>
      <main className="landing">
        <h1>{copy.headline}</h1>
        <p>{copy.sub}</p>
        <SearchForm
          mode={mode}
          value={value}
          onChange={onChange}
          onSubmit={() => onSubmit()}
          inputRef={inputRef}
        />
        <ul className="examples" aria-label="Examples">
          {copy.examples.map((e) => (
            <li key={e.label}>
              <button type="button" className="link" title={e.text} onClick={() => onSubmit(e.text)}>
                {e.label}
              </button>
            </li>
          ))}
        </ul>
        <button
          type="button"
          className="link other"
          onClick={() => onMode(mode === "map" ? "ask" : "map")}
        >
          {copy.other}
        </button>
      </main>
      <p className="saved-line">
        In the sky: {SAVED_MAP.result.topic}, a saved map.{" "}
        <button type="button" className="link" onClick={onOpenSaved}>
          Explore it
        </button>
      </p>
    </>
  );
}
