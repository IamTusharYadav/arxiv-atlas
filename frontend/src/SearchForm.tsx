import type { Ref } from "react";

export type Mode = "map" | "ask";

const COPY: Record<Mode | "followup", { label: string; placeholder: string; action: string; max: number }> = {
  map: {
    label: "Research topic",
    placeholder: "Efficient inference for LLMs",
    action: "Map topic",
    max: 200,
  },
  ask: {
    label: "Research question",
    placeholder: "What limits long-context models?",
    action: "Get answer",
    max: 500,
  },
  followup: { label: "Follow-up question", placeholder: "", action: "Ask", max: 500 },
};

export default function SearchForm({
  mode,
  value,
  onChange,
  onSubmit,
  inputRef,
  placeholder,
  busy = false,
}: {
  mode: Mode | "followup";
  value: string;
  onChange: (value: string) => void;
  onSubmit: () => void;
  inputRef?: Ref<HTMLTextAreaElement>;
  placeholder?: string;
  busy?: boolean;
}) {
  const copy = COPY[mode];
  return (
    <form
      className="search"
      role={mode === "followup" ? undefined : "search"}
      onSubmit={(e) => {
        e.preventDefault();
        onSubmit();
      }}
    >
      <textarea
        ref={inputRef}
        rows={mode === "ask" ? 2 : 1}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={(e) => {
          // One field, so Enter submits; Shift+Enter still breaks a line, and an Enter that is
          // confirming an IME composition is left alone.
          if (e.key !== "Enter" || e.shiftKey || e.nativeEvent.isComposing) return;
          e.preventDefault();
          onSubmit();
        }}
        placeholder={placeholder ?? copy.placeholder}
        aria-label={copy.label}
        maxLength={copy.max}
      />
      <button type="submit" className="btn" disabled={busy || !value.trim()}>
        {copy.action}
      </button>
    </form>
  );
}
