import type { Ref } from "react";

export type Mode = "map" | "ask";

const COPY: Record<Mode, { label: string; placeholder: string; action: string; max: number }> = {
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
};

export default function SearchForm({
  mode,
  value,
  onChange,
  onSubmit,
  inputRef,
}: {
  mode: Mode;
  value: string;
  onChange: (value: string) => void;
  onSubmit: () => void;
  inputRef: Ref<HTMLTextAreaElement>;
}) {
  const copy = COPY[mode];
  return (
    <form
      className="search"
      role="search"
      onSubmit={(e) => {
        e.preventDefault();
        onSubmit();
      }}
    >
      <textarea
        ref={inputRef}
        rows={mode === "map" ? 1 : 2}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={(e) => {
          // One field, so Enter submits; Shift+Enter still breaks a line, and an Enter that is
          // confirming an IME composition is left alone.
          if (e.key !== "Enter" || e.shiftKey || e.nativeEvent.isComposing) return;
          e.preventDefault();
          onSubmit();
        }}
        placeholder={copy.placeholder}
        aria-label={copy.label}
        maxLength={copy.max}
      />
      <button type="submit" className="btn" disabled={!value.trim()}>
        {copy.action}
      </button>
    </form>
  );
}
