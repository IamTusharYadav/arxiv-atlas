import type { ProgressStep } from "./api";

export interface Stage {
  title: string;
  detail: string;
}

const number = (steps: ProgressStep[], step: string, pattern: RegExp): number | null => {
  const summary = steps.filter((s) => s.step === step).pop()?.summary;
  const m = summary?.match(pattern);
  return m ? Number(m[1]) : null;
};

export const directionTotal = (steps: ProgressStep[]) => number(steps, "cluster", /into (\d+)/);
export const directionNames = (steps: ProgressStep[]) =>
  steps.filter((s) => s.step === "direction").map((s) => s.summary);

// A step is reported when it finishes, so each one is worded as what is happening next.
export function mapStage(steps: ProgressStep[], corpus: number | null): Stage {
  const last = steps[steps.length - 1]?.step;
  const papers = number(steps, "retriever", /^(\d+)/);
  const total = directionTotal(steps);
  const named = directionNames(steps).length;
  if (!last) return { title: "Reading your topic", detail: "Working out what to search for" };
  if (last === "planner") {
    return {
      title: "Finding papers",
      detail: corpus ? `Searching ${corpus.toLocaleString("en")} abstracts` : "Searching the abstracts",
    };
  }
  if (last === "retriever") {
    return {
      title: "Finding the directions",
      detail: papers ? `Sorting ${papers} papers by what they are about` : "Sorting the papers",
    };
  }
  if (last === "cluster" || (last === "direction" && total !== null && named < total)) {
    return {
      title: "Naming the directions",
      detail: total ? (named ? `${named} of ${total} so far` : `${total} groups to read`) : "Reading a sample of each",
    };
  }
  return { title: "Writing the overview", detail: "The last step before your map" };
}

export function askStage(steps: ProgressStep[], corpus: number | null): Stage {
  const last = steps[steps.length - 1];
  switch (last?.step) {
    case undefined:
      return { title: "Reading your question", detail: "Answers usually take 30 to 90 seconds" };
    case "planner":
      return {
        title: "Finding papers",
        detail: corpus ? `Searching ${corpus.toLocaleString("en")} abstracts` : "Searching the abstracts",
      };
    case "retriever": {
      const found = number(steps, "retriever", /^(\d+)/);
      return {
        title: "Choosing the best evidence",
        detail: found ? `Ranking ${found} papers` : "Ranking the papers",
      };
    }
    case "reranker":
      return { title: "Reading the papers", detail: "Pulling out what each one claims" };
    case "extractor":
      return { title: "Checking the evidence", detail: "Is it enough to answer you?" };
    case "check":
      return last.summary === "sufficient"
        ? { title: "Writing the answer", detail: "Every claim gets its source" }
        : { title: "Looking for more evidence", detail: "The first papers did not cover everything" };
    default:
      return { title: "Writing the answer", detail: "Every claim gets its source" };
  }
}
