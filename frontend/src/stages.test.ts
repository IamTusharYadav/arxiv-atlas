import { expect, it } from "vitest";
import { askStage, directionNames, directionTotal, mapStage } from "./stages";

const run = [
  { step: "planner", summary: "4 subqueries" },
  { step: "retriever", summary: "100 candidates from 4 subqueries" },
  { step: "cluster", summary: "100 papers grouped into 2 candidate directions" },
  { step: "direction", summary: "Pruning" },
  { step: "direction", summary: "Routing" },
];

it("walks a map run through its stages", () => {
  const titles = run.map((_, i) => mapStage(run.slice(0, i), null).title);
  expect(titles).toEqual([
    "Reading your topic",
    "Finding papers",
    "Finding the directions",
    "Naming the directions",
    "Naming the directions",
  ]);
  expect(mapStage(run, null).title).toBe("Writing the overview");
  expect(mapStage(run.slice(0, 4), null).detail).toBe("1 of 2 so far");
  expect(mapStage(run.slice(0, 1), 156515).detail).toBe("Searching 156,515 abstracts");
});

it("reads the directions out of the progress", () => {
  expect(directionTotal(run)).toBe(2);
  expect(directionTotal([])).toBeNull();
  expect(directionNames(run)).toEqual(["Pruning", "Routing"]);
});

it("says when an answer needs another round of evidence", () => {
  const check = (summary: string) => askStage([{ step: "check", summary }], null).title;
  expect(check("sufficient")).toBe("Writing the answer");
  expect(check("needs more evidence")).toBe("Looking for more evidence");
  expect(askStage([{ step: "something new", summary: "" }], null).title).toBeTruthy();
});
