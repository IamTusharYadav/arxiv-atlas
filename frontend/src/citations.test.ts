import { expect, it } from "vitest";
import { glue, linkIds } from "./citations";

const link = (id: string) => `[\\[${id}\\]](https://arxiv.org/abs/${id})`;

it("links a single citation", () => {
  expect(linkIds("x [2512.24565].")).toBe(`x ${link("2512.24565")}.`);
});

it("links every id in a grouped citation", () => {
  expect(linkIds("x [2601.19927, 2601.02170v2]")).toBe(
    `x ${link("2601.19927")}${link("2601.02170v2")}`,
  );
});

it("leaves other brackets alone", () => {
  expect(linkIds("[see 2512.24565] [1]")).toBe("[see 2512.24565] [1]");
});

it("glues markers to the word before them, and only markers", () => {
  expect(glue("attention [2601.17334] [2512.03377], and [this]")).toBe(
    "attention\u2060[2601.17334]\u2060[2512.03377]\u2060, and [this]",
  );
});
