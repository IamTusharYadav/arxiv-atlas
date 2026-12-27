// Categorical palette for research directions, fixed slot order, never cycled (k is capped
// at 6 server-side). Slots 1-3 are the app's category colors; all six steps validated per
// mode against the app surfaces with the dataviz six-checks script (worst adjacent CVD
// dE 9.1 light / 8.4 dark). Light steps 4-6 sit under 3:1 contrast on the light surface,
// the documented relief case: legends are always shown, every mark carries a tooltip, and
// the direction lists repeat the same data as text.
export const SERIES = {
  light: ["#2a78d6", "#008300", "#d55181", "#eda100", "#1baf7a", "#eb6834"],
  dark: ["#3987e5", "#008300", "#d55181", "#c98500", "#199e70", "#d95926"],
};

// One color per research direction, in fixed slot order and never cycled (the server caps
// directions at six). Checked against the sky with the dataviz validator over all pairs: worst
// color-blind dE 8.0, worst normal-vision dE 17. Every direction is also named where it is drawn,
// so color never carries the meaning alone.
export const STAR_COLORS = ["#3f8cff", "#5ccf70", "#ff8cc6", "#ffe066", "#9be7ff", "#f2693c"];

// An answer has no directions, so its papers are colored by arXiv category instead.
const CATEGORY_COLORS: Record<string, string> = {
  "cs.AI": STAR_COLORS[0],
  "cs.LG": STAR_COLORS[1],
  "cs.CL": STAR_COLORS[2],
};
export const categoryColor = (category: string) => CATEGORY_COLORS[category] ?? "#c8d0e0";

// Canvas cannot read CSS variables, so these repeat --bg, --text and --accent from index.css.
export const SKY = "#060a14";
export const INK = "#f1f3f8";
export const ACCENT = "#ffd48a";
export const LOOSE = "#dfe8ff"; // a star not yet sorted into a direction
