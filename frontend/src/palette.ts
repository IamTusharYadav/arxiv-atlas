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
