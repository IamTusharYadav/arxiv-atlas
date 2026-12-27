import { Fragment, type ReactNode } from "react";
import ReactMarkdown from "react-markdown";

// The agent cites papers by arXiv id in brackets: [2512.24565], or several at once as
// [2601.19927, 2601.02170]. Ids are always new-style and brackets are never used for anything
// else, so this one pattern catches every citation. A fresh regex per call keeps the global
// lastIndex from leaking between matchAll and replace.
const ID = "\\d{4}\\.\\d{4,5}(?:v\\d+)?";
const cite = () => new RegExp(`\\[(${ID}(?:\\s*[,;]\\s*${ID})*)\\]`, "g");
const idsIn = (group: string) => group.split(/\s*[,;]\s*/);

// Markers sit tight against the word they support: a word joiner replaces the space before each
// citation and sits before any punctuation after it, so neither can start a line alone.
export const glue = (text: string) =>
  text
    .replace(/\s*\[(?=\d{4}\.\d{4,5})/g, "\u2060[")
    .replace(/(\d{4}\.\d{4,5}(?:v\d+)?\])(?=[.,;:)])/g, "$1\u2060");

export type RenderCite = (id: string) => ReactNode;

export const arxivUrl = (id: string) => `https://arxiv.org/abs/${id}`;

// Every cited id in reading order, once each. A paper's place in this list is its number.
export function citedIds(texts: string[]): string[] {
  return [...new Set(texts.flatMap((t) => [...t.matchAll(cite())].flatMap((m) => idsIn(m[1]))))];
}

// For plain text: the text with each citation drawn by `render`.
export function withCitations(text: string, render: RenderCite): ReactNode {
  const glued = glue(text);
  const parts: ReactNode[] = [];
  let last = 0;
  for (const m of glued.matchAll(cite())) {
    parts.push(glued.slice(last, m.index));
    for (const id of idsIn(m[1])) {
      parts.push(<Fragment key={`${m.index}-${id}`}>{render(id)}</Fragment>);
    }
    last = m.index + m[0].length;
  }
  parts.push(glued.slice(last));
  return parts;
}

export function linkIds(markdown: string): string {
  return markdown.replace(cite(), (_m, group: string) =>
    idsIn(group)
      .map((id) => `[\\[${id}\\]](${arxivUrl(id)})`)
      .join(""),
  );
}

// For markdown: each citation becomes a link first, so the parser carries it through, and is
// then drawn by `render`. The page has its own title, so headings in the text start at h2.
export function CitedMarkdown({ children, render }: { children: string; render: RenderCite }) {
  return (
    <ReactMarkdown
      components={{
        h1: "h2",
        h3: "h2",
        h4: "h3",
        a: ({ href, children: kids }) => {
          const id = href?.match(new RegExp(`/abs/(${ID})$`))?.[1];
          if (id) return <>{render(id)}</>;
          return (
            <a href={href} target="_blank" rel="noreferrer">
              {kids}
            </a>
          );
        },
      }}
    >
      {linkIds(glue(children))}
    </ReactMarkdown>
  );
}
