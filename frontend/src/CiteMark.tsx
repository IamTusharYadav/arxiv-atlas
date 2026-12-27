import { arxivUrl } from "./citations";

// A numbered citation. A plain click finds the paper in the sky; it stays a real link, so
// ctrl-click still opens the paper itself.
export default function CiteMark({
  id,
  number,
  title,
  onPick,
  onHover,
}: {
  id: string;
  number: number;
  title?: string; // absent when the paper is not in the sky, so there is nothing to pick
  onPick: (id: string) => void;
  onHover: (id: string | null) => void;
}) {
  return (
    <sup>
      <a
        className="cite"
        href={arxivUrl(id)}
        target="_blank"
        rel="noreferrer"
        title={title ?? id}
        aria-label={`Source ${number}: ${title ?? id}`}
        onMouseEnter={() => onHover(id)}
        onMouseLeave={() => onHover(null)}
        onClick={(e) => {
          if (!title || e.ctrlKey || e.metaKey || e.shiftKey) return;
          e.preventDefault();
          onPick(id);
        }}
      >
        {number}
      </a>
    </sup>
  );
}
