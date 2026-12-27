import { useEffect, useRef, type ReactNode } from "react";
import { arxivUrl } from "./citations";

export interface CardPaper {
  id: string;
  title: string;
  color: string;
}

// Details of the star that is picked: what it is, and which papers it is joined to.
export default function PaperCard({
  paper,
  meta,
  joined,
  onPick,
  onHover,
  onClose,
  children,
}: {
  paper: CardPaper;
  meta: string;
  joined: CardPaper[];
  onPick: (id: string) => void;
  onHover: (id: string | null) => void;
  onClose: () => void;
  children?: ReactNode;
}) {
  const ref = useRef<HTMLElement>(null);
  // Opening the card moves focus to it, since it sits far from the paper that opened it; closing
  // hands focus back.
  useEffect(() => {
    const before = document.activeElement;
    ref.current?.focus({ preventScroll: true });
    return () => {
      if (before instanceof HTMLElement && before.isConnected) before.focus({ preventScroll: true });
    };
  }, []);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <aside className="paper-card" ref={ref} tabIndex={-1} aria-label="Selected paper">
      <button type="button" className="close" aria-label="Close" onClick={onClose}>
        &times;
      </button>
      <h2>{paper.title}</h2>
      <p>{meta}</p>
      <div className="card-actions">
        <a className="btn" href={arxivUrl(paper.id)} target="_blank" rel="noreferrer">
          Read on arXiv
        </a>
        {children}
      </div>
      {joined.length > 0 && (
        <>
          <h3>Joined by similar abstracts</h3>
          <ul>
            {joined.map((p) => (
              <li key={p.id}>
                <button
                  type="button"
                  onClick={() => onPick(p.id)}
                  onMouseEnter={() => onHover(p.id)}
                  onMouseLeave={() => onHover(null)}
                >
                  <span className="swatch" style={{ background: p.color }} />
                  {p.title}
                </button>
              </li>
            ))}
          </ul>
        </>
      )}
    </aside>
  );
}
