import { useEffect, useRef, useState } from "react";
import { directionColor } from "./skyData";
import { Sky, type SkyFrame } from "./sky";

// The canvas, the direction names that float over it, and the title under the pointer.
export default function SkyStage({
  onReady,
  frame,
  names,
  onName,
  onPaper,
}: {
  onReady: (sky: Sky | null) => void;
  frame: SkyFrame;
  names: string[];
  onName: (index: number) => void;
  onPaper: (id: string | null) => void;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const sky = useRef<Sky | null>(null);
  const [tip, setTip] = useState<{ title: string; x: number; y: number } | null>(null);

  useEffect(() => {
    const made = new Sky(canvas.current!);
    sky.current = made;
    onReady(made);
    return () => {
      made.destroy();
      onReady(null);
    };
  }, [onReady]);

  useEffect(() => {
    sky.current!.labels.length = names.length;
  }, [names]);

  const active = frame !== "waiting";
  return (
    <div className="sky" data-frame={frame}>
      <canvas
        ref={canvas}
        aria-hidden="true"
        style={{ cursor: tip ? "pointer" : undefined }}
        onPointerMove={(e) => {
          if (e.pointerType === "touch") return;
          const s = sky.current!;
          s.point(e.clientX, e.clientY);
          const hit = active ? s.hit(e.clientX, e.clientY) : null;
          s.hovered = hit?.id ?? null;
          setTip(hit && { title: hit.title, x: e.clientX, y: e.clientY });
        }}
        onPointerLeave={() => {
          sky.current!.hovered = null;
          setTip(null);
        }}
        onClick={(e) => {
          if (!active) return;
          setTip(null);
          onPaper(sky.current!.hit(e.clientX, e.clientY)?.id ?? null);
        }}
      />
      {names.map((name, i) => (
        <button
          key={name}
          ref={(el) => {
            if (sky.current) sky.current.labels[i] = el;
          }}
          type="button"
          className="sky-name"
          style={{ color: directionColor(i), opacity: 0 }}
          disabled={!active}
          onClick={() => onName(i)}
        >
          {name}
        </button>
      ))}
      {tip && (
        <div
          className="tip"
          style={{ left: Math.min(tip.x + 16, window.innerWidth - 316), top: tip.y + 16 }}
        >
          {tip.title}
        </div>
      )}
    </div>
  );
}
