import { ACCENT, INK, LOOSE, SKY, STAR_COLORS } from "./palette";
import { ringOrder, ringPoint, settle, type Edge, type Point } from "./skyLayout";

export interface SkyPaper {
  id: string;
  title: string;
  cluster: number;
  color: string;
}
export interface SkyMap {
  papers: SkyPaper[];
  links: Edge[];
  clusters: number;
}
// What the text beside the sky is about right now; the camera and the light follow it.
export interface SkyView {
  focus?: number; // one direction
  ids?: Set<string>; // these papers
  pair?: [number, number]; // with ids: the links between these two directions
  route?: string[]; // papers in reading order
  routeAt?: number; // how far along the route the reader is
  cross?: boolean; // links between directions
}
// "landing" and "waiting" have words over the sky, "read" has a text column beside it.
export type SkyFrame = "landing" | "waiting" | "read";

interface Star {
  id: string | null; // null while it is just a star, before a search gives it a paper
  title: string;
  cluster: number;
  color: string;
  degree: number;
  cross: boolean;
  z: number;
  phase: number;
  from: Point & { g: number };
  to: Point & { g: number }; // g is 0 for a loose star, 1 for one in its constellation
  start: number;
  duration: number;
  alpha: number;
  leaving: boolean;
}
interface Line {
  a: Star;
  b: Star;
  alpha: number;
}

const LOOSE_STARS = 100;
const GATHER_MS = 1300;
const STAGGER_MS = 420;
const FONT = '"Instrument Sans", system-ui, sans-serif';

// Below this width the sky sits above the text instead of beside it. index.css has the same number.
export const isNarrow = () => window.innerWidth <= 1000;

const clamp = (v: number, lo = 0, hi = 1) => Math.min(Math.max(v, lo), hi);
const ease = (u: number) => (u < 0.5 ? 4 * u * u * u : 1 - (-2 * u + 2) ** 3 / 2);
const loosePoint = () => ({ x: (Math.random() - 0.5) * 1300, y: (Math.random() - 0.5) * 850, g: 0 });

function glowSprite(color: string): HTMLCanvasElement {
  const sprite = document.createElement("canvas");
  sprite.width = sprite.height = 64;
  const ctx = sprite.getContext("2d")!;
  const fade = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
  fade.addColorStop(0, `${color}cc`);
  fade.addColorStop(0.25, `${color}44`);
  fade.addColorStop(1, `${color}00`);
  ctx.fillStyle = fade;
  ctx.fillRect(0, 0, 64, 64);
  return sprite;
}

// The star field behind the whole app. React decides what it shows; this class owns every frame.
export class Sky {
  frame: SkyFrame = "landing";
  view: SkyView = {};
  selected: string | null = null;
  hovered: string | null = null;
  lit = 1; // share of the loose stars that are lit, raised as a search finds papers
  labels: (HTMLElement | null)[] = [];

  private ctx: CanvasRenderingContext2D;
  private hovers = window.matchMedia("(hover: hover)");
  private still = window.matchMedia("(prefers-reduced-motion: reduce)");
  private stars: Star[] = [];
  private lines: Line[] = [];
  private byId = new Map<string, Star>();
  private near = new Map<string, string[]>();
  private clusters = 0;
  private linksFrom = 0;
  private looseSince = -Infinity;
  private w = 1;
  private h = 1;
  private camera: (Point & { k: number }) | null = null;
  private sway = { x: 0, y: 0 };
  private pointer = { x: 0, y: 0 };
  private routePos = 0;
  private titles = { focus: -1, alpha: 0 };
  private glows = new Map<string, HTMLCanvasElement>();
  private dust = Array.from({ length: 1100 }, () => [Math.random(), Math.random(), Math.random()]);
  private raf = 0;
  private last = 0;
  private resize: ResizeObserver;

  constructor(private canvas: HTMLCanvasElement) {
    this.ctx = canvas.getContext("2d")!;
    this.resize = new ResizeObserver(() => this.measure());
    this.resize.observe(canvas);
    this.measure();
    this.raf = requestAnimationFrame(this.draw);
  }

  destroy() {
    cancelAnimationFrame(this.raf);
    this.resize.disconnect();
  }

  point(x: number, y: number) {
    this.pointer = { x: (x / this.w) * 2 - 1, y: (y / this.h) * 2 - 1 };
  }

  // The paper under the pointer, with some slack because the stars are small.
  hit(x: number, y: number): { id: string; title: string } | null {
    let best: Star | null = null;
    let reach = 16;
    for (const s of this.byId.values()) {
      if (s.alpha < 0.1) continue;
      const p = this.project(s);
      const d = Math.hypot(p.x - x, p.y - y);
      if (d < reach) [best, reach] = [s, d];
    }
    return best?.id ? { id: best.id, title: best.title } : null;
  }

  // A new search: whatever is on screen comes loose.
  scatter() {
    const now = performance.now();
    this.view = {};
    this.selected = this.hovered = null;
    this.byId.clear();
    this.near.clear();
    this.clusters = 0;
    this.lit = 0.12;
    this.linksFrom = Infinity;
    this.looseSince = now;
    while (this.stars.length < LOOSE_STARS) this.stars.push(this.newStar(loosePoint()));
    this.stars.forEach((s, i) => {
      s.id = null;
      s.cluster = -1;
      s.leaving = i >= LOOSE_STARS;
      this.move(s, loosePoint(), now, GATHER_MS);
    });
  }

  // The search has named direction `index` of `total` but not its papers yet: a share of the
  // loose stars gathers. Names can arrive several at a time, so `order` spaces them out. Returns
  // whether this direction was new.
  gather(index: number, total: number, order: number): boolean {
    if (this.stars.some((s) => s.cluster === index)) return false;
    const now = performance.now();
    this.clusters = Math.max(this.clusters, index + 1);
    const home = ringPoint(index, total);
    this.stars
      .filter((s) => s.cluster < 0 && !s.leaving)
      .slice(0, Math.floor(LOOSE_STARS / total))
      .forEach((s, i) => {
        s.cluster = index;
        s.color = STAR_COLORS[index % STAR_COLORS.length];
        const reach = 18 * Math.sqrt(i + 0.5);
        const spot = { x: home.x + Math.cos(i * 2.4) * reach, y: home.y + Math.sin(i * 2.4) * reach, g: 1 };
        this.move(s, spot, now + order * STAGGER_MS, GATHER_MS);
      });
    return true;
  }

  // Puts a map in the sky, reusing the stars already there. Returns how long it takes in ms.
  show(map: SkyMap, staged = false): number {
    const now = performance.now();
    const order = ringOrder(map.clusters, map.papers, map.links);
    const homes: Point[] = [];
    order.forEach((cluster, slot) => (homes[cluster] = ringPoint(slot, map.clusters)));
    const ids = new Set(map.papers.map((p) => p.id));
    const known = new Map([...this.byId].filter(([id]) => ids.has(id)).map(([id, s]) => [id, s.to]));
    const at = settle(map.papers, map.links, homes, map.clusters > 1 ? 34 : 64, known);

    const animate = staged && !this.still.matches;
    const wasEmpty = this.stars.length === 0;
    // Let a scatter that is still under way finish, or a cached result would skip it.
    const begin = animate ? Math.max(now, this.looseSince + GATHER_MS + 200) : now;
    const spare = this.stars.filter((s) => !s.leaving && !(s.id && ids.has(s.id)));
    const take = (cluster: number) => {
      let i = spare.findIndex((s) => s.cluster === cluster);
      if (i < 0) i = spare.findIndex((s) => s.cluster < 0);
      return spare.splice(i < 0 ? 0 : i, 1)[0];
    };

    // Constellations form one after another out of loose stars. Ones that formed during the search
    // move to their final places together, or an early one would land on a late one.
    const formed = this.stars.some((s) => !s.id && s.cluster >= 0);
    const stagger = animate && !formed ? STAGGER_MS : 0;

    const next = new Map<string, Star>();
    for (const p of map.papers) {
      const spot = { ...at.get(p.id)!, g: 1 };
      let star = this.byId.get(p.id) ?? take(p.cluster);
      if (!star) {
        star = this.newStar(wasEmpty ? spot : { ...spot, g: 0 });
        this.stars.push(star);
      }
      Object.assign(star, { id: p.id, title: p.title, cluster: p.cluster, color: p.color });
      star.leaving = false;
      star.degree = 0;
      star.cross = false;
      if (wasEmpty) star.from = star.to = spot;
      else this.move(star, spot, begin + p.cluster * stagger, GATHER_MS);
      next.set(p.id, star);
    }
    for (const s of this.stars) {
      if (s.id && next.get(s.id) === s) continue;
      s.id = null;
      s.leaving = true;
    }

    const kept = new Map(this.lines.map((l) => [`${l.a.id}|${l.b.id}`, l.alpha]));
    this.byId = next;
    this.near = new Map(map.papers.map((p) => [p.id, []]));
    this.lines = [];
    for (const l of map.links) {
      const a = next.get(l.source);
      const b = next.get(l.target);
      if (!a || !b) continue;
      this.near.get(l.source)!.push(l.target);
      this.near.get(l.target)!.push(l.source);
      a.degree += 1;
      b.degree += 1;
      if (a.cluster !== b.cluster) a.cross = b.cross = true;
      this.lines.push({ a, b, alpha: kept.get(`${l.source}|${l.target}`) ?? 0 });
    }
    this.clusters = map.clusters;
    this.lit = 1;
    if (!animate) {
      this.linksFrom = now;
      return 0;
    }
    this.linksFrom = begin + (map.clusters - 1) * stagger + GATHER_MS;
    return this.linksFrom + 1600 - now;
  }

  // Skips to the end of whatever is moving.
  finish() {
    const now = performance.now();
    this.linksFrom = Math.min(this.linksFrom, now);
    for (const s of this.stars) s.start = Math.min(s.start, now - s.duration + 300);
  }

  private newStar(at: Point & { g: number }): Star {
    return {
      id: null, title: "", cluster: -1, color: LOOSE, degree: 0, cross: false,
      z: (Math.random() - 0.5) * 150, phase: Math.random() * 6.3,
      from: at, to: at, start: 0, duration: 1, alpha: 0, leaving: false,
    };
  }

  private move(s: Star, to: Point & { g: number }, start: number, duration: number) {
    s.from = this.place(s, performance.now());
    s.to = to;
    s.start = start;
    s.duration = this.still.matches ? 1 : duration;
  }

  private place(s: Star, now: number) {
    const u = ease(clamp((now - s.start) / s.duration));
    const mix = (a: number, b: number) => a + (b - a) * u;
    return { x: mix(s.from.x, s.to.x), y: mix(s.from.y, s.to.y), g: mix(s.from.g, s.to.g) };
  }

  private project(s: Star, now = performance.now()) {
    const cam = this.camera ?? { x: 0, y: 0, k: 1 };
    const p = this.place(s, now);
    return {
      x: (p.x + s.z * this.sway.x) * cam.k + cam.x,
      y: (p.y + s.z * this.sway.y) * cam.k + cam.y,
      g: p.g,
    };
  }

  private measure() {
    this.w = this.canvas.clientWidth || 1;
    this.h = this.canvas.clientHeight || 1;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    this.canvas.width = this.w * ratio;
    this.canvas.height = this.h * ratio;
    this.ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  }

  private get narrow() {
    return isNarrow();
  }

  private box(points: Point[]) {
    const xs = points.map((p) => p.x);
    const ys = points.map((p) => p.y);
    return { x0: Math.min(...xs), x1: Math.max(...xs), y0: Math.min(...ys), y1: Math.max(...ys) };
  }

  // Fits the papers being read about into the part of the canvas the text leaves free.
  private target(): Point & { k: number } {
    const { w, h, narrow, frame, view } = this;
    const all = [...this.byId.values()];
    const picked = frame === "read" && this.selected ? this.byId.get(this.selected) : undefined;
    let shown = all;
    if (picked) {
      shown = [picked, ...this.near.get(picked.id!)!.map((id) => this.byId.get(id)!)];
    } else if (view.focus !== undefined) {
      shown = all.filter((s) => s.cluster === view.focus);
    }
    const close = picked !== undefined || view.focus !== undefined;
    const box = shown.length ? this.box(shown.map((s) => s.to)) : { x0: -430, x1: 430, y0: -320, y1: 320 };

    let left = narrow ? 30 : w * (frame === "waiting" ? 0.3 : 0.5);
    let right = w - (narrow ? 30 : 90);
    let top = narrow ? 100 : 120;
    let bottom = narrow ? h * 0.5 : h - 110;
    if (frame === "landing" && narrow) {
      // The words are pinned to the bottom and the sky gets what is left above them. Screens under
      // 720px drop the example links, see index.css.
      bottom = Math.min(h * 0.36, h - (h <= 720 ? 420 : 490));
      top = Math.max(60, Math.min(100, bottom - 95));
    }
    if (frame === "read" && narrow) {
      left = close ? 70 : 30;
      right = w - left;
      top = 90;
      bottom = h - 24;
    } else if (frame === "read") {
      left = w * 0.5 + (close ? 90 : 70);
      right = w - (close ? 150 : 80);
      top = 135;
      bottom = picked ? h * 0.4 : h - (close ? 120 : 90);
    }
    const most = picked ? 2.4 : view.focus !== undefined ? 4 : 3;
    const k = Math.min(
      (right - left) / Math.max(box.x1 - box.x0, 1),
      Math.max(bottom - top, 40) / Math.max(box.y1 - box.y0, 1),
      most,
    );
    return {
      x: (left + right) / 2 - ((box.x0 + box.x1) / 2) * k,
      y: (top + bottom) / 2 - ((box.y0 + box.y1) / 2) * k,
      k,
    };
  }

  private brightness(s: Star, i: number, now: number): number {
    if (s.leaving) return 0;
    if (!s.id) {
      if (s.cluster >= 0 || ((i * 37) % LOOSE_STARS) / LOOSE_STARS < this.lit) return 0.95;
      // Unlit stars brighten as a slow sweep passes, so a long wait never looks frozen.
      const sweep = ((now / 5200) % 1.5) - 0.25;
      return this.still.matches ? 0.3 : 0.16 + 0.6 * clamp(1 - Math.abs(s.to.x / 1300 + 0.5 - sweep) * 7);
    }
    const { view, selected } = this;
    if (selected) return s.id === selected || this.near.get(selected)?.includes(s.id) ? 1 : 0.16;
    if (view.ids) return view.ids.has(s.id) ? 1 : 0.16;
    if (view.focus !== undefined) return s.cluster === view.focus ? 1 : 0.07;
    if (view.route) return view.route.includes(s.id) ? 1 : 0.3;
    if (view.cross) return s.cross ? 1 : 0.25;
    return 1;
  }

  private lineStrength({ a, b }: Line): number {
    const { view, selected } = this;
    const inside = a.cluster === b.cluster;
    if (selected) return a.id === selected || b.id === selected ? 1 : 0.03;
    if (view.ids) {
      const pair = view.pair;
      return pair && !inside && pair.includes(a.cluster) && pair.includes(b.cluster) ? 1 : 0.05;
    }
    if (view.focus !== undefined) return inside && a.cluster === view.focus ? 0.55 : 0.02;
    if (view.route) return 0.08;
    if (view.cross) return inside ? 0.08 : 0.75;
    return inside ? 0.45 : 0.16;
  }

  private glow(color: string) {
    let sprite = this.glows.get(color);
    if (!sprite) this.glows.set(color, (sprite = glowSprite(color)));
    return sprite;
  }

  private draw = (now: number) => {
    this.raf = requestAnimationFrame(this.draw);
    const { ctx, w, h } = this;
    const still = this.still.matches;
    const dt = Math.min((now - this.last) / 1000, 0.05);
    this.last = now;
    const toward = (rate: number) => (still ? 1 : 1 - Math.exp(-dt * rate));
    const target = this.target();
    const cam = (this.camera ??= target);
    cam.x += (target.x - cam.x) * toward(3.2);
    cam.y += (target.y - cam.y) * toward(3.2);
    cam.k += (target.k - cam.k) * toward(3.2);
    const swayX = still ? 0 : this.pointer.x * 0.35 + Math.sin(now / 9000) * 0.22;
    const swayY = still ? 0 : this.pointer.y * 0.25;
    this.sway.x += (swayX - this.sway.x) * toward(2.5);
    this.sway.y += (swayY - this.sway.y) * toward(2.5);
    const step = toward(6);

    ctx.globalCompositeOperation = "source-over";
    ctx.globalAlpha = 1;
    ctx.fillStyle = SKY;
    ctx.fillRect(0, 0, w, h);
    for (const [a, b, c] of this.dust) {
      const size = 0.5 + c * c;
      const x = a * w * 1.2 + cam.x * 0.04 * c + this.sway.x * 60 * c;
      const y = b * h + this.sway.y * 40 * c;
      ctx.fillStyle = `rgba(200, 215, 255, ${0.08 + c * c * 0.5})`;
      ctx.fillRect(((x % w) + w) % w, ((y % h) + h) % h, size, size);
    }

    this.stars = this.stars.filter((s) => !s.leaving || s.alpha > 0.01);
    const at = new Map(this.stars.map((s) => [s, this.project(s, now)]));
    const groups = Array.from({ length: this.clusters }, (_, i) =>
      this.stars.filter((s) => s.cluster === i && !s.leaving),
    );
    ctx.globalCompositeOperation = "lighter";
    if (this.clusters > 1) {
      for (const stars of groups) {
        const formed = this.formed(stars, at);
        const light = stars.reduce((sum, s) => sum + s.alpha, 0) / (stars.length || 1);
        if (formed * light < 0.05) continue;
        const b = this.box(stars.map((s) => at.get(s)!));
        const r = Math.max(b.x1 - b.x0, b.y1 - b.y0) * 0.95;
        const x = (b.x0 + b.x1) / 2;
        const y = (b.y0 + b.y1) / 2;
        ctx.globalAlpha = formed * light * 0.16;
        ctx.drawImage(this.glow(stars[0].color), x - r, y - r, r * 2, r * 2);
      }
    }

    for (const l of this.lines) {
      const want = now > this.linksFrom ? this.lineStrength(l) : 0;
      l.alpha += (want - l.alpha) * toward(4);
      if (l.alpha < 0.02) continue;
      const a = at.get(l.a);
      const b = at.get(l.b);
      if (!a || !b) continue;
      ctx.globalAlpha = l.alpha;
      if (l.a.color === l.b.color) ctx.strokeStyle = l.a.color;
      else {
        const blend = ctx.createLinearGradient(a.x, a.y, b.x, b.y);
        blend.addColorStop(0, l.a.color);
        blend.addColorStop(1, l.b.color);
        ctx.strokeStyle = blend;
      }
      ctx.lineWidth = l.alpha > 0.7 ? 1.8 : 1;
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
    }

    const route = this.selected ? undefined : this.view.route;
    if (route) this.drawRoute(route, at);
    else this.routePos = 0;

    this.stars.forEach((s, i) => {
      const p = at.get(s)!;
      // Loose stars stay dim behind the words in the bottom left corner.
      const covered =
        this.frame === "waiting" && p.y > h * 0.62 && p.x < (this.narrow ? w : w * 0.42);
      s.alpha += (this.brightness(s, i, now) * (covered ? 0.15 : 1) - s.alpha) * step;
      const close = this.view.focus === s.cluster || this.clusters === 1;
      const r = (1.5 + Math.min(s.degree || (s.id ? 0 : 2), 9) * 0.42) * (close ? 1.35 : 1);
      const twinkle = still ? 1 : 0.88 + 0.12 * Math.sin(now / 900 + s.phase);
      const color = p.g > 0.55 ? s.color : LOOSE;
      ctx.globalAlpha = s.alpha * twinkle * 0.75;
      ctx.drawImage(this.glow(color), p.x - r * 7, p.y - r * 7, r * 14, r * 14);
      this.disc(p, r, color, s.alpha * twinkle);
      this.disc(p, r * 0.45, "#ffffff", s.alpha * twinkle * 0.9);
      if (s.id && (s.id === this.selected || (s.id === this.hovered && this.hovers.matches))) {
        ctx.globalAlpha = 1;
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(p.x, p.y, r + 6, 0, 7);
        ctx.stroke();
      }
    });

    ctx.globalCompositeOperation = "source-over";
    if (route) this.drawStops(route, at);
    this.drawTitles(at, step);
    this.placeLabels(groups, at);
  };

  private disc(p: Point, r: number, color: string, alpha: number) {
    this.ctx.globalAlpha = alpha;
    this.ctx.fillStyle = color;
    this.ctx.beginPath();
    this.ctx.arc(p.x, p.y, r, 0, 7);
    this.ctx.fill();
  }

  // 0 while a constellation's stars are still travelling, 1 once they are in place.
  private formed(stars: Star[], at: Map<Star, { g: number }>) {
    if (!stars.length) return 0;
    return clamp((stars.reduce((sum, s) => sum + at.get(s)!.g, 0) / stars.length) * 3 - 2);
  }

  private stops(route: string[], at: Map<Star, Point>): Point[] {
    return route.flatMap((id) => {
      const star = this.byId.get(id);
      return star ? [at.get(star)!] : [];
    });
  }

  // The reading order as a line drawn from paper to paper, as far as the reader has got.
  private drawRoute(route: string[], at: Map<Star, Point>) {
    const { ctx } = this;
    const stops = this.stops(route, at);
    const goal = clamp(this.view.routeAt ?? 0, 0, stops.length - 1);
    this.routePos += (goal - this.routePos) * (this.still.matches ? 1 : 0.05);
    if (stops.length < 2) return;
    const on = (i: number, u: number): Point => {
      const [a, b] = [stops[i], stops[i + 1]];
      const mid = { x: (a.x + b.x) / 2 - (b.y - a.y) * 0.16, y: (a.y + b.y) / 2 + (b.x - a.x) * 0.16 };
      const v = 1 - u;
      return {
        x: v * v * a.x + 2 * v * u * mid.x + u * u * b.x,
        y: v * v * a.y + 2 * v * u * mid.y + u * u * b.y,
      };
    };
    ctx.beginPath();
    ctx.moveTo(stops[0].x, stops[0].y);
    for (let i = 0; i < stops.length - 1 && i < this.routePos; i++) {
      const reach = clamp(this.routePos - i);
      for (let n = 1; n <= 24; n++) {
        const p = on(i, (n / 24) * reach);
        ctx.lineTo(p.x, p.y);
      }
    }
    ctx.lineCap = ctx.lineJoin = "round";
    ctx.strokeStyle = ACCENT;
    for (const [width, alpha] of [[9, 0.12], [4, 0.3], [1.8, 1]]) {
      ctx.lineWidth = width;
      ctx.globalAlpha = alpha;
      ctx.stroke();
    }
    const i = Math.min(Math.floor(this.routePos), stops.length - 2);
    const head = on(i, this.routePos - i);
    ctx.globalAlpha = 1;
    ctx.drawImage(this.glow(ACCENT), head.x - 26, head.y - 26, 52, 52);
  }

  private drawStops(route: string[], at: Map<Star, Point>) {
    const { ctx } = this;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = `600 13px ${FONT}`;
    this.stops(route, at).forEach((p, i) => {
      const reached = this.routePos >= i - 0.05;
      this.disc(p, 12, reached ? ACCENT : "#1a2338", reached ? 1 : 0.9);
      ctx.fillStyle = reached ? "#201500" : "#c8d0e0";
      ctx.fillText(String(i + 1), p.x, p.y + 0.5);
    });
    ctx.globalAlpha = 1;
  }

  // Titles beside the best connected papers when the camera is close, wherever they fit without
  // covering a star or each other.
  private drawTitles(at: Map<Star, Point>, step: number) {
    const { ctx, w } = this;
    const focus = this.clusters === 1 ? 0 : (this.view.focus ?? -1);
    if (focus !== this.titles.focus) this.titles = { focus, alpha: 0 };
    if (focus < 0 || this.frame !== "read" || this.narrow || this.selected) {
      this.titles.alpha = 0;
      return;
    }
    this.titles.alpha += (1 - this.titles.alpha) * step * 0.35;
    const stars = [...this.byId.values()]
      .filter((s) => s.cluster === focus)
      .sort((a, b) => b.degree - a.degree);
    const spots = stars.map((s) => at.get(s)!);
    const taken: [number, number, number, number][] = [];
    ctx.font = `500 13px ${FONT}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.lineJoin = "round";
    ctx.globalAlpha = this.titles.alpha;
    for (const [i, s] of stars.entries()) {
      if (taken.length === 5) break;
      if (this.view.ids && !this.view.ids.has(s.id!)) continue;
      const lines = this.wrap(s.title, 170);
      const width = Math.max(...lines.map((l) => ctx.measureText(l).width));
      const p = spots[i];
      const top = p.y - 9 * lines.length;
      const fit = [p.x + 14, p.x - 14 - width]
        .map((x): [number, number, number, number] => [x - 4, top - 4, x + width + 4, top + 18 * lines.length + 4])
        .find(
          (b) =>
            b[0] > w * 0.5 + 8 && b[2] < w - 8 &&
            !taken.some((o) => b[0] < o[2] && b[2] > o[0] && b[1] < o[3] && b[3] > o[1]) &&
            !spots.some((q) => q.x > b[0] - 4 && q.x < b[2] + 4 && q.y > b[1] - 2 && q.y < b[3] + 2),
        );
      if (!fit) continue;
      taken.push(fit);
      ctx.lineWidth = 5;
      ctx.strokeStyle = SKY;
      ctx.fillStyle = INK;
      lines.forEach((line, n) => {
        ctx.strokeText(line, fit[0] + 4, top + 9 + n * 18);
        ctx.fillText(line, fit[0] + 4, top + 9 + n * 18);
      });
    }
    ctx.globalAlpha = 1;
  }

  // Two lines at most.
  private wrap(text: string, width: number): string[] {
    const lines = [""];
    for (const word of text.split(" ")) {
      const longer = lines[lines.length - 1] ? `${lines[lines.length - 1]} ${word}` : word;
      if (this.ctx.measureText(longer).width <= width || !lines[lines.length - 1]) {
        lines[lines.length - 1] = longer;
      } else if (lines.length === 2) {
        lines[1] += "...";
        break;
      } else lines.push(word);
    }
    return lines;
  }

  private placeLabels(groups: Star[][], at: Map<Star, Point & { g: number }>) {
    const { w, view } = this;
    this.labels.forEach((el, i) => {
      if (!el) return;
      const stars = groups[i] ?? [];
      let shown = this.formed(stars, at);
      if (view.focus !== undefined || (this.frame === "landing" && this.narrow)) shown = 0;
      else if (this.selected || view.ids || view.route) shown *= 0.55;
      el.style.opacity = String(shown);
      el.style.visibility = shown < 0.05 ? "hidden" : "";
      if (!stars.length) return;
      const b = this.box(stars.map((s) => at.get(s)!));
      const half = el.offsetWidth / 2;
      const min = (this.frame === "read" && !this.narrow ? w * 0.5 : 0) + half + 8;
      const x = clamp((b.x0 + b.x1) / 2, min, w - half - 8);
      const y = Math.max(b.y0 - 14, el.offsetHeight + (this.narrow ? 56 : 76));
      el.style.transform = `translate(${x}px, ${y}px) translate(-50%, -100%)`;
    });
  }
}
