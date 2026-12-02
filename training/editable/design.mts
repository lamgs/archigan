import { z } from "zod";

export const designInstruction = "Return only a complete JSON building definition, version 1, units m. " +
  "Coordinates x and y are the minimum plan corner, base is elevation. " +
  "Use mass for rectangular solids, court for voids through their named host, and row for repeated solids. " +
  "Every component needs a stable id. For revisions preserve all unrequested fields and components.";

const coordinate = z.number().min(-2000).max(2000);
const length = z.number().min(0.1).max(1000);
const id = z.string().regex(/^[a-z][a-z0-9-]{0,39}$/);
const rect = z.strictObject({ x: coordinate, y: coordinate, width: length, depth: length });
const solid = rect.extend({ base: coordinate, height: length });

const mass = solid.extend({ id, kind: z.literal("mass") });
const court = rect.extend({ id, kind: z.literal("court"), host: id });
const row = solid.extend({
  id,
  kind: z.literal("row"),
  axis: z.enum(["x", "y"]),
  count: z.number().int().min(2).max(64),
  pitch: length,
});
const component = z.discriminatedUnion("kind", [mass, court, row]);

export const designSchema = z.strictObject({
  version: z.literal(1),
  units: z.literal("m"),
  components: z.array(component).min(1).max(32),
}).superRefine(({ components }, ctx) => {
  const ids = new Set<string>();
  if (!components.some((part) => part.kind !== "court")) {
    ctx.addIssue({ code: "custom", message: "A design needs a solid component" });
  }
  for (const [index, part] of components.entries()) {
    const issue = (message: string) => ctx.addIssue({ code: "custom", path: ["components", index], message });
    if (ids.has(part.id)) issue("Duplicate component id");
    ids.add(part.id);
    if (part.kind === "row" && part.pitch < (part.axis === "x" ? part.width : part.depth)) {
      issue("Repeat pitch must fit one module");
    }
    if (part.kind === "court") {
      const host = components.find((candidate) => candidate.kind === "mass" && candidate.id === part.host);
      if (!host || part.x <= host.x || part.y <= host.y ||
          part.x + part.width >= host.x + host.width || part.y + part.depth >= host.y + host.depth) {
        issue("Court must lie strictly inside its host mass");
      }
      for (const other of components.slice(0, index)) {
        if (other.kind === "court" && other.host === part.host && intersects(other, part)) {
          issue("Courts in the same host must not overlap");
        }
      }
    }
  }
});

export type Design = z.infer<typeof designSchema>;
type Rect = z.infer<typeof rect>;
export type Cell = z.infer<typeof solid> & { componentId: string };

function intersects(a: Rect, b: Rect): boolean {
  return a.x < b.x + b.width && b.x < a.x + a.width &&
    a.y < b.y + b.depth && b.y < a.y + a.depth;
}

function cut(cell: Cell, hole: Rect): Cell[] {
  if (!intersects(cell, hole)) return [cell];
  const right = cell.x + cell.width;
  const top = cell.y + cell.depth;
  const x0 = Math.max(cell.x, hole.x), x1 = Math.min(right, hole.x + hole.width);
  const y0 = Math.max(cell.y, hole.y), y1 = Math.min(top, hole.y + hole.depth);
  const slice = (x: number, y: number, width: number, depth: number) => ({ ...cell, x, y, width, depth });
  return [
    slice(cell.x, cell.y, x0 - cell.x, cell.depth),
    slice(x1, cell.y, right - x1, cell.depth),
    slice(x0, cell.y, x1 - x0, y0 - cell.y),
    slice(x0, y1, x1 - x0, top - y1),
  ].filter((piece) => piece.width > 0 && piece.depth > 0);
}

export function compileDesign(input: unknown): Cell[] {
  const { components } = designSchema.parse(input);
  return components.flatMap((part) => {
    if (part.kind === "court") return [];
    const { x, y, width, depth, base, height } = part;
    const cell = { x, y, width, depth, base, height, componentId: part.id };
    if (part.kind === "row") {
      return Array.from({ length: part.count }, (_, i) => ({
        ...cell,
        x: x + (part.axis === "x" ? i * part.pitch : 0),
        y: y + (part.axis === "y" ? i * part.pitch : 0),
      }));
    }
    return components.reduce(
      (cells, op) => op.kind === "court" && op.host === part.id ? cells.flatMap((item) => cut(item, op)) : cells,
      [cell],
    );
  });
}

export function planSvg(input: unknown): string {
  const cells = compileDesign(input);
  const minX = Math.min(...cells.map((c) => c.x)) - 2;
  const minY = Math.min(...cells.map((c) => c.y)) - 2;
  const width = Math.max(...cells.map((c) => c.x + c.width)) + 2 - minX;
  const depth = Math.max(...cells.map((c) => c.y + c.depth)) + 2 - minY;
  const rects = cells.toSorted((a, b) => a.base - b.base).map((c) =>
    `<rect x="${c.x}" y="${c.y}" width="${c.width}" height="${c.depth}" fill="${c.base > 0 ? "#d49352" : "#758c91"}" stroke="#2d3839" stroke-width=".15"/>`,
  );
  const background = `<rect x="${minX}" y="${minY}" width="${width}" height="${depth}"`;
  return `<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="${minX} ${minY} ${width} ${depth}"><defs><pattern id="grid" width="2" height="2" patternUnits="userSpaceOnUse"><path d="M2 0H0V2" fill="none" stroke="#2d3839" stroke-width=".06"/></pattern></defs>${background} fill="#faf7f0"/>${rects.join("")}${background} fill="url(#grid)"/></svg>\n`;
}
