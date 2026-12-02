import type { Cell, Design } from "./design.mts";

type Part = Design["components"][number];
type Mass = Extract<Part, { kind: "mass" }>;
export type Case = {
  id: string;
  brief: string;
  target: Design;
  source?: Design;
  reference?: Design;
  requirements: ({ part: string; fields: Record<string, string | number> })[];
  checkGeometry?: (cells: Cell[]) => string[];
};

const design = (...components: Part[]): Design => ({ version: 1, units: "m", components });
const mass = (id: string, x: number, y: number, width: number, depth: number, height: number, base = 0): Mass =>
  ({ id, kind: "mass", x, y, width, depth, height, base });
const forum = mass("forum", 0, 0, 42, 30, 12);
const court = { id: "court", kind: "court", host: forum.id, x: 16, y: 8, width: 10, depth: 14 } as const;
const east = mass("east-wing", 42, 0, 12, 30, 12);
const campus = design(forum, court, east);
const bays = { ...mass("bays", 0, 0, 4, 9, 6), kind: "row", axis: "x", count: 6, pitch: 5 } as const;
const hall = design(bays, mass("service-bar", 0, 10, 29, 4, 4));
const terraces = design(mass("plinth", 0, 0, 32, 24, 4), mass("upper-hall", 4, 0, 24, 18, 5, 4),
  mass("lantern", 10, 2, 12, 10, 3, 9));
const pavilion = design(mass("west", 0, 3, 12, 12, 6), mass("east", 24, 3, 12, 12, 6),
  mass("link", 12, 7, 12, 4, 4));
const readingRoom = design(mass("reading-room", 0, 0, 24, 14, 6), mass("entry", 8, 14, 8, 6, 3),
  mass("archive", 24, 2, 8, 10, 4));
const inEnvelope = (cells: Cell[], width: number, depth: number, height: number) =>
  cells.every((c) => c.x >= 0 && c.y >= 0 && c.base >= 0 &&
    c.x + c.width <= width && c.y + c.depth <= depth && c.base + c.height <= height);

export const cases: Case[] = [
  {
    id: "civic-court",
    brief: "Design a civic forum, 42 × 30 m and 12 m high at ground level, southwest corner at (0,0). Cut an open-to-sky 10 × 14 m court centered within it. Add a 12 m wide east wing against the forum, matching its full depth and height. Use IDs forum, court, east-wing.",
    target: campus,
    requirements: [
      { part: "forum", fields: forum },
      { part: "court", fields: court },
      { part: "east-wing", fields: east },
    ],
  },
  {
    id: "widen-civic-court",
    brief: "Widen the civic court to 14 m along x, keeping its center and depth fixed. Preserve the forum and east wing exactly.",
    source: campus,
    target: design(forum, { ...court, x: 14, width: 14 }, east),
    requirements: [{ part: "court", fields: { x: 14, width: 14 } }],
  },
  {
    id: "market-hall",
    brief: "Build a market hall from six identical 4 m wide, 9 m deep, 6 m high bays along x at 5 m pitch, starting at (0,0) at ground level. Put a 29 × 4 m ground-level service bar behind the bays at (0,10), 4 m tall. Name the components bays and service-bar.",
    target: hall,
    requirements: [{ part: "bays", fields: bays }, { part: "service-bar", fields: hall.components[1] }],
  },
  {
    id: "terraced-library",
    brief: "Use the reference plan to place a terraced library. The top-left corner of the plinth in the drawing is (0,0). x increases right and y increases down. One grid square is 2 m. IDs are plinth, upper-hall, and lantern from largest to smallest. Give them heights 4, 5, and 3 m, with the plinth at base 0 and the other masses resting on the previous one.",
    reference: terraces,
    target: terraces,
    requirements: terraces.components.map((part) => ({ part: part.id, fields: part })),
  },
  {
    id: "branching-pavilion",
    brief: "Propose a ground-level exhibition pavilion within x=0–36 m and y=0–20 m, at most 8 m high. Use three rectangular volumes: a west wing at least 10 × 10 m ending at x=12, an east wing at least 10 × 10 m starting at x=24, and a 3–6 m deep link spanning between and overlapping each wing in y. The wings must rise above the link. Choose dimensions and alignment freely and use IDs west, east, link.",
    target: pavilion,
    requirements: ["west", "east", "link"].map((part) => ({ part, fields: { kind: "mass", base: 0 } })),
    checkGeometry(cells) {
      const west = cells.find((c) => c.componentId === "west");
      const east = cells.find((c) => c.componentId === "east");
      const link = cells.find((c) => c.componentId === "link");
      if (!west || !east || !link) return ["three connected volumes"];
      const failures: string[] = [];
      if (!inEnvelope(cells, 36, 20, 8)) failures.push("site and height envelope");
      if (west.x + west.width !== 12 || east.x !== 24 ||
          [west, east].some((c) => c.width < 10 || c.depth < 10 || c.height <= link.height)) {
        failures.push("wing size, position, and hierarchy");
      }
      if (link.x !== 12 || link.width !== 12 || link.depth < 3 || link.depth > 6 ||
          [west, east].some((c) => Math.min(c.y + c.depth, link.y + link.depth) <= Math.max(c.y, link.y))) {
        failures.push("link spans and touches both wings");
      }
      return failures;
    },
  },
  {
    id: "covered-market-link",
    brief: "Extend the market hall by adding a ground-level covered link with ID link. It must span y=9 to y=10, connecting the service bar to at least one bay. Make it 3–6 m wide along x, 3 m high, and choose its x position freely within the hall. Preserve the existing bays and service bar exactly.",
    source: hall,
    target: design(...hall.components, mass("link", 0, 9, 4, 1, 3)),
    requirements: [{ part: "link", fields: { kind: "mass", base: 0, y: 9, depth: 1, height: 3 } }],
    checkGeometry(cells) {
      const link = cells.find((c) => c.componentId === "link");
      return link && link.width >= 3 && link.width <= 6 && link.x >= 0 && link.x + link.width <= 29 &&
        cells.some((c) => c.componentId === "bays" && Math.min(c.x + c.width, link.x + link.width) > Math.max(c.x, link.x))
        ? [] : ["covered link fits and meets a bay"];
    },
  },
  {
    id: "museum-court-study",
    brief: "Design a low-rise museum entirely within x=0–40 m and y=0–32 m, at grade and no higher than 10 m. Put one building mass named museum around one court named court, with a clear courtyard area of 80–140 m². The point (20,16) must be inside the opening. Choose the courtyard proportions and building envelope.",
    target: design(mass("museum", 2, 2, 36, 28, 8),
      { id: "court", kind: "court", host: "museum", x: 14, y: 11, width: 12, depth: 10 }),
    requirements: [
      { part: "museum", fields: { kind: "mass", base: 0 } },
      { part: "court", fields: { kind: "court", host: "museum" } },
    ],
    checkGeometry(cells) {
      const failures: string[] = [];
      if (!inEnvelope(cells, 40, 32, 10)) failures.push("site and height envelope");
      const footprint = cells.reduce((area, c) => area + c.width * c.depth, 0);
      const bounds = (Math.max(...cells.map((c) => c.x + c.width)) - Math.min(...cells.map((c) => c.x))) *
        (Math.max(...cells.map((c) => c.y + c.depth)) - Math.min(...cells.map((c) => c.y)));
      if (bounds - footprint < 80 || bounds - footprint > 140 ||
          cells.some((c) => 20 >= c.x && 20 <= c.x + c.width && 16 >= c.y && 16 <= c.y + c.depth) ||
          20 <= Math.min(...cells.map((c) => c.x)) || 20 >= Math.max(...cells.map((c) => c.x + c.width)) ||
          16 <= Math.min(...cells.map((c) => c.y)) || 16 >= Math.max(...cells.map((c) => c.y + c.depth))) {
        failures.push("courtyard area and center point");
      }
      return failures;
    },
  },
  {
    id: "lower-library-lantern",
    brief: "Reduce the terraced library's overall height to 11 m by lowering the lantern roof only. Keep the lantern footprint, its base elevation, and all other masses exactly as provided.",
    source: terraces,
    target: design(...terraces.components.slice(0, 2), mass("lantern", 10, 2, 12, 10, 2, 9)),
    requirements: [{ part: "lantern", fields: { height: 2 } }],
  },
  {
    id: "reading-room-plan",
    brief: "Reconstruct the three volumes in the reference plan. The top-left corner of the largest volume is (0,0), x increases right, y down, and one grid square is 2 m. The largest volume is the reading-room (6 m tall), the lower projection is the entry (3 m tall), and the right projection is the archive (4 m tall). All three sit at grade.",
    reference: readingRoom,
    target: readingRoom,
    requirements: readingRoom.components.map((part) => ({ part: part.id, fields: part })),
  },
];
