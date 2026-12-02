import { describe, expect, it } from "vitest";
import { buildingSpecSchema, type BuildingSpec } from "./contracts";
import { computeLayout } from "./geometry";
import { deriveBuildingSpec, detectTypology } from "./typologies";

const base = (over: Partial<BuildingSpec["volumes"][number]> = {}, footprint: BuildingSpec["footprint"] = { type: "rectangle", width: 30, depth: 20 }): BuildingSpec =>
  buildingSpecSchema.parse({
    schemaVersion: 1, name: "t", units: "m", floorHeight: 4, footprint,
    volumes: [{ id: "v", role: "tower", startFloor: 0, floorCount: 10, footprintScale: 1, offsetX: 0, offsetZ: 0, rotationDegrees: 0, taper: 0, materialId: "m", ...over }],
    facade: { style: "horizontal", glazingRatio: 0.3 }, roof: { style: "flat" }, materials: { m: { kind: "concrete", color: "#999999" } },
  });
const floors = (spec: BuildingSpec) => computeLayout(spec).slabs.filter((s) => s.kind === "floor");
const width = (s: ReturnType<typeof floors>[number]) => (s.shape.type === "rectangle" ? s.shape.width : s.shape.radius * 2);

describe("computeLayout", () => {
  it("stacks one slab per floor at floor-height intervals", () => {
    const slabs = floors(base());
    expect(slabs).toHaveLength(10);
    expect(slabs.map((s) => s.y)).toEqual(Array.from({ length: 10 }, (_, i) => i * 4));
    expect(computeLayout(base()).bounds.max[1]).toBeCloseTo(9 * 4 + 4 * 0.92);
  });
  it("tapers linearly toward the top", () => {
    const slabs = floors(base({ taper: 0.5 }));
    expect(width(slabs[0])).toBeCloseTo(30);
    expect(width(slabs[9])).toBeCloseTo(15);
  });
  it("steps back every N floors", () => {
    const slabs = floors(base({ setbackEvery: 3, setbackAmount: 1 }));
    expect([0, 2, 3, 6, 9].map((i) => width(slabs[i]))).toEqual([30, 30, 28, 26, 24]);
  });
  it("applies total twist, offsets, and circular footprints", () => {
    const slabs = floors(base({ rotationDegrees: 90, offsetX: 5, offsetZ: -3 }, { type: "circle", radius: 10 }));
    expect(slabs[0].rotationY).toBe(0);
    expect(slabs[9].rotationY).toBeCloseTo(Math.PI / 2);
    expect(slabs[4]).toMatchObject({ x: 5, z: -3, shape: { type: "circle", radius: 10 } });
  });
  it("turns an entire rectangular volume independently of floor-to-floor twist", () => {
    const turned = base({ headingDegrees: 90 });
    expect(floors(turned).every((slab) => slab.rotationY === Math.PI / 2)).toBe(true);
    expect(computeLayout(turned).bounds.max[0]).toBeCloseTo(10);
    expect(computeLayout(turned).bounds.max[2]).toBeCloseTo(15);
    expect(floors(base({ headingDegrees: 90, rotationDegrees: 30 })).at(-1)?.rotationY).toBeCloseTo(2 * Math.PI / 3);
  });
  it("clamps and warns when setbacks would invert a volume", () => {
    const layout = computeLayout(base({ setbackEvery: 1, setbackAmount: 10 }));
    expect(layout.warnings[0]).toMatch(/clamped/);
    layout.slabs.forEach((s) => s.shape.type === "rectangle" && expect(s.shape.width).toBeGreaterThanOrEqual(2));
  });
  it("adds roof elements only for terrace and crown roofs, and no glazing for solid facades", () => {
    expect(computeLayout(base()).slabs.some((s) => s.kind === "roof")).toBe(false);
    expect(computeLayout({ ...base(), roof: { style: "crown" } }).slabs.at(-1)?.kind).toBe("roof");
    expect(floors({ ...base(), facade: { style: "solid", glazingRatio: 0.9 } }).every((s) => s.glazing === 0)).toBe(true);
  });
  it("bounds reflect rotation", () => {
    const flat = computeLayout(base({ floorCount: 1 }));
    const turned = computeLayout(base({ floorCount: 2, rotationDegrees: 90 }));
    expect(turned.bounds.max[0]).toBeGreaterThan(flat.bounds.max[0] - 1e-9);
  });
});

describe("typologies", () => {
  const briefs = {
    terraced: "A terraced stepped office tower with a public podium",
    twin: "Twin towers rising from a shared podium",
    cylindrical: "A cylindrical glass residential tower",
    rotated: "A slender tower with a spiral twist",
  } as const;
  it.each(Object.entries(briefs))("detects %s", (type, brief) => expect(detectTypology(brief.toLowerCase())).toBe(type));
  it("produces valid, structurally distinct specs", () => {
    const [terraced, twin, cyl, rot] = Object.values(briefs).map((b) => deriveBuildingSpec(b));
    expect(terraced.volumes.map((v) => v.role)).toEqual(["podium", "tower"]);
    expect(terraced.volumes[1].setbackEvery).toBeDefined();
    const towers = twin.volumes.filter((v) => v.role === "tower");
    expect(towers).toHaveLength(2);
    expect(towers[0].offsetX).toBeLessThan(0);
    expect(towers[1].offsetX).toBeGreaterThan(0);
    expect(cyl.footprint.type).toBe("circle");
    expect(rot.volumes[0].rotationDegrees).not.toBe(0);
    [terraced, twin, cyl, rot].forEach((s) => expect(computeLayout(s).slabs.length).toBeGreaterThan(10));
    // Distinct silhouettes: footprint extents differ by typology.
    const extents = [terraced, twin, cyl, rot].map((s) => computeLayout(s).bounds.max[0] - computeLayout(s).bounds.min[0]);
    expect(new Set(extents.map((e) => Math.round(e))).size).toBe(4);
  });
  it("is deterministic and reacts to parameter-bearing refinements", () => {
    expect({ ...deriveBuildingSpec("A tower", "glass"), name: "" }).toEqual({ ...deriveBuildingSpec("  A  TOWER ", "glass"), name: "" });
    expect(deriveBuildingSpec("A tower", "glass").facade.style).toBe("grid");
    expect(deriveBuildingSpec("A tower", "terracotta").facade.style).toBe("horizontal");
  });
  it("derives a valid spec for every bundled sample brief", async () => {
    const { legacySamples: sampleProjects } = await import("./legacy-fixtures");
    sampleProjects.forEach((s) => expect(buildingSpecSchema.safeParse(deriveBuildingSpec(s.prompt, s.refinement)).success).toBe(true));
  });
});

describe("cross-stacked housing", () => {
  it("builds supported crossings around two unobstructed courtyards", () => {
    const slabs = floors(deriveBuildingSpec("Cross-stacked housing bars around open courtyards"));
    const contains = (slab: (typeof slabs)[number], x: number, z: number) => {
      if (slab.shape.type !== "rectangle") return false;
      const sideX = slab.rotationY === 0 ? slab.shape.width : slab.shape.depth;
      const sideZ = slab.rotationY === 0 ? slab.shape.depth : slab.shape.width;
      return Math.abs(x - slab.x) < sideX / 2 && Math.abs(z - slab.z) < sideZ / 2;
    };
    expect(slabs).toHaveLength(21);
    for (const courtX of [-14.5, 14.5]) {
      expect(slabs.some((slab) => contains(slab, courtX, 0))).toBe(false);
    }
    for (const x of [-29, 29]) {
      for (const z of [-18.85, 18.85]) {
        expect(slabs.filter((slab) => contains(slab, x, z))).toHaveLength(9);
      }
    }
  });

  it("changes storeys, dimensions and court clearances through a new brief or refinement", () => {
    const spec = deriveBuildingSpec("Interlaced housing bars, 4 floors per bar, 120 m long bars and 15 m deep bars with 12 m clear courts", "24 m clear courts");
    expect(spec.footprint).toEqual({ type: "rectangle", width: 120, depth: 15 });
    expect(spec.volumes.map((v) => v.startFloor)).toEqual([0, 0, 0, 4, 4, 8, 8]);
    expect(spec.volumes.map((v) => v.floorCount)).toEqual(Array(7).fill(4));
    expect(spec.volumes.find((v) => v.id === "east-base")?.offsetX).toBe(39);
    expect(buildingSpecSchema.safeParse(deriveBuildingSpec("Interlace with 999 floors per bar and 999 m clear courts")).success).toBe(true);
  });
});

describe("numbers in briefs", () => {
  const PRD = "Create a 12-story mixed-use building consisting of a four-story rectangular podium and an eight-story tower above. Introduce stepped setbacks every two floors, generous terraces, and a contemporary glazed facade.";
  it("reads counts and setback rhythm", async () => {
    const { parseCounts } = await import("./typologies");
    expect(parseCounts(PRD.toLowerCase())).toEqual({ total: 12, podium: 4, tower: 8, setbackEvery: 2 });
    expect(parseCounts("a 30 floor tower")).toEqual({ total: 30 });
    expect(parseCounts("a tower with setbacks every 3 levels")).toEqual({ setbackEvery: 3 });
    expect(parseCounts("an eight story podium and a twenty-story tower")).toEqual({ podium: 8, tower: 20 });
    expect(parseCounts("a modern building with a courtyard")).toEqual({});
  });
  it("builds the principal-sample building: 4-floor podium + 8-floor tower, setbacks every 2 floors, glazed", () => {
    const spec = deriveBuildingSpec(PRD);
    const [podium, tower] = spec.volumes;
    expect([podium.role, podium.floorCount, tower.role, tower.startFloor, tower.floorCount, tower.setbackEvery]).toEqual(["podium", 4, "tower", 4, 8, 2]);
    expect(spec.facade.style).toBe("grid");
    expect(Object.values(spec.materials).some((m) => m.kind === "glass")).toBe(true);
    expect(computeLayout(spec).floors).toBe(12);
    expect(spec.roof.style).toBe("terrace");
  });
  it("uses a bare total for the tower and clamps absurd values", () => {
    expect(deriveBuildingSpec("A 20-story terraced tower").volumes[1].floorCount).toBe(16);
    expect(deriveBuildingSpec("A 500-story terraced tower").volumes.reduce((n, v) => n + v.floorCount, 0)).toBeLessThanOrEqual(110);
  });
});
