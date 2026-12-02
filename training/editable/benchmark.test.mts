import assert from "node:assert/strict";
import test from "node:test";
import { grade, summarizeRuns } from "./benchmark.mts";
import { cases } from "./cases.mts";
import { compileDesign } from "./design.mts";

test("reference answers pass and missing and malformed predictions are visible", () => {
  for (const item of cases) {
    assert.equal(grade(item, item.target).status, "passed");
    assert.equal(grade(item, undefined).status, "missing");
    assert.equal(grade(item, {}).status, "invalid");
  }
});

test("open briefs accept distinct compliant geometry and reject a disconnected wing", () => {
  const item = cases.find((item) => item.id === "branching-pavilion")!;
  const alternate = structuredClone(item.target);
  alternate.components.find((c) => c.id === "link")!.y = 10;
  const disconnected = structuredClone(item.target);
  disconnected.components.find((c) => c.id === "link")!.y = 16;
  assert.equal(grade(item, alternate).status, "passed");
  assert.deepEqual(grade(item, disconnected).geometry, ["link spans and touches both wings"]);
  const reordered = { ...item.target, components: item.target.components.toReversed() };
  const runs = [item.target, alternate, disconnected, reordered].map((design) => ({ [item.id]: design }));
  assert.deepEqual(summarizeRuns(runs).find((result) => result.id === item.id),
    { id: item.id, passed: 3, attempts: 4, distinctPassingGeometries: 2 });
});

test("adding a market link allows new geometry while preserving existing components", () => {
  const item = cases.find((item) => item.id === "covered-market-link")!;
  const alternate = structuredClone(item.target);
  alternate.components.find((c) => c.id === "link")!.x = 22;
  assert.equal(grade(item, alternate).status, "passed");
  alternate.components.find((c) => c.id === "service-bar")!.width++;
  assert.deepEqual(grade(item, alternate).collateral, ["service-bar.width"]);
});

test("the revision widens the empty court and preserves the east wing", () => {
  const item = cases[1];
  const area = (input: unknown) => compileDesign(input)
    .filter((p) => p.componentId === "forum").reduce((sum, p) => sum + p.width * p.depth, 0);
  assert.equal(area(item.source) - area(item.target), 56);
  const changed = structuredClone(item.target);
  changed.components.find((part) => part.id === "east-wing")!.width++;
  const result = grade(item, changed);
  assert.equal(result.status, "failed");
  assert.deepEqual(result.collateral, ["east-wing.width"]);
});

test("modules instantiate at the exact pitch and geometry validation catches bad inputs", () => {
  const item = cases[2];
  assert.deepEqual(compileDesign(item.target).filter((item) => item.componentId === "bays").map((p) => p.x),
    [0, 5, 10, 15, 20, 25]);
  const changed = structuredClone(item.target);
  const first = changed.components[0];
  assert.equal(first.kind, "row");
  if (first.kind === "row") first.pitch = 1;
  assert.equal(grade(item, changed).status, "invalid");
  const courtyard = structuredClone(cases[0].target);
  courtyard.components[1].x = -1;
  assert.equal(grade(cases[0], courtyard).status, "invalid");
});
