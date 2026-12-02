import assert from "node:assert/strict";
import test from "node:test";
import { grade } from "./benchmark.mts";
import { cases } from "./cases.mts";
import { compileDesign, designSchema } from "./design.mts";
import { studies, studyExamples } from "./studies.mts";

test("each precedent study exports two valid training records outside the benchmark", () => {
  const rows = studyExamples();
  const holdout = new Set(cases.map(({ id }) => id));
  assert.equal(rows.length, 2 * studies.length);
  assert.equal(new Set(rows.map(({ id }) => id)).size, rows.length);
  for (const { id, projectId, split, messages } of rows) {
    assert.equal(split, "train");
    assert.ok(!holdout.has(id) && !holdout.has(projectId));
    assert.deepEqual(messages.map(({ role }) => role), ["user", "assistant"]);
    assert.ok(compileDesign(designSchema.parse(JSON.parse(messages[1].content))).length > 0);
    if (id.endsWith("-revise")) assert.match(messages[0].content, /Source design:/);
  }
});

test("all revisions preserve the fields outside their requested edits", () => {
  const requirements = [
    [{ part: "south-bar", fields: { y: 2 } }],
    [{ part: "bridge", fields: { y: 5, depth: 6 } }],
    [{ part: "canopy", fields: { base: 5 } }],
  ];
  studies.forEach((study, index) => {
    const example = { ...study, requirements: requirements[index] };
    assert.equal(grade(example, study.target).status, "passed");
    const changed = structuredClone(study.target);
    changed.components[0].width++;
    assert.equal(grade(example, changed).status, "failed");
  });
});

test("revised geometry retains the court opening, bridge span, and canopy clearance", () => {
  const court = compileDesign(studies[0].target);
  assert.ok(court.every((cell) =>
    cell.x + cell.width <= 6 || cell.x >= 18 || cell.y + cell.depth <= 8 || cell.y >= 18));
  const bridge = compileDesign(studies[1].target).find((cell) => cell.componentId === "bridge")!;
  assert.deepEqual([bridge.x, bridge.x + bridge.width, bridge.y + bridge.depth / 2], [16, 28, 8]);
  const [room, canopy] = compileDesign(studies[2].target);
  assert.equal(canopy.base - (room.base + room.height), 2);
});
