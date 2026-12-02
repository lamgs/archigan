import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { isDeepStrictEqual } from "node:util";
import { z } from "zod";
import { cases, type Case } from "./cases.mts";
import { compileDesign, designSchema, planSvg } from "./design.mts";

const system = "Return only a complete JSON building definition, version 1, units m. " +
  "Coordinates x and y are the minimum plan corner, base is elevation. " +
  "Use mass for rectangular solids, court for voids through their named host, and row for repeated solids. " +
  "Every component needs a stable id. For revisions preserve all unrequested fields and components.";

export function grade(test: Case, input: unknown) {
  if (input === undefined) return { id: test.id, status: "missing" };
  const parsed = designSchema.safeParse(input);
  if (!parsed.success) return { id: test.id, status: "invalid", errors: parsed.error.issues };
  const parts = new Map(parsed.data.components.map((part) => [part.id, part]));
  const missed = test.requirements.flatMap(({ part, fields }) =>
    Object.entries(fields).filter(([key, value]) =>
      Reflect.get(parts.get(part) ?? {}, key) !== value).map(([key]) => `${part}.${key}`),
  );
  const collateral = test.source?.components.flatMap((part) => {
    const revised = parts.get(part.id);
    if (!revised) return [part.id];
    const allowed = test.requirements.find(({ part: id }) => id === part.id)?.fields ?? {};
    return Object.entries(part).filter(([key, value]) =>
      !Object.hasOwn(allowed, key) && !isDeepStrictEqual(Reflect.get(revised, key), value),
    ).map(([key]) => `${part.id}.${key}`);
  }) ?? [];
  const expectedIds = new Set(test.target.components.map(({ id }) => id));
  const unexpected = [...parts.keys()].filter((id) => !expectedIds.has(id));
  const geometry = missed.length || unexpected.length ? [] : test.checkGeometry?.(compileDesign(parsed.data)) ?? [];
  return { id: test.id, status: missed.length || collateral.length || unexpected.length || geometry.length ? "failed" : "passed",
    missed, collateral, unexpected, geometry };
}

export function summarizeRuns(runs: Record<string, unknown>[]) {
  return cases.map((test) => {
    const variants = new Set<string>();
    let passed = 0;
    for (const outputs of runs) {
      const design = Object.hasOwn(outputs, test.id) ? outputs[test.id] : undefined;
      if (grade(test, design).status !== "passed") continue;
      passed++;
      if (test.checkGeometry) {
        const cells = compileDesign(design).map(({ x, y, width, depth, base, height }) =>
          JSON.stringify([x, y, width, depth, base, height]));
        variants.add(JSON.stringify(cells.sort()));
      }
    }
    return { id: test.id, passed, attempts: runs.length,
      distinctPassingGeometries: test.checkGeometry ? variants.size : undefined };
  });
}

function json(path: string, value: unknown) {
  writeFileSync(path, JSON.stringify(value, null, 2) + "\n");
}

function readPredictions(path: string) {
  return z.record(z.string(), z.unknown()).parse(JSON.parse(readFileSync(path, "utf8")));
}

const [action, path, ...otherPaths] = process.argv.slice(2);
if (import.meta.main && action === "prepare" && path) {
  mkdirSync(path, { recursive: true });
  for (const { id, reference } of cases) {
    if (reference) writeFileSync(join(path, id + ".svg"), planSvg(reference));
  }
  json(join(path, "schema.json"), z.toJSONSchema(designSchema));
  json(join(path, "prompts.json"), cases.map(({ id, brief, source, reference }) => ({
    id, system, brief, source, image: reference ? id + ".svg" : undefined,
  })));
} else if (import.meta.main && action === "grade" && path) {
  const outputs = readPredictions(path);
  const results = cases.map((test) => grade(test, Object.hasOwn(outputs, test.id) ? outputs[test.id] : undefined));
  console.log(JSON.stringify({ passed: results.filter((result) => result.status === "passed").length, results }, null, 2));
} else if (import.meta.main && action === "variants" && path) {
  console.log(JSON.stringify(summarizeRuns([path, ...otherPaths].map(readPredictions)), null, 2));
} else if (import.meta.main) {
  console.error("Usage: node training/editable/benchmark.mts prepare <directory> | grade <predictions.json> | variants <predictions.json> [...]");
  process.exitCode = 1;
}
