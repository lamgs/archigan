import { siftProjectV2Schema, type SiftProjectV2 } from "./contracts";
import { createWorkflowProject } from "./projects";
import { INTERLACE_BRIEF } from "./typologies";
import type { SpecEdit } from "./spec-edit";
import { addNode, branchFrom, commitVariations, connectNodes, editNodeGeometry, type RunInput } from "./workflow";

const NOW = "2026-10-08T12:00:00.000Z";

/** The secondary tower study retains its original architectural brief. */
export const PRINCIPAL_BRIEF = "Create a 12-story mixed-use building consisting of a four-story rectangular podium and an eight-story tower above. Introduce stepped setbacks every two floors, generous terraces, and a contemporary glazed facade.";

const simple = (id: string, name: string, prompt: string, refinement: string): SiftProjectV2 => createWorkflowProject({ id, name, now: NOW, prompt, refinement });

const ok = <T extends { ok: boolean }>(result: T): Extract<T, { ok: true }> => {
  if (!result.ok) throw new Error(`Sample construction failed: ${JSON.stringify(result)}`);
  return result as Extract<T, { ok: true }>;
};

/**
 * A portfolio sample: one brief, one generation, two retained branches (a follow-up prompt and a parameter
 * edit) with recorded lineage, and a Render node that renders itself when the sample is opened (`autoRender`), so the
 * image is always produced from the current geometry code and never goes stale.
 */
function buildBranchedStudy(id: string, name: string, prompt: string, promptRevision: string, edits: SpecEdit[]): SiftProjectV2 {
  const base = createWorkflowProject({ id, name, now: NOW, prompt, refinement: "" });
  let state: RunInput = { ...base.graph, artifacts: base.artifacts, jobs: base.jobs, revisions: base.revisions };

  const lane = ok(branchFrom(state, `${id}-generation`, { variation: `${id}-variation-b`, model: `${id}-model-b`, edgeA: `${id}-e-b1`, edgeB: `${id}-e-b2` }));
  state = { ...state, nodes: lane.graph.nodes, edges: lane.graph.edges };
  state = { ...state, nodes: state.nodes.map((node) => (node.id === `${id}-variation` ? { ...node, params: { ...node.params, text: promptRevision } } : node)) };
  for (const edit of edits) {
    state = ok(editNodeGeometry(state, `${id}-variation-b`, edit, { artifact: "unused", revision: "unused" }, NOW)).state;
  }

  let counter = 0;
  state = commitVariations(state, (prefix) => `${id}-snapshot-${prefix}-${(counter += 1)}`, NOW);

  // A Render node on Branch A, rendered on open.
  state = { ...state, nodes: addNode(state, "render", `${id}-render`, { x: 1290, y: 120 }).nodes };
  state = { ...state, edges: ok(connectNodes(state, { source: `${id}-variation`, sourceHandle: "spec", target: `${id}-render`, targetHandle: "model" }, `${id}-e-render`)).graph.edges };
  state = { ...state, nodes: state.nodes.map((node) => (node.id === `${id}-render` ? { ...node, params: { preset: "axonometric", mode: "shaded", lighting: "studio", background: "paper", resolution: "1600x900", autoRender: true } } : node)) };

  return siftProjectV2Schema.parse({ ...base, viewport: { x: 20, y: 40, zoom: 0.62 }, graph: { nodes: state.nodes, edges: state.edges }, artifacts: state.artifacts, jobs: state.jobs, revisions: state.revisions });
}

export const FEATURED_SAMPLE_ID = "sample-interlace";

export function buildInterlaceStudy() {
  return buildBranchedStudy(FEATURED_SAMPLE_ID, "Interlace Study", INTERLACE_BRIEF, "23 m clear courts and brick facade", [
    { op: "volume", id: "west-upper", field: "headingDegrees", value: 80 },
    { op: "volume", id: "west-upper", field: "floorCount", value: 4 },
  ]);
}

export function buildTerracedTowerStudy() {
  return buildBranchedStudy("sample-terraced-tower", "Terraced Tower Study", PRINCIPAL_BRIEF, "brick facade", [
    { op: "setback", id: "tower", every: 2, amount: 2.2 },
    { op: "volume", id: "tower", field: "taper", value: 0.2 },
  ]);
}

/** Short blurbs shown on dashboard cards. */
export const SAMPLE_BLURBS: Record<string, string> = {
  [FEATURED_SAMPLE_ID]: "Inspired by The Interlace (OMA / Ole Scheeren) · seven cross-stacked bars, two courts, and two design branches",
  "sample-terraced-tower": "12 stories: 4-floor podium + 8-floor tower, two branches, and a render",
  "sample-twin-towers": "Twin towers rising from a shared podium",
  "sample-cylinder": "A cylindrical glass residence with a tapered crown",
  "sample-tower": "A slender glass tower with a gentle twist",
  "sample-pavilion": "A low concrete archive pavilion",
};

export const sampleProjects: SiftProjectV2[] = [
  buildInterlaceStudy(),
  buildTerracedTowerStudy(),
  simple("sample-twin-towers", "Twin Towers on a Shared Podium", "Twin towers rising from a shared podium", "Glass facade"),
  simple("sample-cylinder", "Cylindrical Residence", "A cylindrical glass residential tower with a rooftop garden", ""),
  simple("sample-tower", "Spiral Habitat", "A slender glass residential tower with a gentle twist", "Create a generous public base and a rooftop garden"),
  simple("sample-pavilion", "River Archive", "A low concrete archive pavilion stretched along the river", ""),
];
