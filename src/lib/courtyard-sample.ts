import type { SiftProjectV2 } from "./contracts";
import { importedAsset } from "./import-assets";
import { DEFAULT_VIEWER_SETTINGS } from "./viewer";

const now = "2026-12-03T00:00:00.000Z";
export const COURTYARD_SAMPLE_ID = "sample-oblique-courtyard";
export const COURTYARD_NAME = "Oblique Courtyard Study";

/** The three images and the mesh are exported from the same original Blender scene. */
export function buildCourtyardSample(): SiftProjectV2 {
  const reference = importedAsset({
    kind: "reference-image", id: "courtyard-overhead", filename: "oblique-courtyard-top.webp", now,
    position: { x: 45, y: 170 }, label: "Courtyard from above", metadata: { width: 900, height: 760 },
  });
  const model = importedAsset({
    kind: "model-glb", id: "courtyard-model", filename: "oblique-courtyard.glb", now,
    position: { x: 355, y: 70 }, label: "Oblique Courtyard", metadata: {
      units: "m", dimensions: [106, 29.715, 102],
      parts: Array.from({ length: 6 }, (_, i) => `Housing bar 0${i + 1}`),
    },
  });
  const cover = importedAsset({
    kind: "reference-image", id: "courtyard-cover", filename: "oblique-courtyard.webp", now,
    position: { x: 0, y: 0 }, metadata: {},
  });
  const exterior = importedAsset({
    kind: "reference-image", id: "courtyard-exterior", filename: "oblique-courtyard-oblique.webp", now,
    position: { x: 935, y: 170 }, label: "Low oblique view", metadata: { width: 900, height: 610 },
  });
  model.node.params.previewArtifactId = cover.artifact.id;
  cover.artifact.sourceNodeId = model.node.id;
  exterior.node.params.role = "Presentation";

  const assets = [reference, model, cover, exterior];
  return {
    schemaVersion: 2, id: COURTYARD_SAMPLE_ID, name: COURTYARD_NAME, createdAt: now, updatedAt: now,
    viewport: { x: 24, y: 35, zoom: 0.85 },
    graph: {
      nodes: [reference.node, model.node, exterior.node],
      edges: [{ id: "courtyard-context", source: reference.node.id, sourcePort: "image", target: model.node.id, targetPort: "reference" }],
    },
    artifacts: Object.fromEntries(assets.map(({ artifact }) => [artifact.id, artifact])),
    jobs: {}, revisions: {}, settings: { provider: "procedural", viewer: { ...DEFAULT_VIEWER_SETTINGS, preset: "axonometric" } },
  };
}
