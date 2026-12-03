import type { Artifact, DesignNode } from "./contracts";
import type { FlowGraph } from "./workflow";

export type ImportKind = "reference-image" | "model-glb";
export const REFERENCE_ROLES = ["Design evidence", "Style reference", "Presentation"] as const;
export const IMPORT_LIMITS: Record<ImportKind, number> = { "reference-image": 12 * 1024 * 1024, "model-glb": 32 * 1024 * 1024 };

export function importedAsset(input: {
  kind: ImportKind;
  id: string;
  filename: string;
  now: string;
  position: DesignNode["position"];
  metadata: Artifact["metadata"];
  label?: string;
}) {
  const node: DesignNode = {
    id: input.id,
    type: input.kind === "model-glb" ? "imported-model" : "reference",
    position: input.position,
    params: { label: input.label ?? input.filename, ...(input.kind === "reference-image" ? { role: REFERENCE_ROLES[0] } : {}) },
    artifactId: input.id,
  };
  const artifact: Artifact = {
    id: input.id,
    kind: input.kind,
    sourceNodeId: input.id,
    createdAt: input.now,
    storageKey: input.id,
    metadata: { ...input.metadata, origin: "import", filename: input.filename },
  };
  return { node, artifact };
}

export function hasStudyContent(graph: FlowGraph) {
  return graph.nodes.some((node) => (node.type === "prompt" && String(node.params.text ?? "").trim()) || ((node.type === "reference" || node.type === "imported-model") && node.artifactId));
}
