"use client";

import { Handle, Position, type Node, type NodeProps } from "@xyflow/react";
import type { BuildingSpec, DesignNodeType } from "@/lib/contracts";
import { NODE_PORTS } from "@/lib/graph";
import type { CameraPreset } from "@/lib/viewer";
import { NODE_LABELS } from "@/lib/workflow";
import { RenderThumbnail, StudyThumbnail } from "./study-thumbnail";

export type StudioNodeData = {
  type: DesignNodeType;
  params: Record<string, unknown>;
  artifactId?: string;
  status: "ready" | "stale" | "pending" | "blocked";
  message: string;
  busy?: boolean;
  summary: string;
  thumbnailSpec?: BuildingSpec;
  thumbnailAsset?: string;
  onInspectMesh?: (id: string, preset: CameraPreset) => void;
  nextTypes: DesignNodeType[];
  onText: (id: string, value: string) => void;
  onAdd: (sourceId: string, type: DesignNodeType) => void;
  onRun: (id: string) => void;
  onBranch: (id: string) => void;
  onCommit: () => void;
} & Record<string, unknown>;

export type StudioFlowNode = Node<StudioNodeData, "studio">;

const EYEBROW: Record<DesignNodeType, string> = { prompt: "Intent", generation: "Generate", variation: "Direct", model: "Model", render: "Render", reference: "Image", "imported-model": "3D mesh" };
const STATUS_LABEL = { ready: "Ready", stale: "Out of date", pending: "Needs render", blocked: "Waiting" } as const;

const GLYPHS: Record<DesignNodeType, React.ReactNode> = {
  prompt: <path d="M3 4h10M3 8h10M3 12h6" />,
  generation: <path d="M8 2l1.6 4.4L14 8l-4.4 1.6L8 14l-1.6-4.4L2 8l4.4-1.6z" />,
  variation: <path d="M4 3v4a3 3 0 0 0 3 3h5M4 3L2 5m2-2l2 2M12 7l2 3-2 3" />,
  model: <path d="M8 2l5 2.8v6.4L8 14l-5-2.8V4.8zM8 8.4V14M3 4.8l5 3.6 5-3.6" />,
  reference: <path d="M2 3h12v10H2zM2 11l4-4 3 3 2-2 3 3M11 6h.1" />,
  "imported-model": <path d="M8 2l5 2.8v6.4L8 14l-5-2.8V4.8zM8 8.4V14M3 4.8l5 3.6 5-3.6" />,
  render: <path d="M2 5h2.5l1-1.5h5L11.5 5H14v8H2zM8 11.2a2.4 2.4 0 1 0 0-4.8 2.4 2.4 0 0 0 0 4.8z" />,
};

/** Small inline glyph for a node type; shared by the cards and the vertical add toolbar. */
export function NodeGlyph({ type }: { type: DesignNodeType }) {
  return <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">{GLYPHS[type]}</svg>;
}

export function StudioNode({ id, data, selected }: NodeProps<StudioFlowNode>) {
  const ports = NODE_PORTS[data.type];
  const imported = data.type === "reference" || data.type === "imported-model";
  const label = typeof data.params.label === "string" ? data.params.label : "";
  const editable = data.type === "prompt" || data.type === "variation";
  const showRun = data.type === "generation";
  const showRender = data.type === "render" && data.status !== "blocked";
  const showBranch = Boolean(selected) && (data.type === "generation" || data.type === "variation") && data.status !== "blocked";
  const text = typeof data.params.text === "string" ? data.params.text : "";
  return (
    <article className={`studio-node studio-node--${data.type} ${selected ? "is-selected" : ""}`} data-status={data.status} data-busy={data.busy ? "true" : undefined} aria-label={`${NODE_LABELS[data.type]} node`}>
      {ports.inputs.map((port, index) => (
        <Handle key={port.id} id={port.id} type="target" position={Position.Left} className={`port port--${port.kind}`} title={`Input: ${port.kind}`} style={{ top: `${50 + index * 18}%` }} />
      ))}
      <header className="studio-node__topline">
        <i className="studio-node__glyph" aria-hidden="true"><NodeGlyph type={data.type} /></i>
        <span>{EYEBROW[data.type]}</span>
        <em className={`status status--${data.status}`} title={data.message}>{STATUS_LABEL[data.status]}</em>
      </header>
      <div className="studio-node__body">
        <h2>{imported && label ? label : NODE_LABELS[data.type]}{!imported && label ? <small className="node-label"> · {label}</small> : null}</h2>
        {data.thumbnailSpec && !editable && <StudyThumbnail spec={data.thumbnailSpec} />}
        {data.thumbnailAsset && <RenderThumbnail storageKey={data.thumbnailAsset} alt={imported ? label : undefined} reserve={imported} />}
        {editable ? (
          <div className={data.thumbnailSpec ? "studio-node__refinement" : undefined}>
            {data.thumbnailSpec && <StudyThumbnail spec={data.thumbnailSpec} />}
            <textarea
              className="nodrag nowheel"
              aria-label={data.type === "prompt" ? "Design brief" : "Refinement"}
              value={text}
              rows={3}
              maxLength={data.type === "prompt" ? 800 : 400}
              placeholder={data.type === "prompt" ? "Describe the building, material, and organization…" : "Optional: terraces, twist, glass…"}
              onChange={(event) => data.onText(id, event.target.value)}
              onBlur={data.onCommit}
            />
          </div>
        ) : (
          <p>{data.status === "blocked" || data.status === "pending" ? data.message : data.summary}</p>
        )}
        {data.type === "imported-model" && data.onInspectMesh && (
          <div className="node-next nodrag" role="group" aria-label="Inspect model views">
            <button type="button" onClick={() => data.onInspectMesh?.(id, "axonometric")}>Open 3D</button>
            <button type="button" onClick={() => data.onInspectMesh?.(id, "top")}>Top</button>
            <button type="button" onClick={() => data.onInspectMesh?.(id, "front")}>Front</button>
          </div>
        )}
        {(showRun || showRender || showBranch) && (
          <div className="studio-node__actions">
            {showRun && <button type="button" className="nodrag node-run" onClick={() => data.onRun(id)}>{data.artifactId ? "Run again" : "Run"}</button>}
            {showRender && <button type="button" className="nodrag node-run" onClick={() => data.onRun(id)}>{data.artifactId ? "Render again" : "Render"}</button>}
            {showBranch && <button type="button" className="nodrag node-branch" onClick={() => data.onBranch(id)}>Branch ⑂</button>}
          </div>
        )}
        {data.status === "stale" && <p className="node-note">The upstream prompt changed — run again to update.</p>}
        {selected && data.nextTypes.length > 0 && (
          <div className="node-next nodrag" role="group" aria-label="Add next node">
            <span>Add next</span>
            {data.nextTypes.map((type) => <button type="button" key={type} onClick={() => data.onAdd(id, type)}>{NODE_LABELS[type]}</button>)}
          </div>
        )}
      </div>
      {ports.outputs.map((port, index) => (
        <Handle key={port.id} id={port.id} type="source" position={Position.Right} className={`port port--${port.kind}`} title={`Output: ${port.kind}`} style={{ top: `${50 + index * 18}%` }} />
      ))}
    </article>
  );
}
