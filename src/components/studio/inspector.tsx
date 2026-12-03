"use client";

import { useState } from "react";
import type { Artifact, BuildingSpec, DesignNode, Provider } from "@/lib/contracts";
import { BACKGROUNDS, LIGHTING, RESOLUTIONS, type RenderSettings, type ResolutionId } from "@/lib/render-settings";
import { LIMITS, type SpecEdit } from "@/lib/spec-edit";
import { CAMERA_PRESETS, MODE_LABELS, PRESET_LABELS, VIEW_MODES } from "@/lib/viewer";
import type { GenerationJob } from "@/lib/contracts";
import { describeJob, isActiveJob } from "@/lib/hosted";
import { isHostedProvider, isSupportedProvider, providerLabel, providerSupportsCancel, type ProviderCatalog } from "@/lib/provider-meta";
import { ProviderPicker } from "./provider-picker";
import { REFERENCE_ROLES } from "@/lib/import-assets";
import { INTERPRETER_HELP } from "@/lib/typologies";
import { NODE_LABELS, type LineageEntry } from "@/lib/workflow";

type Limit = { min: number; max: number; step: number };

/** Commits on blur/Enter so a generation-node edit creates one revision, not one per keystroke. */
function NumberField({ label, value, limit, onCommit }: { label: string; value: number; limit: Limit; onCommit: (value: number) => void }) {
  const [edit, setEdit] = useState<{ base: number; text: string }>({ base: value, text: String(value) });
  // Re-sync the draft when the committed value changes from outside (derived state, no effect needed).
  const draft = edit.base === value ? edit.text : String(value);
  const setDraft = (text: string) => setEdit({ base: value, text });
  const commit = () => {
    const parsed = Number(draft);
    if (draft.trim() === "" || !Number.isFinite(parsed)) return setDraft(String(value));
    if (parsed !== value) onCommit(parsed);
  };
  return (
    <label className="field">
      <span>{label}</span>
      <input type="number" inputMode="decimal" value={draft} min={limit.min} max={limit.max} step={limit.step} onChange={(event) => setDraft(event.target.value)} onBlur={commit} onKeyDown={(event) => event.key === "Enter" && event.currentTarget.blur()} />
    </label>
  );
}

function SelectField<T extends string>({ label, value, options, onChange }: { label: string; value: T; options: readonly T[]; onChange: (value: T) => void }) {
  return (
    <label className="field">
      <span>{label}</span>
      <select value={value} onChange={(event) => onChange(event.target.value as T)}>{options.map((option) => <option key={option} value={option}>{option}</option>)}</select>
    </label>
  );
}

function Geometry({ spec, onEdit }: { spec: BuildingSpec; onEdit: (edit: SpecEdit) => void }) {
  const [volumeId, setVolumeId] = useState(spec.volumes[0]?.id ?? "");
  const volume = spec.volumes.find((item) => item.id === volumeId) ?? spec.volumes[0];
  const fp = spec.footprint;
  return (
    <div className="inspector__group">
      <fieldset>
        <legend>Footprint</legend>
        <SelectField label="Shape" value={fp.type} options={["rectangle", "circle"] as const} onChange={(type) => onEdit({ op: "footprintType", type })} />
        {fp.type === "rectangle" ? (
          <>
            <NumberField label="Width (m)" value={fp.width} limit={LIMITS.width} onCommit={(width) => onEdit({ op: "footprint", width })} />
            <NumberField label="Depth (m)" value={fp.depth} limit={LIMITS.depth} onCommit={(depth) => onEdit({ op: "footprint", depth })} />
          </>
        ) : (
          <NumberField label="Radius (m)" value={fp.radius} limit={LIMITS.radius} onCommit={(radius) => onEdit({ op: "footprint", radius })} />
        )}
        <NumberField label="Floor height (m)" value={spec.floorHeight} limit={LIMITS.floorHeight} onCommit={(value) => onEdit({ op: "floorHeight", value })} />
      </fieldset>

      {volume && (
        <fieldset>
          <legend>Volume</legend>
          <SelectField label="Edit" value={volume.id} options={spec.volumes.map((item) => item.id)} onChange={setVolumeId} />
          <NumberField label="Floors" value={volume.floorCount} limit={LIMITS.floorCount} onCommit={(value) => onEdit({ op: "volume", id: volume.id, field: "floorCount", value })} />
          <NumberField label="Start floor" value={volume.startFloor} limit={LIMITS.startFloor} onCommit={(value) => onEdit({ op: "volume", id: volume.id, field: "startFloor", value })} />
          <NumberField label="Scale" value={volume.footprintScale} limit={LIMITS.footprintScale} onCommit={(value) => onEdit({ op: "volume", id: volume.id, field: "footprintScale", value })} />
          <NumberField label="Offset X (m)" value={volume.offsetX} limit={LIMITS.offsetX} onCommit={(value) => onEdit({ op: "volume", id: volume.id, field: "offsetX", value })} />
          <NumberField label="Offset Z (m)" value={volume.offsetZ} limit={LIMITS.offsetZ} onCommit={(value) => onEdit({ op: "volume", id: volume.id, field: "offsetZ", value })} />
          <NumberField label="Orientation (°)" value={volume.headingDegrees ?? 0} limit={LIMITS.headingDegrees} onCommit={(value) => onEdit({ op: "volume", id: volume.id, field: "headingDegrees", value })} />
          <NumberField label="Twist (°)" value={volume.rotationDegrees} limit={LIMITS.rotationDegrees} onCommit={(value) => onEdit({ op: "volume", id: volume.id, field: "rotationDegrees", value })} />
          <NumberField label="Taper" value={volume.taper} limit={LIMITS.taper} onCommit={(value) => onEdit({ op: "volume", id: volume.id, field: "taper", value })} />
          <NumberField label="Setback every (floors, 0 = none)" value={volume.setbackEvery ?? 0} limit={{ ...LIMITS.setbackEvery, min: 0 }} onCommit={(value) => onEdit({ op: "setback", id: volume.id, every: value === 0 ? null : value })} />
          {volume.setbackEvery !== undefined && <NumberField label="Setback amount (m)" value={volume.setbackAmount ?? 0} limit={LIMITS.setbackAmount} onCommit={(amount) => onEdit({ op: "setback", id: volume.id, every: volume.setbackEvery ?? 1, amount })} />}
        </fieldset>
      )}

      <fieldset>
        <legend>Facade &amp; roof</legend>
        <SelectField label="Facade" value={spec.facade.style} options={["solid", "horizontal", "vertical", "grid"] as const} onChange={(style) => onEdit({ op: "facade", style })} />
        <NumberField label="Glazing (0–1)" value={spec.facade.glazingRatio} limit={LIMITS.glazingRatio} onCommit={(glazingRatio) => onEdit({ op: "facade", glazingRatio })} />
        <SelectField label="Roof" value={spec.roof.style} options={["flat", "terrace", "crown"] as const} onChange={(style) => onEdit({ op: "roof", style })} />
      </fieldset>

      <fieldset>
        <legend>Materials</legend>
        {Object.entries(spec.materials).map(([id, material]) => (
          <div className="field field--material" key={id}>
            <span>{id}</span>
            <input type="color" aria-label={`${id} colour`} value={material.color} onChange={(event) => onEdit({ op: "material", id, color: event.target.value })} />
            <select aria-label={`${id} kind`} value={material.kind} onChange={(event) => onEdit({ op: "material", id, kind: event.target.value as typeof material.kind })}>{["clay", "concrete", "glass", "metal"].map((kind) => <option key={kind}>{kind}</option>)}</select>
          </div>
        ))}
      </fieldset>
    </div>
  );
}

export type RenderPanelState = {
  settings: RenderSettings;
  resolutions: ResolutionId[];
  gpuKnown: boolean;
  busy: boolean;
  error: string | null;
  imageUrl: string | null;
  imageInfo: string | null;
  fresh: boolean;
};

function RenderPanel({ state, canRender, onSetting, onRender }: { state: RenderPanelState; canRender: boolean; onSetting: (key: keyof RenderSettings, value: string) => void; onRender: () => void }) {
  const { settings } = state;
  return (
    <div className="inspector__group">
      <fieldset>
        <legend>Camera &amp; look</legend>
        <label className="field"><span>Camera</span><select value={settings.preset} onChange={(event) => onSetting("preset", event.target.value)}>{CAMERA_PRESETS.map((item) => <option key={item} value={item}>{PRESET_LABELS[item]}</option>)}</select></label>
        <label className="field"><span>Material view</span><select value={settings.mode} onChange={(event) => onSetting("mode", event.target.value)}>{VIEW_MODES.map((item) => <option key={item} value={item}>{MODE_LABELS[item]}</option>)}</select></label>
        <label className="field"><span>Lighting</span><select value={settings.lighting} onChange={(event) => onSetting("lighting", event.target.value)}>{LIGHTING.map((item) => <option key={item}>{item}</option>)}</select></label>
        <label className="field"><span>Background</span><select value={settings.background} onChange={(event) => onSetting("background", event.target.value)}>{BACKGROUNDS.map((item) => <option key={item}>{item}</option>)}</select></label>
      </fieldset>
      <fieldset>
        <legend>Output</legend>
        <label className="field"><span>Resolution</span>
          <select value={settings.resolution} disabled={state.resolutions.length === 0} onChange={(event) => onSetting("resolution", event.target.value)}>
            {state.resolutions.length === 0 && <option>{state.gpuKnown ? "Unavailable" : "Checking device…"}</option>}
            {state.resolutions.map((id) => <option key={id} value={id}>{RESOLUTIONS[id].label}</option>)}
            {state.resolutions.length > 0 && !state.resolutions.includes(settings.resolution) && <option value={settings.resolution} disabled>{RESOLUTIONS[settings.resolution].label} — not supported here</option>}
          </select>
        </label>
        {state.gpuKnown && state.resolutions.length === 0 && <p role="alert" className="inspector__error">This browser cannot create WebGL images, so renders are unavailable here. Try a different browser or enable hardware acceleration.</p>}
        {state.gpuKnown && state.resolutions.length > 0 && !state.resolutions.includes("1920x1080") && <p className="inspector__hint">1920 × 1080 is not offered on this device.</p>}
        <button type="button" className="ghost-button" disabled={!canRender || state.busy || !state.resolutions.includes(settings.resolution)} onClick={onRender}>{state.busy ? "Rendering…" : "Render PNG"}</button>
        {state.error && <p role="alert" className="inspector__error">{state.error}</p>}
      </fieldset>
      {state.imageUrl && (
        <fieldset>
          <legend>Latest render</legend>
          <img className="render-preview" src={state.imageUrl} alt="Latest render of the selected model" />
          <p className="inspector__hint">{state.imageInfo}{state.fresh ? "" : " · out of date"}</p>
          <a className="ghost-button render-download" href={state.imageUrl} download={`sift-render-${settings.resolution}.png`}>Download PNG</a>
        </fieldset>
      )}
    </div>
  );
}

export type HostedPanelState = {
  configured: boolean;
  accessCode: string;
  job?: GenerationJob;
  error: string | null;
  modelInfo: string | null;
  cannotCancelNotice: boolean;
};

function HostedSection({ provider, catalog, state, onAccessCode, onCancel, onDownload }: { provider: Provider; catalog: ProviderCatalog | null; state: HostedPanelState; onAccessCode: (value: string) => void; onCancel: () => void; onDownload: () => void }) {
  const { job } = state;
  const active = job ? isActiveJob(job) : false;
  const label = providerLabel(provider, catalog ?? undefined);
  const jobLabel = job ? providerLabel(job.provider, catalog ?? undefined) : label;
  const jobCanCancel = job ? providerSupportsCancel(job.provider, catalog ?? undefined) : false;
  return (
    <fieldset>
      <legend>Hosted job · {label}</legend>
      {!state.configured && <p className="inspector__hint">Hosted generation is not available on this server. The local provider keeps working.</p>}
      {state.configured && (
        <label className="field field--stack"><span>Access code (memory only)</span><input type="password" autoComplete="off" value={state.accessCode} onChange={(event) => onAccessCode(event.target.value)} /></label>
      )}
      {job && (
        <>
          <p className="inspector__hint" role="status">{describeJob(job)}</p>
          {active && <div className="progress" role="progressbar" aria-valuenow={job.progress ?? 0} aria-valuemin={0} aria-valuemax={100}><i style={{ width: `${job.progress ?? 0}%` }} /></div>}
          {active && !state.accessCode && <p className="inspector__hint">Enter the access code to resume checking this task after a reload.</p>}
          {active && <button type="button" className="ghost-button" onClick={onCancel}>{job.status === "queued" && jobCanCancel ? "Cancel task" : "Stop waiting"}</button>}
          {active && !jobCanCancel && <p className="inspector__hint">{jobLabel} tasks cannot be cancelled; this app can only stop waiting, and the credits may still be spent.</p>}
          {state.cannotCancelNotice && <p className="inspector__hint">{jobCanCancel ? `${jobLabel} cannot cancel a task that is already running, so this app stopped waiting; the credits for it may still be spent.` : `${jobLabel} cannot cancel tasks, so this app only stopped waiting; the credits for it may still be spent.`}</p>}
        </>
      )}
      {state.error && <p role="alert" className="inspector__error">{state.error}</p>}
      {state.modelInfo && <button type="button" className="ghost-button" onClick={onDownload}>Download GLB · {state.modelInfo}</button>}
    </fieldset>
  );
}

type Props = {
  node?: DesignNode;
  imported?: Artifact;
  onReferenceRole?: (role: string) => void;
  spec?: BuildingSpec;
  blockedMessage?: string;
  provider: Provider;
  catalog: ProviderCatalog | null;
  revisionCount: number;
  versions: LineageEntry[];
  onRestore: (artifactId: string) => void;
  collapsed: boolean;
  error: string | null;
  onToggle: () => void;
  onProvider: (provider: Provider) => void;
  onEdit: (edit: SpecEdit) => void;
  onClearEdits: () => void;
  render: RenderPanelState;
  canRender: boolean;
  onRenderSetting: (key: keyof RenderSettings, value: string) => void;
  onRender: () => void;
  hosted: HostedPanelState;
  onAccessCode: (value: string) => void;
  onCancelJob: () => void;
  onDownloadHosted: () => void;
  onDeleteNode: () => void;
};

export function Inspector({ node, imported, onReferenceRole, spec, blockedMessage, provider, catalog, revisionCount, versions, onRestore, collapsed, error, onToggle, onProvider, onEdit, onClearEdits, render, canRender, onRenderSetting, onRender, hosted, onAccessCode, onCancelJob, onDownloadHosted, onDeleteNode }: Props) {
  const importedParts = Array.isArray(imported?.metadata.parts) ? imported.metadata.parts.filter((part): part is string => typeof part === "string") : [];
  const editable = node && (node.type === "generation" || node.type === "variation") && spec;
  return (
    <aside className={`inspector ${collapsed ? "is-collapsed" : "is-open"}`} aria-label="Node inspector">
      <header>
        <div><span className="section-kicker">Inspector</span><h2>{node ? NODE_LABELS[node.type] : "Nothing selected"}</h2>{!node && <p className="inspector__empty">Select a node to edit it.</p>}</div>
        {(node || !collapsed) && <button type="button" onClick={onToggle} aria-expanded={!collapsed} aria-label={collapsed ? "Expand inspector" : "Collapse inspector"}><svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false"><path d={collapsed ? "M4 6l4 4 4-4" : "M4 10l4-4 4 4"} /></svg></button>}
      </header>
      {!collapsed && (
        <div className="inspector__body">
          {!node && <p className="inspector__hint">Select a node on the canvas to see its settings.</p>}
          {node?.type === "prompt" && <p className="inspector__hint">Write the brief in the node. {String(node.params.text ?? "").length}/800 characters. Connect it to a Generation node, then press Run.</p>}
          {(node?.type === "prompt" || node?.type === "variation") && <p className="inspector__hint">{INTERPRETER_HELP}</p>}
          {node?.type === "generation" && (
            <ProviderPicker provider={provider} catalog={catalog} onProvider={onProvider} />
          )}
          {node?.type === "generation" && (isHostedProvider(provider) || (hosted.job && (isActiveJob(hosted.job) || !isSupportedProvider(hosted.job.provider)))) && <HostedSection provider={isHostedProvider(provider) ? provider : (hosted.job?.provider ?? provider)} catalog={catalog} state={hosted} onAccessCode={onAccessCode} onCancel={onCancelJob} onDownload={onDownloadHosted} />}
          {editable && spec && (
            <>
              <p className="inspector__hint">{node.type === "generation" ? `Each change creates a new revision; earlier versions are kept (${revisionCount} so far).` : "Changes are stored on this variation; the source model stays untouched."}</p>
              {error && <p role="alert" className="inspector__error">{error}</p>}
              <Geometry key={node.id + spec.volumes.map((v) => v.id).join()} spec={spec} onEdit={onEdit} />
              {node.type === "variation" && Array.isArray(node.params.edits) && node.params.edits.length > 0 && <button type="button" className="ghost-button" onClick={onClearEdits}>Clear parameter edits</button>}
            </>
          )}
          {versions.length > 0 && node && node.type !== "render" && (
            <fieldset>
              <legend>Versions &amp; lineage</legend>
              <ol className="versions">
                {versions.map((entry, index) => (
                  <li key={entry.artifactId} className={entry.current ? "is-current" : ""}>
                    <strong>v{index + 1}{entry.current ? " · current" : ""}</strong>
                    <span>{entry.instruction}</span>
                    <small>{entry.origin} · {new Date(entry.createdAt).toLocaleTimeString()}</small>
                    {!entry.current && node.type === "generation" && <button type="button" onClick={() => onRestore(entry.artifactId)}>Use this version</button>}
                  </li>
                ))}
              </ol>
            </fieldset>
          )}
          {node && (node.type === "generation" || node.type === "variation") && !spec && <p className="inspector__hint">{blockedMessage || "Run the generation to unlock geometry controls."}</p>}
          {node?.type === "reference" && imported && (
            <fieldset>
              <legend>Source image</legend>
              <p className="inspector__hint">{String(imported.metadata.filename)} · {String(imported.metadata.width)} × {String(imported.metadata.height)} px</p>
              <SelectField label="Reference role" value={REFERENCE_ROLES.find((role) => role === node.params.role) ?? REFERENCE_ROLES[0]} options={REFERENCE_ROLES} onChange={(role) => onReferenceRole?.(role)} />
            </fieldset>
          )}
          {node?.type === "imported-model" && imported && (
            <fieldset>
              <legend>Source model</legend>
              <p className="inspector__hint">{String(imported.metadata.filename)} · GLB mesh</p>
              <p className="inspector__hint">View and export the original mesh. Geometry editing is available on procedural models.</p>
              {Array.isArray(imported.metadata.dimensions) && <p className="inspector__hint">Bounds (X × Y × Z) {imported.metadata.dimensions.map((value) => Number(value).toFixed(1)).join(" × ")} m</p>}
              {importedParts.length > 0 && <details><summary>Named parts ({importedParts.length})</summary><ul>{importedParts.map((part, i) => <li key={i}>{part}</li>)}</ul></details>}
            </fieldset>
          )}
          {node?.type === "model" && <p className="inspector__hint">This node displays the upstream model. Edit geometry on its Generation or Variation node; camera presets and display modes are in the viewer toolbar.</p>}
          {node?.type === "render" && <RenderPanel state={render} canRender={canRender} onSetting={onRenderSetting} onRender={onRender} />}
          {node && (
            <fieldset className="inspector__danger">
              <legend>Node</legend>
              <button type="button" className="ghost-button danger-button" onClick={onDeleteNode} title="Delete node and its connections (Delete). Undo brings it back.">Delete node</button>
              <p className="inspector__hint">Removes this node and its connections. Earlier versions stay in history, and Undo restores it.</p>
            </fieldset>
          )}
        </div>
      )}
    </aside>
  );
}
