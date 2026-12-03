# Architecture and data contracts

This document describes the implemented P0 and S1 foundations and the planned S2–S4 boundaries. [Product Requirements](PRODUCT_REQUIREMENTS.md#capability-map) define capabilities, [Implementation Plan](IMPLEMENTATION_PLAN.md) defines delivery order, and [Decisions](DECISIONS.md) record the rationale.

## System shape

```text
Browser (Next.js App Router, client-rendered studio)
  React Flow board ─┐
  Inspector ────────┼─▶ src/lib/workflow.ts   pure domain: evaluate, connect, run, edit, branch, snapshot, render, restore
  3D viewer (R3F) ──┘   src/lib/geometry.ts   BuildingSpec → per-floor slabs         (no rendering dependencies)
        │               src/lib/typologies.ts prompt → BuildingSpec (offline "local interpreter")
        │               src/lib/contracts.ts  Zod schemas — the compatibility boundary (schema v2)
        ├─ src/lib/storage.ts ─▶ IndexedDB: `sift-projects` (project records) + `sift-assets` (render PNGs, hosted GLBs)
        └─ /api/generate/* ──▶ src/lib/providers/* (server only): provider registry + adapters (Tripo), access-code + rate guard

Legacy PyTorch prototype (legacy/): preserved for provenance, disconnected from the product.
```

The browser owns project state and procedural generation. Next.js route handlers are the **only** code that may read provider credentials or call paid APIs. UI components never touch IndexedDB or vendor payloads directly.

## Source map

| Path | Responsibility |
| --- | --- |
| `src/lib/contracts.ts` | Zod schemas: `BuildingSpec`, `Artifact`, `GenerationJob`, `DesignNode/Edge`, `DesignRevision`, `SiftProjectV2` (+ legacy v1 for migration) |
| `src/lib/graph.ts` | Port kinds per node type; `validateConnection` (type, duplicate input, cycles) |
| `src/lib/workflow.ts` | `evaluateGraph`, `runGeneration`, `editNodeGeometry`, `branchFrom`, `commitVariations`, `recordRender`, `versionsOf`, `restoreVersion`, `previewSpec` |
| `src/lib/spec-edit.ts` | Serializable `SpecEdit` operations validated through `buildingSpecSchema` + complexity budget |
| `src/lib/geometry.ts`, `three-building.ts`, `viewer.ts` | Layout, mesh building/disposal, camera presets and framing |
| `src/lib/render-settings.ts`, `render-image.ts` | Render settings/keys/resolution support; offscreen PNG renderer |
| `src/lib/limits.ts` | Triangle/mesh budgets |
| `src/lib/migrate.ts`, `backup.ts` | v1→v2 migration, store reconciliation; JSON backup/import |
| `src/lib/hosted.ts`, `hosted-client.ts` | Provider-neutral job state machine (pure); browser API wrapper |
| `src/lib/providers/` | **Server-only**: `types.ts` (HostedProvider interface), `registry.ts`, adapter `tripo.ts` (the only one; ADR-018), shared `http.ts` (errors, allowlisted GLB download), `guard.ts`, `hosted-http.ts` |
| `src/lib/storage.ts` | The only IndexedDB dependency: projects, assets, tombstones, probe |
| `src/lib/samples.ts`, `projects.ts` | Bundled samples (built from domain functions), project helpers |
| `src/components/studio/` | `studio-shell` (state + orchestration), `studio-node`, `inspector`, `model-preview`, `dashboard`, `paid-confirm`, `viewer-fallback` |

## Project contract (schema v2)

```ts
type SiftProjectV2 = {
  schemaVersion: 2; id; name; createdAt; updatedAt;
  viewport: { x; y; zoom };
  graph: { nodes: DesignNode[]; edges: DesignEdge[] };
  artifacts: Record<string, Artifact>;
  jobs: Record<string, GenerationJob>;
  revisions: Record<string, DesignRevision>;
  settings: { provider: "procedural" | "tripo" (legacy values meshy | hunyuan3d-* | tencent-* still parse and are coerced to "procedural" on load); viewer?: ViewerSettings };
};
```

Persisted records are parsed at the storage boundary. `projects-v1` (legacy) is read-only, migrated losslessly on read, and never deleted; deletions are recorded as tombstones. Unreadable records are written back untouched, never dropped. Any further schema change needs a migration before bumping the version.

### Building specification

`BuildingSpec` supplies a rectangle or circle footprint, facade, roof, materials, and volumes with floor ranges, scale, offsets, whole-block orientation, twist, taper, and setbacks. The optional `headingDegrees` defaults to zero during layout for older artifacts. `rotationDegrees` still describes floor-to-floor twist. Cross-field rules and complexity ceilings live in the schema. `computeLayout` expands the spec to slabs and `layoutComplexity` enforces the mesh budget.

### Artifacts, jobs, revisions

- **Artifacts are immutable**: `building-spec` (spec + brief + origin in `metadata`), `render-png` (settings, size, `inputKey`), `model-glb` (hosted mesh, `verified:false`). Binary payloads live in `sift-assets` under `Artifact.storageKey` (`asset:<id>`), not in the project record.
- **Jobs** (`GenerationJob`) hold execution state (queued/running/completed/failed/cancelled/timed-out/rate-limited), provider task id, progress, error, and optional result artifact — separate from artifacts.
- **Revisions** link a parent artifact to a child (`parameters`, `prompt`, `provider-regeneration`) with the user-visible instruction. Id collisions can never overwrite an existing artifact (generators are checked).

### Typed canvas

Node types: `prompt`, `generation`, `variation`, `model`, `render`. Ports carry kinds; `evaluateGraph` computes each node's output purely from upstream data. A Generation node produces output only after *Run* (it owns a spec artifact); Variation nodes derive their spec from follow-up text and stored `SpecEdit`s and are snapshotted into artifacts + revisions on save; Render nodes are `pending` until a render matching the current model + settings exists (`renderInputKey`).

## Generation contract

- `procedural`: runs in the browser (`runGeneration`). Cross-stacked housing prompts use a reusable three-tier layout recipe with bounded bar length, depth, floor count, and court clearance. The same recipe generates the featured Interlace Study and runs on a fresh prompt.
- Hosted provider (optional, **unverified live**): `tripo` (v3) is the only one (ADR-018), implementing `HostedProvider` (`create` / `status` / `cancel`, plus label, approximate cost label, `supportsCancel`, asset-host allowlist, size cap, `config(env)`). A provider is configured only if its own flag + key and the shared `SIFT_ACCESS_CODE` are set. Routes: `POST /api/generate` (header `x-sift-access-code`; body `provider`, `confirmSpend: true`), `GET|DELETE /api/generate/{taskId}?provider=<id>` (default `tripo`; unknown/removed ids answer 400 `unknown-provider`; normalized status; Tripo has no known cancel, so DELETE answers 501). Removed provider ids in `POST /api/generate` answer 400 `unsupported-provider`, `GET /api/generate/{taskId}/model?provider=<id>` (fresh task lookup, host-allowlisted, size-capped GLB download), `GET /api/providers` (secret-free catalog). The browser polls with backoff using each job's own provider, resumes after reload (re-entering the access code), and stores the GLB locally rather than relying on expiring signed URLs. See ADR-016/017.

## Security and privacy

- The provider key (`TRIPO_API_KEY`) is server-only; it is never serialized, logged, returned, or stored client-side. Hosted calls require the access code (constant-time compare), explicit confirmation, and pass per-IP/daily limits shared across providers (per server instance).
- Signed asset URLs never reach the browser; only HTTPS URLs on each provider's allowlisted hosts are fetched server-side (redirects refused).
- Prompts and models are user content; there is no analytics capture. Project data stays in the visitor's browser.

## Export and viewing

PNG: client-side capture of the live canvas, or an offscreen Render node at an exact resolution. GLB: built from the same slab geometry as the viewer (shaded materials, independent of viewer mode), includes a ground plate. Hosted GLBs are shown with `GLTFLoader` (triangle-capped) and can be downloaded.

## Failure handling

Unsupported WebGL, context loss, render errors, over-complex models, unavailable/failed storage, missing credentials, and provider failures each have an explicit UI state with a recovery path (see `STATUS.md`). Async work never applies its result to a different project than the one it started on.

## Testing strategy

- **Unit/domain** (Vitest, node): contracts, migration, graph, geometry, workflow, edits, render settings, hosted jobs, limits, backup, samples, persistence (fake-indexeddb), Tripo adapter + routes (mocked fetch).
- **Component** (Vitest + jsdom): dashboard, inspector, paid-confirm dialog, viewer fallback/boundary.
- **End-to-end** (Playwright, production build): the ten acceptance scenarios, the featured sample, four responsive widths, axe WCAG A/AA scans; screenshots in `docs/evidence/`.
- **Provider**: contract tests use mocked HTTP; live smoke tests are manual and opt-in because they consume credits.

## S1 reference-led board

`reference` and `imported-model` nodes carry immutable `reference-image` and `model-glb` artifacts. A typed reference edge records visual context. The image role is board metadata, so changing its role leaves the source bytes intact. Sift validates self-contained GLBs and raster images before writing bytes through the storage adapter. The imported model uses presentation-only viewer transforms and exports the original file with names, metre scale and axes preserved. Sample assets are copied to project-local keys. Local restore reads those copies even if the bundled assets are unavailable. JSON backups retain metadata.

## Planned S2–S4 extensions

| Stage | Boundaries |
| --- | --- |
| S2 · Single-revision views | Persist a source model revision, projection, view matrix, target, camera settings and a cut plane where required. Store rendered images and cut outputs as immutable derived artifacts. A section requires intersection contours and clipping from a declared side. A top or shifted camera supplies a view but cannot stand in for a section. A component fixture has named parts, metre-based profiles with holes, axis and heading, transforms and material IDs. The geometry backend returns viewer meshes and measured sections without changing the artifact identity. |
| S3 · Geometry-guided image operation | Route architectural image generation/edit requests through a server-side adapter and jobs. Receive explicit structure, style and mask roles plus a saved source view when available. Persist image settings and provenance. Use declared compositing for protected pixels. Shape changes go through a geometry revision, and visual edits remain attributable to their geometry source. |
| S4 · Model operation adapters | Keep provider mesh outputs as their own geometry type. A structured result carries units, stable IDs, transforms, part operations, evidence and assumptions. Validate it through a versioned product adapter before selection. The browser compiles or displays an accepted artifact. It never executes free-form model scripts or imports research model weights. |

Run migrations when persisted types or semantics change, and test restore for historical projects and proposed artifact types. The local provider stays functional offline. Provider credentials remain server-only. Make external transmission and paid execution explicit, retain a user-approved parent revision, and keep recoverable job state separate from immutable output. Store the source model revision, reference and mask IDs, model/version, input hash, camera, unit conventions and settings where relevant. Preserve labels that distinguish imported geometry, hosted meshes, editable components and styled images.

Keep `training/editable/` as the benchmark and post-training sandbox. Export tested structured predictions through the adapter boundary after validating metre scale, edit preservation, unsupported operations and geometry limits. The browser continues to run without research dependencies. [Integration decision](DECISIONS.md#adr-025--prioritize-the-reference-led-architectural-study)
