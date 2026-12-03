# Sift 2.0 product requirements

This document is the durable, implementation-oriented version of the Sift 2.0 master brief supplied on 2026-10-08. It defines product scope and acceptance. `STATUS.md` records what is true now; `TASKS.md` records the executable backlog; `IMPLEMENTATION_PLAN.md` defines sequence and milestone gates.

## Product statement

**Sift** is a local-first architectural design workspace that connects briefs, source images, 3D models, edits and derived views on one canvas. Its provider layer can use local generation, ArchiGAN or other suitable text-to-3D, image-to-3D and image models. **ArchiGAN** is the separate model research program for architectural design from text and 3D reconstruction from images and drawings. Its goal is to train or adapt models that follow architectural briefs and preserve measured design intent. It is independent of xFigura and of the original legacy GAN at runtime.

## Core outcomes

- **Design from a brief.** Use precedent principles and constraints to generate several architecturally distinct options, inspect real geometry, branch an edit and export the selected version.
- **Reconstruct from evidence.** Use a photo, plan or several observed views to reconstruct a building. Carry measured dimensions and inferred geometry separately. A reviewer can inspect, correct and export the model.
- **Visualize and revise.** Keep an approved model revision as the source for plan, section, elevation and perspective views. Link image-generation or edit branches to their source camera, reference roles and approved model where applicable.

## Capability map

This table is the scope authority for the build. Stages and gates are in [Implementation Plan](IMPLEMENTATION_PLAN.md#product-sequence). Task IDs identify the executable backlog.

| Capability | Owner and task | Current evidence | Target behavior |
| --- | --- | --- | --- |
| Project canvas, references and comparison | Sift · S1 · P1.03, P1.06 | Local CRUD, typed image and GLB import, and a reference-led courtyard sample | Import licensed or user-supplied images and GLB. Label design evidence, style references and presentation outputs. Give the model and view cards visual priority with a contextual inspector. |
| Editable architectural model | Sift and ArchiGAN · S2/S4 · P1.07, P1.10, R2 | Validated rectangle/circle volumes with some direct controls. Research compiler uses rectangular cells. Standalone oblique Blender study. | Named parts, arbitrary headings, non-orthogonal footprints, court voids and scoped revisions. Keep mesh assets and editable components distinguishable. Exact native CAD exchange is a later proof. |
| Plan, cut section, elevation and aerial | Sift · S2 · P1.07 | Camera presets and offscreen PNGs | Persist cameras and section plane. First deliver plan, cut section and aerial from a single revision. Treat an elevation as an uncut orthographic view and keep source units tied to geometry. |
| Architectural image generation and edits | Sift · S3 · P1.08 | Deterministic rendering from local geometry | Generate images from architectural briefs and references, or a captured model view. Start with material/light variations and mask-scoped edits. Compare outputs at the same camera and record provenance. |
| Text-to-3D and architectural steering | ArchiGAN and Sift · S4 · P1.09, P1.10, R2, R3, R4 | Offline keyword-based geometry, mocked hosted text workflow and unscored research cases | Route text to a supported provider or structured generator. Evaluate architect-reviewed interest, constraints and diversity. Test system instructions and precedent retrieval before adapting weights. |
| Image-to-3D and evidence-backed reconstruction | ArchiGAN and Sift · S4 · P1.09, P1.10, R5, R6 | Two image references in the research smoke suite. Image-to-mesh and measured reconstruction remain pending. | Support photo or plan reference and then observed multi-view input. Show scale, uncertainty and editable parts or mesh capabilities. Compare against withheld plans, views and dimensions. |
| Export, restore and real-account verification | Sift · P0 baseline, S1–S4 | Local PNG/GLB, IndexedDB, migrations, mocked Tripo lifecycle | Preserve source artifacts, accepted revisions, camera and units across reload and exports. Track provider jobs separately and verify live routes with a real account before marking them verified. |

## P0 baseline requirements

### Projects and canvas

- Project dashboard with create, open, rename, delete, and sample-project actions.
- Infinite React Flow canvas with movable nodes, meaningful typed connections, zoom, pan, fit-to-content, minimap, and contextual node creation.
- Prompt, generation, model, render, and variation node types.
- Graph lineage survives save/reopen; unsupported connections and accidental execution cycles are rejected.
- Compact left toolbar and collapsible contextual properties inspector.

### Procedural architecture

- Credential-free generation of real architectural geometry from a validated `BuildingSpec`.
- Rectangular and cylindrical footprints; single and multiple volumes; podium/tower compositions; floors and floor height; setbacks/terraces; taper, rotation, and offsets; simple facade patterns; roof treatment; material assignment.
- A constrained local prompt parser may be used, but the UI must not imply arbitrary language understanding.
- Direct parameter editing visibly changes geometry while preserving the prior version.
- At least three materially distinct typologies: terraced podium/tower, twin towers/shared podium, and cylindrical or rotated tower.

### 3D viewing and rendering

- R3F/Three.js viewer with real geometry, studio lighting, shadows, neutral background, ground plane, antialiasing, appropriate tone mapping, and automatic bounds-based framing.
- Orbit, pan, zoom, reset/frame, and perspective/top/front/right/axonometric camera presets.
- Grid, axes, ground-shadow toggles; clay, architectural shaded, glass/concrete, and wireframe material modes.
- Expanded/focus viewer that prevents pointer conflicts with the outer React Flow canvas.
- Render node/output using the actual selected model, camera, material, lighting, background, and resolution.
- PNG support for 1024×1024 and 1600×900, plus 1920×1080 when device limits allow.
- Valid GLB export that can be reopened in a compatible viewer and matches the visible model.

### Iteration and branching

- Follow-up prompts and parameter edits create child variants; originals are never silently overwritten.
- At least two revisions can branch from one source and remain simultaneously visible.
- Connections communicate real lineage and restore correctly after reopening.
- Procedural variants modify validated specifications. Hosted meshes are regenerated or edited only through provider-supported operations, with the behavior labeled accurately.

### Persistence

- IndexedDB stores project state and model/render assets where appropriate; large blobs never go into localStorage.
- Restore board viewport, nodes, positions, edges, prompts, specifications, settings, lineage, asset references, and known provider jobs.
- Loading, progress, empty, failure, timeout, rate-limit, missing-credential, unsupported-WebGL, and recovery states are meaningful and honest.

### Hosted generation

- Optional server-side hosted adapter (Tripo, ADR-018); credentials never enter the client bundle or local project data.
- Explicit paid-generation confirmation naming the provider before a request.
- Validated and protected create request; asynchronous job ID; queued/running/completed/failed/timed-out/rate-limited/cancelled states; polling or supported streaming; reload-safe job state.
- Download completed GLB assets into persistent storage rather than relying indefinitely on expiring signed URLs.
- Without credentials, hosted mode is disabled with setup guidance and procedural mode remains functional.
- Live behavior is marked verified only after a real-account test. Documented-contract and mock tests must be labeled as such.

### Portfolio quality

- Product name `Sift` and descriptor `AI Architectural Form Studio`.
- Cohesive, canvas-first architectural visual identity; minimal chrome; precise typography and spacing; no copied xFigura branding or proprietary assets.
- Refined first-run experience, honest capability copy, high-quality samples, responsive layout, accessibility, and usable error recovery.
- README covers architecture, generation model, setup, optional credentials, testing, deployment, capabilities, and limitations.

## Bundled example

The principal sample is **Interlace Study**, an original concept inspired by [The Interlace](https://buro-os.com/projects/the-interlace) by OMA / Ole Scheeren.

> Cross-stacked housing bars around open courtyards. Use 3 floors per bar, 100 m long bars, 13 m deep bars, and 16 m clear courts.

It must work without credentials and demonstrate stacked bars around open courts, rigid block rotation, two retained variants, PNG render, and GLB export. The Terraced Tower Study remains available alongside the twin towers and cylindrical residence.

## Target architecture

The system is divided into UI, domain, geometry, provider, and persistence layers. React components do not consume vendor responses or IndexedDB directly.

Canonical domain objects:

- `BuildingSpec`: validated architectural parameters and volumes.
- `DesignNode`: typed prompt/generation/model/render/variation graph node with typed ports.
- `Artifact`: immutable building-spec, model-GLB, or render-PNG output.
- `GenerationJob`: provider-neutral async execution state separated from artifact state.
- `DesignRevision`: parent/child lineage and the instruction or parameter change that produced it.
- `SiftProject`: versioned aggregate containing graph, board viewport, settings, references, and migrations.

Detailed target contracts and migration rules live in `ARCHITECTURE.md`.

## Explicit exclusions

- Video generation.
- General-purpose media tooling. Architectural visualization and scoped image-generation/edit operations in the capability map are planned Sift workflows.
- In-product training and corpus collection. Benchmarking and training using rights-cleared data belong under the isolated `training/` package.
- Construction BIM documentation, a full CAD editor, structural engineering, code compliance, or fabrication guarantees. Native CAD exchange requires a later capability and format test.
- Rhino, Revit, or Grasshopper plugins.
- Collaboration/multiplayer, payments/subscriptions, or a broad model marketplace.

## Acceptance suite

The MVP is done only when the following are automated where practical and manually evidenced where browser/GPU behavior requires it:

1. Procedural prompt creates a new generation/model artifact with real parameter-corresponding geometry.
2. Orbit, pan, zoom, reset, and camera presets work without moving the outer canvas.
3. Floor/dimension changes visibly alter geometry and retain the previous version.
4. Two child revisions remain visible with lineage after reload.
5. Selected camera/render mode creates a correct downloadable PNG.
6. GLB contains real matching geometry and reopens successfully.
7. Reload restores the complete board, settings, assets, and jobs.
8. Missing credentials leave procedural mode useful and never fake hosted success.
9. Mock or live hosted jobs handle task IDs, transitions, errors, assets, and reload accurately; live status is reported separately.
10. TypeScript, lint, unit/component tests, Playwright journeys, production build, accessibility checks, and key screenshots pass at the milestone gate.

## Product and research acceptance

- **Design interest and precedent fidelity.** Compare valid proposals in blind architect review with plans and neutral geometry, then view styled outputs separately. Test requested relationships and diversity across valid alternatives. A creative design can depart from a precedent's literal dimensions while preserving its explicit principles.
- **Reconstruction accuracy.** Register withheld plans or camera views and check footprint and silhouette overlap, dimensions where source scale is known, angles, floor/part counts and court/adjacency relationships. Report uncertainty for hidden or unmeasured areas.
- **Edit preservation and workflow.** Validate same-revision views, independent part changes, strict mask behavior, project restore, and export scale. Record failures, retries, time and cost. Run application checks when product code changes.

See [implementation gates](IMPLEMENTATION_PLAN.md) for delivery order. Sync, richer presentation and broader integrations follow the core study.

