# Architecture decision record

## ADR-001 — Preserve rather than repurpose the legacy GAN

**Status:** accepted, 2026-10-08

The existing repository is a 2018-era PyTorch voxel GAN that requires proprietary training data. It remains as historical reference and is not part of Sift's runtime. Sift does not train on or collect new data.

## ADR-002 — Local-first procedural provider

**Status:** accepted, 2026-10-08

The default experience is a deterministic Three.js massing generator. This makes the primary loop instant, free, testable, and useful offline after installation. Hosted AI augments rather than gates the product.

## ADR-003 — Next.js App Router and server-only provider adapters

**Status:** accepted, 2026-10-08

One TypeScript application supplies UI and secure route handlers. Provider keys stay in server environment variables; the browser calls internal routes only.

## ADR-004 — React Flow is the workflow representation

**Status:** accepted, 2026-10-08

The visible graph mirrors the generation lifecycle and leaves room for architectural constraints without becoming a general-purpose multimodal graph editor.

## ADR-005 — IndexedDB before accounts/backends

**Status:** accepted, 2026-10-08

Projects persist locally through an adapter. This minimizes infrastructure and privacy surface during product discovery. The adapter allows later sync without coupling components to IndexedDB.

## ADR-006 — Meshy is optional and currently unverified

**Status:** accepted, 2026-10-08

Official documentation currently exposes asynchronous Text-to-3D preview/refine endpoints and GLB outputs. The adapter contract is documented and server-scoped, but this repository has not exercised it with a real API key. Product copy must say “configured” and “unverified,” never “connected” or “working,” until a live smoke test passes.

## ADR-007 — Focused architectural product boundary

**Status:** accepted, 2026-10-08

This records the original P0 boundary. ADR-025 extends the architectural workflow to image references, reconstruction and controlled image generation while retaining the focused product scope.

## ADR-008 — Master brief defines the MVP gate

**Status:** accepted, 2026-10-08

The complete Sift 2.0 master brief is distilled in `PRODUCT_REQUIREMENTS.md` and takes precedence over earlier shorthand plans. The existing local vertical slice is a verified foundation, not the completed MVP. MVP status requires validated architectural specifications, direct parameter edits, non-destructive branching, typed artifact lineage, expanded viewer controls, render artifacts, complete restore, provider lifecycle handling, and the ten acceptance scenarios.

## ADR-010 — v2 storage key and legacy-store handling

**Status:** accepted, 2026-10-08

v2 projects persist under `projects-v2`; the legacy `projects-v1` key is read-only and never deleted, so a rollback loses nothing. Records that fail validation are written back untouched instead of dropped. Legacy edges that violate the new port rules are dropped from the migrated graph with a warning (the original stays in `projects-v1`). `BuildingSpec` and the exact legacy `MassingSpec` are held in the building-spec artifact's `metadata` until P0.10 defines geometry storage.

## ADR-009 — Immutable artifacts and non-destructive revisions

**Status:** accepted, 2026-10-08

Building specifications, GLB models, and PNG renders are immutable artifacts. Edits create child revisions connected to their source. Provider job state is mutable execution metadata and is stored separately from artifact state. This separation prevents silent design loss and makes graph lineage and recovery testable.

## ADR-011 — Bundled samples are built from domain functions; featured sample renders itself

**Status:** accepted, 2026-10-09

`samples.ts` builds the featured *Terraced Tower Study* with the same functions the UI uses (`createWorkflowProject`, `branchFrom`, `editNodeGeometry`, `commitVariations`), so samples can never drift from real behaviour and stay deterministic. Samples contain no binary assets: the Render node is flagged `autoRender` and renders once when the sample is opened, so the image always matches the current geometry code. Opening a sample copies it under a new project id (node/artifact ids are only unique per project and are kept). The earlier *Courtyard Commons* sample was removed because courtyard voids are not modelled (it implied a capability that does not exist); *River Archive* and *Spiral Habitat* remain, and *Twin Towers on a Shared Podium* and *Cylindrical Residence* were added so three typologies are demonstrated. Sample wording uses only words the local interpreter honours (see `INTERPRETER_HELP`).

## ADR-012 — Responsive layout stacks below 900 px

**Status:** accepted, 2026-10-09

Below 900 px the board, inspector, and viewer stack vertically (the page scrolls) instead of overlapping; the left rail hides below 1320 px (samples/projects are on the dashboard); the minimap hides on small screens; the inspector collapses to a slim tab until a node is selected. Responsive CSS lives at the end of `globals.css` so it overrides the base rules.

## ADR-013 — Undo/redo is graph-level; artifacts are never rewound

**Status:** accepted, 2026-10-09 (found missing by the P0 gate review: the plan required "undo/redo or equivalent safe recovery")

Undo/redo snapshots the board (node positions, params, artifact pointers, edges) before each user edit — add/connect/delete, drag, branch, run, geometry edit, version restore, render setting, and one step per typing burst — and restores it on undo. Artifacts, jobs, and revisions are append-only and are *not* rewound, so an undone edit's artifact remains in the version list and the lineage stays truthful. Ctrl/⌘+Z is ignored inside text fields so native field undo keeps working. History is per open project and is cleared on opening another project.

## ADR-014 — The local interpreter reads numbers; no hosted language interpreter

**Status:** accepted, 2026-10-09

The principal sample's brief (12-story, four-story podium, eight-story tower, setbacks every two floors, glazed facade) is now understood by the offline interpreter (`parseCounts`), so the sample is produced by the same path any user brief takes. The optional server-side Anthropic interpreter listed in the implementation plan (Phase 3) was **not built**: it is optional, would add a second paid provider surface, and the app is complete without it. The UI lists exactly which words the local interpreter honours (`INTERPRETER_HELP`) and says other words are ignored. Revisit after the MVP gate if free-form language is wanted.

## ADR-015 — Untrack generated Python bytecode

**Status:** accepted, 2026-10-09

`__pycache__/*.pyc` files (generated bytecode from the legacy prototype, 19 files) were committed by the original repository. They are not source and were removed from version control and git-ignored. Legacy `.py` sources, the notebook, and sample result images are untouched and still preserved as provenance.

## ADR-016 — Hosted generation will be multi-provider: Hunyuan3D, Tripo, Meshy

**Status:** accepted by the owner, 2026-10-09 (implemented 2026-10-09 as P1.02; see ADR-017). **Narrowed to Tripo only by ADR-018.**

The owner chose hosted AI generation with three providers: **Hunyuan3D (via fal.ai)**, **Tripo**, and **Meshy** (already integrated, still unverified live). Rodin was rejected (API needs a ~$120/month Business plan and targets image-to-3D). Local procedural generation stays the free, default, editable path. Selection basis was price per generation and subscription requirements; approximate figures from public pages (all unverified, re-check before building): Hunyuan3D on fal ≈ $0.225 (Rapid) / $0.375 (Pro) per generation; Tripo ≈ $0.28–0.35 per text-to-3D via API pay-as-you-go (100 credits = $1; the free 300 monthly credits are Studio-only, not API); Meshy ≈ 20 credits for a preview (~$0.40 at Pro rates) and the API requires the Pro plan ($20/month). Self-hosting Hunyuan3D 2.x is free but needs a GPU server and its license excludes the EU, UK and South Korea, so it is out of scope for the Vercel-hosted app. Rules carried over from ADR-006/the Meshy work: server-only keys, fail-closed configuration, shared access code, explicit paid-request confirmation naming the provider, normalized job states, local ingestion of the model, and **nothing is labelled verified without a real-account test**.


## ADR-017 — Provider-neutral hosted interface, extended provider enum, rollback rule

**Status:** accepted, 2026-10-09 (implements ADR-016). **Provider list and env vars superseded by ADR-018** (interface, registry and rollback reasoning still apply).

- **Server interface.** `src/lib/providers/types.ts` defines `HostedProvider` (`create`, `status`, `cancel`, plus `label`, `costLabel`, `supportsCancel`, `assetHosts`, `maxGlbBytes`, `config(env)`); `registry.ts` maps ids to adapters. Each adapter owns normalization, error mapping, asset-host allowlist and size cap. Download (host allowlist → size cap → `glTF` magic number, redirects refused) is shared in `http.ts`. Meshy was moved onto the interface without behavior changes (its tests are unchanged), with one tightening: GLB downloads no longer follow redirects, so a signed URL on an allowlisted host cannot bounce the server to another host. `MeshyError` is now an alias of `ProviderError`.
- **Provider ids.** `procedural | meshy | tripo | hunyuan3d-rapid | hunyuan3d-pro`. The two Hunyuan3D tiers are separate ids so a persisted job always knows which fal endpoint its task id belongs to. Per-task routes take `?provider=<id>` (default `meshy`, for clients that predate this change); unknown values are 400.
- **Configuration is fail-closed per provider:** its own flag (`MESHY_ENABLED`, `TRIPO_ENABLED`, `HUNYUAN_ENABLED`) + its own key (`MESHY_API_KEY`, `TRIPO_API_KEY`, `FAL_KEY`) + a shared access code `SIFT_ACCESS_CODE` (fallback `MESHY_ACCESS_CODE`). Per-IP and daily limits (`SIFT_DAILY_LIMIT`, fallback `MESHY_DAILY_LIMIT`) are counted across all providers by one limiter.
- **Backward compatibility and rollback.** Adding values to `providerSchema` is additive: projects saved with `procedural` or `meshy` open unchanged. The reverse does not hold: **a build from before this change cannot parse a project whose `settings.provider` or job `provider` is `tripo`/`hunyuan3d-*`**, so after rolling back a deployment such projects fail validation and open as unreadable (they are preserved in IndexedDB, not deleted). Before rolling back, switch affected projects back to Local/Meshy or accept that they are unreadable until roll-forward. No schema version bump was made because old data remains valid.
- **Addendum (2026-10-08).** Tencent Cloud's own `ai3d` API was added as `tencent-rapid` / `tencent-pro` (no SDK; TC3-HMAC-SHA256 signing implemented with `node:crypto`; flag `TENCENT_HY3D_ENABLED` + `TENCENT_SECRET_ID` + `TENCENT_SECRET_KEY`) for owners who prefer not to use fal.ai; the Tripo adapter moved from v2 to v3. The same rollback rule applies to the new ids. Contract sources: Tencent's Go SDK `models.go` (readable) for Tencent; secondary sources only for Tripo v3; neither verified live.
- **Verification status.** fal.ai and Tripo documentation was unreachable (egress blocked); adapters were written from search-snippet summaries and are labelled UNVERIFIED (see the blockers table in `STATUS.md`). No provider is shown as working on the basis of mocks.

## ADR-018 — One hosted provider (Tripo); Meshy, Hunyuan3D and HY 3D removed

**Status:** accepted by the owner, 2026-10-09 (supersedes the three-provider scope of ADR-016 and the extended provider list of ADR-017)

- **Decision.** Hosted generation is Tripo only. The Meshy, Hunyuan3D (fal.ai) and HY 3D (Tencent Cloud) adapters, their tests, TC3 signing, fal-specific code, environment variables (`MESHY_*`, `HUNYUAN_ENABLED`, `FAL_KEY`, `TENCENT_*`, including the `MESHY_ACCESS_CODE` / `MESHY_DAILY_LIMIT` fallbacks), preflight entries and docs were deleted as bloat. Only `SIFT_ACCESS_CODE`, `SIFT_DAILY_LIMIT`, `TRIPO_ENABLED` and `TRIPO_API_KEY` are read. Local procedural stays the free default.
- **Kept.** The provider-neutral `HostedProvider` interface, registry, shared http/download helpers and spend guard stay: they are small and Tripo uses them. `HOSTED_PROVIDER_IDS = ["tripo"]`.
- **Tripo cost label.** `≈ $0.30 per model (estimate)`, taken from ADR-016's ≈ $0.28–0.35 per text-to-3D at 100 credits = $1. Unconfirmed; still never labelled verified.
- **Compatibility.** `providerSchema` still accepts `meshy`, `hunyuan3d-rapid`, `hunyuan3d-pro`, `tencent-rapid`, `tencent-pro` (marked legacy), so every project saved under ADR-017 parses. `SUPPORTED_PROVIDERS = ["procedural", "tripo"]`. On load (`migrateProject` / `reconcileStores`, so storage listing and backup import) an unsupported `settings.provider` is coerced to `procedural`; jobs keep their raw provider as history. An active job from a removed provider is failed with a readable message (`failIfRetiredProvider`, also the reaction to a non-retryable `unknown-provider` answer) — the server cannot poll it. The server rejects paid use of a removed provider with 400 `unsupported-provider`; per-task routes default `?provider=` to `tripo` and answer 400 `unknown-provider` for anything else. A model already downloaded from a removed provider stays a normal local GLB artifact.
- **Rollback.** Rolling back to an ADR-017 build is safe for data (it still reads every value; projects coerced to `procedural` simply open as Local). Builds from before ADR-017 still cannot read `tripo`. Re-adding a provider means restoring its adapter from git history (the commit before this change) and adding it to `HOSTED_PROVIDER_IDS` and `SUPPORTED_PROVIDERS`.
- **Unverified.** No provider, including Tripo, has been exercised with a real account.


## ADR-019 — Bloat removal (dead legacy generator, stale docs)

**Status:** accepted, 2026-10-09 (owner request: "review the codebase and remove bloat")

- **Removed.** `src/lib/three-massing.ts` (legacy v1 mesh builder; no importers in src, e2e or scripts since the `BuildingSpec` switch). `SpecBudget` type in `limits.ts` (no users). The `deriveMassing` call in `POST /api/generate`: the `procedural` branch now answers `{kind:"local", provider}` because the UI never used the legacy `MassingSpec` response and generation runs in the browser; the route test that proves "procedural stays free: no key, no code, no network" is kept and now also asserts the response. `deriveMassing` moved out of `massing.ts` into `legacy-fixtures.ts` (its only consumer, which builds v1 migration fixtures); its two direct unit tests were dropped because the fixtures are exercised by the migration tests. Stale statements in `STATUS.md`, `DESIGN_REFERENCES.md`, `IMPLEMENTATION_PLAN.md` and the PRD that described Meshy, unimplemented inspector/branching/render behavior, or "no fake-indexeddb" were corrected.
- **Kept deliberately.** v1 schema, `legacy-fixtures.ts`, `migrate.ts` (including `toLegacyProject`, the round-trip proof that migration is lossless), legacy provider ids, the `HostedProvider` interface/registry (ADR-018), `lineageOf` (tested domain function). No dependency was unused (every package is imported, or is a required peer/type/tooling package). The legacy Python/PyTorch files and `results/` are untouched pending an owner decision.

## ADR-020 — Architectural steering for hosted prompts

**Status:** accepted, 2026-10-30

First real Tripo output was not architectural (vernacular/storybook buildings for "wooden cabin"). Text-to-3D models cannot be pointed at a database of awarded projects, so `src/lib/providers/architectural-style.ts` steers with wording only: the user's brief comes first (case preserved), then priority-ordered clauses describing contemporary, award-published, minimalist architecture (as many as fit Tripo's 1024-character limit), plus a `negative_prompt` suppressing vernacular, gothic, ornamental, toy-like and cluttered looks. Negative terms the brief itself uses are dropped so explicit requests are honoured. Because `negative_prompt` is documented only in secondary sources, a `rejected` create is retried once without it (a rejected request is not billed). The old lowercase "Architectural concept massing model of …" wrapper was removed. **The effect on real output is unverified**; the constants are meant to be tuned from real runs. Separately, `texture: false, pbr: false` are still sent (cost choice), so results are untextured geometry; enabling texture is an owner cost decision.

## ADR-021 — Legacy PyTorch prototype moved to `legacy/`

**Status:** accepted, 2026-10-31 (owner decision: "do not delete them, just move them to a legacy folder")

`binvox_rw.py`, `main.py`, `model.py`, `params.py`, `tester.py`, `trainer.py`, `utils.py`, `pytorch_gan.ipynb` and `results/` moved with `git mv` into `legacy/` (history preserved, nothing deleted or edited; the modules import each other by bare name, so they still work when run from `legacy/`). They remain historical reference only and are not wired into the product (AGENTS.md). Product texture decision recorded the same day: form matters more than texture, so Tripo keeps `texture:false, pbr:false`.

## ADR-022 — Restore training as an isolated research package

**Status:** accepted by the owner, 2026-12-01 ("bring back the actual model training element")

Real model training is restored under `training/` without changing Sift's browser-runtime boundary. The package is a modern reimplementation of the 32³ voxel DCGAN rather than a modification of the provenance files under `legacy/`. It accepts user-supplied open voxel formats, includes license-neutral synthetic primitives for smoke testing, writes self-describing checkpoints, resumes optimizers, and exports generated occupancy grids. It does not collect data, bundle the unavailable proprietary dataset, send data to a service, or claim compatibility with unrelated open-weight checkpoints. Sift remains fully usable without Python or PyTorch. A future open-weight model must receive its own model-specific adapter and license/hardware review.

## ADR-023 — Evaluate editable building definitions for ArchiGAN

**Status:** research prototype, 2026-12-01

Post-train ArchiGAN from an open-weight vision-language checkpoint to generate typed architectural components and preserve design intent through edits. Sift is the eventual consumer of the model. The pilot compiles rectangular components to solid cells and checks requested dimensions and revision scope. Curved profiles and NURBS export need a later geometry backend. The research contract is versioned independently of Sift's persisted `BuildingSpec`. Stock Qwen and Gemma results will inform base-model selection.

## ADR-024 — Feature an editable cross-stacked housing study

**Status:** implemented, 2026-12-02

The Interlace Study uses a local form recipe that a fresh prompt can invoke. Seven bars cross at three elevations and define two open courts. Prompts set the shared bar dimensions and spacing. Users can directly edit individual bar placement and orientation on branches. The original study draws on the cross-stacking strategy of [The Interlace](https://buro-os.com/projects/the-interlace).

The optional `headingDegrees` field extends existing volume records. Missing headings resolve to zero at the geometry boundary, preserving prior saves and their twist with no rewrite or version bump. Older builds can open records but will omit the new orientation in layout. Roll forward to view the authored geometry.

## ADR-025 — Prioritize the reference-led architectural study

**Status:** planning decision, 2026-12-03. Extends ADR-007 for S1–S4 and builds on ADR-023. Existing P0 release exceptions remain open.

Use one approved model revision and derived views as the first product proof. Sift owns the canvas, editing, cameras, artifact lineage and easy access to compatible generation routes. ArchiGAN learns architectural design and evidence-backed reconstruction in the separate research package. Controlled architectural imagery, reference/model import and both generation routes are part of the product direction. The [capability map](PRODUCT_REQUIREMENTS.md#capability-map) governs planned scope.

Start with a local oblique courtyard board and real derived views. Retain Three.js for viewing and first polygon tests. Choose any additional kernel only after an actual cut, Boolean void, unit round-trip and performance probe on shared cases. Keep the retrieved-precedent and system-prompt experiments comparable with the same stock checkpoint. Select post-training targets by repeatable failures on held-out data. Keep native mesh training contingent on a documented gap and suitable data rights. [Build order and alternatives](IMPLEMENTATION_PLAN.md)

## ADR-026 — Keep imported files as source artifacts

**Status:** implemented, 2026-12-03

A self-contained GLB is a mesh with preserved source parts and transforms. It uses the shared Sift viewer and exports its original bytes. Raster references carry an independently editable board role. Sift copies source bytes into IndexedDB before attaching an artifact and uses the same graph, save, undo and restore paths as the procedural board. The original Blender courtyard ships with two framing references and a hero image. These images are bundled Blender views. Model-revision view artifacts begin in S2.

The v2 node and artifact enums extend additively, so existing v1 and v2 records follow their current migration paths. A deployment from before ADR-026 cannot parse projects containing the new types. Those records are preserved in IndexedDB by existing reconciliation, and rolling forward opens them again.
