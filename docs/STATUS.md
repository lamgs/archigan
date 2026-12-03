# Current status

**Updated:** 2026-12-03 (S1 reference-led courtyard)
**Research branch:** `archigan/editable-research`
**Milestone:** All P0 tasks implemented; **P0 gate review completed — PASS with documented exceptions** (below)
**Overall:** Complete local-first MVP candidate. **By owner decision (2026-10-09), exceptions E1–E4 remain OUTSTANDING and the MVP is NOT declared complete.** S1 delivers the local reference-led courtyard and file import. S2 is the next product stage. Hosted-provider verification and release exceptions are tracked separately.

## P0 gate review (2026-10-09, commit `a76ad35`)

Verified from a **fresh clone of the remote branch**: `npm ci` → lint clean → `tsc` clean → 194 unit/component tests → production build → `npm audit` 0 vulnerabilities → 25 Playwright tests passed on two consecutive runs; Vercel commit status `success`; working tree clean afterwards.

| Historical P0 gate criterion | Result | Evidence |
| --- | --- | --- |
| All 21 P0 tasks checked | Pass | `TASKS.md` |
| Acceptance scenarios 1–8 | Pass | `e2e/acceptance.spec.ts` + `docs/evidence/` |
| Scenario 9 (hosted jobs) | Pass **as mocked contract**; live reported separately | E1 |
| Scenario 10 (TS, lint, tests, Playwright, build, a11y, screenshots) | Pass | axe: 0 violations of any impact (incl. best-practice) on dashboard/studio/inspector/render/focus at 1280 and 390 px |
| Principal sample matches the brief (12 stories, 4-floor podium + 8-floor tower, setbacks every 2 floors, glazed) | Pass (fixed in this review) | `samples.test.ts` |
| Viewer ≈ render, GLB valid | Pass (fixed/added in this review) | tone-mapping parity test; Khronos glTF-Validator: 0 errors |
| No secrets in client bundle / history; hosted endpoints fail closed | Pass | `e2e/security.spec.ts`, history scan |
| Undo/redo or equivalent safe recovery | Pass (added in this review) | `e2e/undo.spec.ts`, ADR-013 |
| Deploy/rollback/provider-cost runbook, performance budget | Pass (added) | `DEPLOYMENT.md` |

**Defects found and fixed by the review:** product descriptor read “Architectural intelligence” (now “AI Architectural Form Studio”); the principal sample did not match its specified brief because the interpreter ignored numbers; renders used different tone mapping than the viewer; no undo/redo for graph edits; heading-order and ARIA-role accessibility issues; evidence screenshots churned on every test run (now opt-in via `E2E_EVIDENCE=1`); generated `__pycache__` files were tracked (ADR-015).

**Exceptions the owner must accept before declaring the MVP complete** (each also appears in the blockers table below):

- **E1 — Live Tripo is unverified.** (Originally Meshy; hosted generation is Tripo only since ADR-018.) No real-account smoke test for the current Sift adapter is recorded. The adapter reports `verified: false` and the product labels mock and live jobs separately.
- **E2 — Real-GPU, Safari/Firefox and mobile-device testing was not done.** Everything ran in headless Chromium on software rendering. Touch interaction was not tested on a touch device (only responsive layouts).
- **E3 — The deployed app behind Vercel Deployment Protection was not inspected;** deployment health is the GitHub commit status only.
- **E4 — Minor deviations from the brief:** ~~the “Add” toolbar was a horizontal pill~~ — **resolved 2026-10-09**: it is now a vertical left toolbar; the optional server-side LLM interpreter was not built (ADR-014).

## Deployment

- Vercel project: `gabelam/archigan` (team is `gabelam`, owner-confirmed 2026-10-08; older notes saying `booth-os` are outdated).
- Production domain: `https://archigan.vercel.app` (stable; per-deployment URLs change every build and are not recorded).
- 2026-10-09: all deployments from `f43fc44` through P0.12 failed on Vercel; adding `vercel.json` (framework `nextjs`) made commit `6fa7198` deploy successfully per the GitHub `Vercel` status. Logs/runtime remain unverified.
- Observed 2026-10-08: hostname responds with a `302` redirect to Vercel SSO/Deployment Protection.
- Deployment metadata and authenticated application smoke test remain unverified because this session lacks Vercel connector/CLI authorization. See `DEPLOYMENT.md`.

## Blockers and unverified items

Record anything that stops or limits work here (with the date and what would unblock it). Remove an entry only when it is resolved.

| Date | Blocker | Effect | What would unblock it |
| --- | --- | --- | --- |
| 2026-10-09 | Current Sift Tripo adapter has mocked coverage. Public provider docs were located during plan validation, but no real-account smoke test is recorded. | Create/status payload compatibility, live asset recovery and actual cost remain unverified. | A paid `TRIPO_API_KEY` + `TRIPO_ENABLED=true` + `SIFT_ACCESS_CODE` in a trusted environment, then compare observed behavior with the manual smoke test in `DEPLOYMENT.md`. |
| 2026-10-09 | All WebGL checks ran in headless Chromium on SwiftShader (software rendering) in this container. | Real-GPU frame rates, memory pressure, mobile GPUs, Safari/Firefox, and the `deviceMemory` heuristic for 1920×1080 are untested. | Manual pass on real desktop + mobile devices/browsers; record results here. |
| 2026-10-09 | `vercel.com` / `api.vercel.com` are unreachable and no Vercel token is available. | Build logs and the deployed app (behind Deployment Protection) cannot be inspected by the agent; deploy health is inferred from GitHub commit statuses only. | An authorized Vercel identity (`vercel inspect <id> --logs`), or the user pasting logs/errors. |

## Working now

- **Plan aligned.** [Capability map](PRODUCT_REQUIREMENTS.md#capability-map) → [build order and gates](IMPLEMENTATION_PLAN.md) → [tasks](TASKS.md). The Oblique Courtyard board ships with a named-part GLB, bundled Blender views, direct file import, saved camera preset and byte-for-byte GLB export. Model-derived view artifacts follow in S2. The [xFigura review](XFIGURA_BUILD_PLAN.md) records public workflow evidence. Live repeatability and export fidelity remain unverified.
- **Interlace Study.** Sift’s featured sample uses a prompt-driven recipe for seven cross-stacked housing bars around two open courts. Users can set bar dimensions, floors, and court clearance in the brief and change individual bar orientations in the inspector. The Terraced Tower Study remains in the sample library.
- **Interlace reconstruction.** The [drawing register and build brief](INTERLACE_RECONSTRUCTION.md) identify the sources for the 31-bar layout, section, support system, and landscape. Exact bar transforms and a dimensioned public elevation set remain unverified. The live viewport and new Paper renders now use the light canvas palette.
- **Oblique geometry research.** Rhino/Grasshopper supports precise curve and solid authoring. Blender supports procedural mesh generation and presentation. An original standalone Blender study produced six independently editable bars on 0°, 60°, and 120° axes. Harth’s published Interlace template is an approximate comparison reference.

- **Sift canvas-first workspace.** The full-width light-mode board uses image cards for procedural massing and saved renders, with a floating toolbar, a toggleable 3D viewer, and an inspector that follows node selection. At tablet and phone widths the inspector and viewer dock below the board.

- **Architectural precedents.** The [18-project shortlist](../training/editable/precedents.md) is on GitHub `main` at `ad2cda4`. Three original geometry studies export six text training examples with project-level provenance. Publication asset review and more studies remain open.

- **Editable ArchiGAN research.** `training/editable/` validates and compiles rectangular masses, repeated bays, and courtyard voids. Nine holdout cases include two image references and three prompts that permit multiple compliant layouts. The grader measures requested dimensions, geometric constraints, edit preservation, and distinct passing cell layouts across repeated runs. Stock model scores are pending. Hugging Face and ModelScope access returned CONNECT 403, a restricted egress change was not confirmed, and there are no staged checkpoints or visible GPUs here.
- **Benchmark handoff.** The [benchmark runbook](../training/editable/BENCHMARK.md) records hosted alternatives and setup, checkpoint staging, paired runs, scoring, and result retention.

- **ArchiGAN research training (separate from Sift).** `training/` contains a modern 32³ voxel DCGAN, `.npy`/`.npz`/`.mat` dataset validation, deterministic synthetic buildings, stable logits-based GAN losses, checkpoint/resume, fixed-latent samples, a sampling CLI, packaging, and tests. It is not imported by the Next.js app and does not bundle or collect training data (ADR-022).

- **Contracts and migration.** Canonical v2 schemas (`BuildingSpec`, `Artifact`, `GenerationJob`, `DesignNode`/ports, `DesignRevision`, `SiftProjectV2`), graph connection/cycle validation, lossless v1→v2 migration. Storage writes v2 (`projects-v2`), reads legacy `projects-v1` read-only, preserves unreadable records, saves in one atomic transaction. v1 types and `legacy-fixtures.ts` exist only for migration and its tests.
- **Geometry.** `computeLayout(BuildingSpec)` (rectangle/circle footprints, podium/tower volumes, offsets, twist, taper, setbacks, roof, glazing, clamping warnings) rendered by `three-building.ts`; `deriveBuildingSpec` maps prompts to six typologies. Procedural preview, GLB export and massing nodes use `BuildingSpec`. Imported geometry preserves the source GLB.
- **Studio.** Dashboard (new/open/rename/delete, samples open as editable copies, autosave badge); typed executable canvas (prompt/generation/variation/model/render nodes, validated wiring, Run creates an immutable artifact + job + revision, stale detection, persisted viewport); contextual inspector with validated geometry edits that always create a new artifact/revision; non-destructive branching with labelled lanes and "Use this version"; graph-level undo/redo (ADR-013).
- **Viewer and render.** Focus mode, bounds-based framing, five camera presets (three orthographic), display modes, keyboard controls; Render nodes render offscreen at exact sizes and persist PNGs outside the project record; PNG/GLB export.
- **Persistence.** Everything (graph, viewport, specs, revisions, jobs, settings, render PNGs, hosted GLBs) lives in browser IndexedDB only; JSON backup/import; no cloud sync until P1.01.
- **Hosted generation (Tripo only, ADR-018; P1.02) — unverified against a live account.** Provider picker with configured/unverified/estimated-cost display, fail-closed config (flag + key + `SIFT_ACCESS_CODE`), shared per-IP/daily limits, paid-confirmation naming Tripo, polling, reload-resume (re-enter access code), GLB ingestion, viewing/download. Cancel only stops waiting (Tripo has no known cancel). Projects saved with removed providers open as Local procedural; their leftover active jobs fail with a readable message. Mocked contract tests only. `POST /api/generate` with `provider: "procedural"` answers `{kind:"local"}` (generation runs in the browser; no key/network).
- **Robustness.** Explicit UI and recovery for unsupported WebGL, context loss, render errors, over-complex models, storage failure, missing credentials, provider failure; GPU resources are disposed.
- **Samples.** *Interlace Study* is the featured sample. *Terraced Tower Study* (two branches, self-rendering Render node), Twin Towers, Cylindrical Residence, Spiral Habitat, River Archive.

## Hosted setup tooling

`npm run check:hosted` (`scripts/check-hosted-config.mjs`) is an offline preflight for Tripo configuration (flag, key, access code, `NEXT_PUBLIC_` mistakes, ignored removed-provider variables); it makes no vendor calls. It only checks configuration — E1 stays open until a real-account smoke test is recorded.

## Known limitations

- Tripo has not been called with a real account; status must remain "unverified". Hosted results are fixed meshes (not editable); variation/render nodes need the Local provider's parametric spec. The access code is held in memory only, so after a reload it must be re-entered to resume polling. Rate limits are per server instance (in-memory).
- The local rectangular/circular compiler has no profile-level Boolean courtyard cut. The Interlace recipe creates open space through bar placement. Vertical/grid facades render as ribbon glazing.
- The viewer's own "PNG" button captures the live canvas at its on-screen size (Render nodes are the resolution-specific path); material/display settings are persisted and the transient camera pose is not; renders run on the main thread and block briefly at large sizes.
- Orphaned render assets (superseded renders) are kept until the project is deleted; deleted projects are not recoverable; a blank new project is not persisted until its first Generate (schema requires a prompt).
- Procedural output is conceptual massing, not BIM, code-compliant, structural, or fabrication geometry.
- E2E runs only in Chromium on software rendering (SwiftShader); no Firefox/WebKit/mobile or real-GPU coverage; no CI workflow is committed (it would need workflow-scope push permission).
- The Vercel deployment is access-protected and has not been smoke-tested behind protection from this session.
- The legacy Python/PyTorch prototype (`*.py`, `pytorch_gan.ipynb`, `results/`) now lives in `legacy/` (moved 2026-10-31 by owner decision; nothing deleted).
- The restored research trainer is unconditional and fixed at 32³ occupancy grids. It is not yet parameter- or text-conditioned, is not connected to Sift, and cannot consume unrelated open-weight checkpoints. A CPU-only one-epoch synthetic training/checkpoint/sampling smoke run passed on 2026-12-01; useful model quality still requires an appropriately licensed real dataset and substantially longer GPU training.

## Verification

Reference-led courtyard (2026-12-03): 261 unit/component tests, lint, TypeScript and the production build passed. All 36 Chromium Playwright tests passed, including the three S1 journeys. The source GLB has six named housing assemblies and reopened with a 14 m tier offset after Z-up to Y-up conversion. Khronos glTF Validator reported zero errors and warnings. Sample restore passed with its original bundle URLs blocked.

Plan alignment (2026-12-03): all eight editable research tests passed. An in-memory Three.js probe verified 37° rotation and a concave extrusion with an unobstructed courtyard void. These checks establish a baseline for the proposed slice.

Interlace research and viewport palette (2026-12-03): 261 Vitest tests, lint, production build, and all 33 Chromium Playwright tests passed. Reviewed a screenshot of the running sample.

Interlace Study (2026-12-02): 261 Vitest tests, lint, production build, and all 33 Chromium Playwright tests passed. The sample rendered and reopened with both branches. Its exported GLB retained the orthogonal geometry and passed Khronos validation with zero errors.

Canvas-first workspace (2026-12-02): 258 Vitest tests, lint, production build, and all 33 Playwright tests passed. Chromium checks covered desktop, tablet, and phone widths. The featured sample test verifies massing thumbnails, the saved render card, preview visibility, and clearance between branch cards.

Precedent studies (2026-12-02): eight Node tests, strict standalone TypeScript, lint, JSONL export of six records, and whitespace checks passed. The research-only studies validate revision scope and geometry. Base-model inference and fine-tuning are pending.

Editable benchmark (2026-12-01): five Node tests, strict standalone type-check, lint, offline preparation, two 512×512 plan rasterizations, and Python compilation passed. The authored answers exercise the grader. Live checkpoint inference and tuning remain unverified. No application flows changed.

Training research (2026-12-01): Python compile/TOML checks; 6/6 pytest tests; CPU one-epoch synthetic training completed; the saved checkpoint reloaded and generated two `[1, 32, 32, 32]` voxel samples. Existing-product regression checks also pass: 258 Vitest tests, lint, and the production build. PyTorch was installed only in ignored `training/.venv`; smoke outputs are ignored under `training/runs/`. E2E was not run because no browser runtime, persistence, viewer, or provider flow changed.

Last full run (2026-10-09, fresh clone of the pushed branch after the reference-style redesign): `npm ci` → eslint `--max-warnings=0` clean → `tsc --noEmit` clean → `vitest run` 22 files / 252 tests → production build → 33 Playwright tests → `npm audit` 0 vulnerabilities. All hosted behavior is mocked; Tripo remains unverified live.

## Next action

Start **S2 (P1.07)** with a bounded component fixture and stable part IDs. Prove a 37° placement or 2 m move, then generate a plan, actual cut section and aerial from its child revision. Independently, stage Qwen/Gemma checkpoints with GPU access and run R2. R5 defines the observed-view reconstruction comparison. Stock inference and post-training remain unverified.

Handle release exceptions E1–E4 separately using the [deployment runbook](DEPLOYMENT.md). Live credential and protected-deployment checks, a physical-device/real-GPU pass, and the interpreter scope decision remain tracked above.
