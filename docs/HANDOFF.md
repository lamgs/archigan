# Handoff log

Append newest entries first. Keep facts in `STATUS.md`; use this log for what changed and what the next agent should do.

## 2026-12-03 — Codex — S1 reference-led courtyard

- Exported the original Blender courtyard as a self-contained Y-up GLB. The six named housing bars and 14 m tier offset survived the export. Bundled views come from the same Blender scene.
- Added local image and GLB import, typed reference connections, source roles, an imported-mesh inspector, saved camera presets and original-byte GLB export. The sample writes its files into browser storage so its model and images reload together.
- Passed 261 Vitest tests, lint, production build and 36 Chromium Playwright tests, including desktop and phone courtyard layouts, file rejection, IndexedDB restore and byte-for-byte GLB export. The fixture passed Khronos validation with zero errors or warnings. Existing projects continue through the current migrations. Older builds need a roll-forward to open new artifact types. See ADR-026.
- Start S2 with stable component identity and a scoped move or rotation. Validate plan, cut section and aerial from that child revision. Imported meshes and bundled source images establish the S1 viewer and reference workflow.

## 2026-12-03 — Codex — aligned Sift and ArchiGAN plans

- Made the PRD capability map authoritative and aligned implementation stages, task IDs, architecture, design guidance and research docs. The order is the local reference-led board, derived views and scoped edits, controlled image generation, then integrated mesh and structured generation routes.
- Kept the original courtyard fixture and the built Interlace as distinct studies. The R2 stock structured comparison and R5 reconstruction baseline precede target selection for post-training. Corpus rights, held-out evidence and provider verification have separate gates.
- All eight editable research tests passed, along with whitespace, 69 local documentation links and 11 cross-plan task references. A standalone Three.js probe confirmed a concave profile with a courtyard void at a 37° heading. Section generation, the GLB round-trip, stock model inference and live provider quality remain open. No application code changed during plan alignment.
- Start S1 at P1.03/P1.06 by exporting the existing Blender file with named parts, then verify metre scale and axis conversion before wiring import, the reference-led board and local restore. Stage R2 checkpoints separately when compute is available.

## 2026-12-03 — Codex — xFigura workflow and build plan

- Reviewed xFigura's public canvas, image and 3D workflows, Rhino capture and segmentation, Revit import, and the published Visione/Astra tower example. The demo-board link required sign-in, so the review does not establish live repeatability or export fidelity.
- Recorded the Sift implementation sequence, ArchiGAN baselines and tuning gates, and distinct design and reconstruction measures in `XFIGURA_BUILD_PLAN.md`.
- Next: turn the original oblique courtyard into a reference-led Sift board with one approved model and three real derived views. Run the stock ArchiGAN benchmark in parallel when its checkpoints and GPU are available.
- Checks: documentation links and whitespace checked. No application code changes for this task.

## 2026-12-03 — Codex — non-orthogonal modeling comparison

- Compared Rhino/Grasshopper, Blender, Manifold WASM, CadQuery and IFC workflows. Found Harth's published Interlace visual reconstruction and the CC BY 4.0 GNI IFC collection as distinct references.
- Built an original standalone Blender courtyard with six editable bar assemblies at 0°, 60°, and 120°. The native file and rendered view are under ignored `test-results/evidence/`. This is a geometry demonstration rather than a measured Interlace reconstruction.
- Verified that the saved file reopens and moving one bar translates its facade geometry as a group. Checked repository whitespace.
- Next: test the same plan-based courtyard primitive in the candidate Sift geometry kernel and compare it with Rhino/Grasshopper. Include an arbitrary angle and an irregular footprint as separate benchmark cases. No app changes in this comparison.

## 2026-12-03 — Codex — Interlace reconstruction research

- Indexed the published site plan, superlevel plans, sections, stacking diagrams, engineering fact sheet, and built and concept views in `INTERLACE_RECONSTRUCTION.md`. Recorded a nominal 70.1 × 16.5 m bar, the distinctions between plan, section and height datums, and the gap in public exterior elevations. Exact bar transforms remain to be traced.
- Matched the live 3D background and new Paper renders to the light canvas and softened the ground plate. Removed overlapping viewport labels in local mode. Existing saved PNGs retain their original pixels.
- Checks passed: 261 Vitest tests, lint, production build, all 33 Chromium Playwright tests, and whitespace check. Reviewed the current study screenshot.
- Next: register a source plan to the section and trace a single court with its supported span. Use that prototype to compare actual plan, section and aerial outputs in a larger central model card.

## 2026-12-02 — Codex — Interlace Study and editable stacked bars

- Featured Interlace Study on the dashboard. The original concept uses seven cross-stacked bars over two open courts and ships with two branches and an automatically generated PNG.
- Added a bounded local prompt recipe for bar length, depth, floor count, and court clearance. Added a whole-volume orientation control independent of twist. Existing specs without an orientation still lay out as before.
- Checks passed: 261 Vitest tests, lint, production build, all 33 Chromium Playwright tests, and a downloaded Interlace GLB check for orthogonal transforms and zero Khronos validation errors.
- The canvas redesign and Interlace Study ship together. The generated concept mockups and browser test screenshots are local review artifacts.
- Next: evaluate the same brief against the stock ArchiGAN benchmark models once the checkpoints are staged. This study still uses slab-based conceptual geometry and a constrained prompt vocabulary.

## 2026-12-02 — Codex — canvas-first Sift workspace

- Built the selected light concept into the project workspace with a full-width board, cobalt connections, a floating toolbar, a selection-driven inspector, and a toggleable 3D viewer. Smaller screens place the inspector and viewer below the board.
- Cards draw axonometric thumbnails from each procedural building specification and load saved PNGs for Render nodes. The header Export action downloads the existing project backup. New example boards fit to the workspace and saved boards use their stored viewport.
- Checks passed: 258 unit tests, lint, production build, and all 33 Playwright tests using system Chromium. Lowering the minimum zoom on narrow screens resolved a phone fit failure. The final run verified the phone layout and the other responsive sizes.
- Next: review the featured Terraced Tower Study on a physical touch device. WebGL verification used Chromium and software rendering.

## 2026-12-02 — Codex — light-mode Sift mockups

- Generated three desktop concepts for the same fictional Harbor Commons project. In `generated_images/`, the PNGs beginning `exec-1e999df5`, `exec-62e6f8bf`, and `exec-1bc41efd` are the canvas-first, drafting, and presentation concepts respectively.
- Reviewed the generated images and verified all three PNGs are 1672 × 941. The controls and architectural renderings are illustrative. The application was not edited.
- Next: choose a direction, then map its layout to Sift's actual canvas, viewer, inspector, and revision controls.

## 2026-12-02 — Codex — editable benchmark runbook

- Documented compute and package requirements, hosted alternatives, checkpoint staging, image smoke tests, paired stock-model runs, diversity scoring, and fine-tuning prerequisites in `training/editable/BENCHMARK.md`.
- Checks passed for Bash syntax, benchmark preparation, image-smoke input selection, grading all nine authored references, and eight research tests. No application flows changed.
- Next: stage both checkpoint snapshots on a GPU machine and run the image smoke tests. Hosted provider execution and live model scores remain unverified.

## 2026-12-02 — Codex — publish research and add original studies

- Fast-forwarded GitHub `main` to `ad2cda4`, including the trainer, benchmark, and precedent shortlist. Verified the remote ref.
- Added three original studies on the research branch, with six exportable text training records. Tests cover registration outside the holdout, edit preservation, and court, bridge, and canopy geometry. No publication assets were used.
- Checks: eight Node tests, TypeScript, lint, JSONL export, and whitespace passed.
- Risk and next step: these examples exercise data preparation. A useful model experiment needs a larger set, image-conditioned examples, and stock checkpoint scores. The current rectangular representation limits the first annotation pass to simplified forms.

## 2026-12-02 — Codex — architectural precedent shortlist

- Added 18 reference projects and proposed editable operations, with The Interlace as the anchor. The first annotation pass is proposed around five projects covering repetition, section, connections, subtraction, and climate.
- Checks: Markdown whitespace, catalog coverage, and repository link verified. Documentation only.
- Next: author original studies for the first annotation pass. Verify asset-level permissions before importing publication material and record limitations of the current geometry representation.

## 2026-12-01 — Codex — expanded editable holdout

- Expanded to nine cases with two image inputs and three briefs that grade geometric constraints across multiple possible layouts. Added seeded model sampling and counting of distinct passing cell layouts.
- Checks: five Node tests, six Python trainer tests, standalone TypeScript, lint, Python compilation, prompt preparation, and rasterization of both reference plans.
- Risk and next step: checkpoint inference is still pending. Cloud's restricted egress request was not confirmed. Stage Qwen and Gemma with their processors on a GPU machine, run both on the same holdout, and review distinct proposals before selecting a LoRA candidate.

## 2026-12-01 — Codex — editable ArchiGAN benchmark pilot

- Added an isolated, versioned building definition and compiler for rectangular masses, repeated bays, and courtyard voids. Authored civic forum, courtyard revision, market hall, and image-guided terraced library cases. Added prompt preparation, local checkpoint inference, and scoring.
- Checks passed: three research tests, strict standalone TypeScript, repository lint, Python compilation and dependency imports, SVG rasterization, and grading all four authored answers. Application test and build reruns were unnecessary for this isolated research change.
- Risks: four exact-field cases are a smoke benchmark. Expand the holdout and add architectural diversity and image-adherence review before choosing a model. The benchmark has no curved geometry or Rhino export yet.
- Next: stage Qwen and Gemma with their processors in an authorized GPU environment and run the stock comparison. Both model hubs returned CONNECT 403 from this Cloud instance. Keep tuning examples separate from the benchmark and advance the precedent corpus under R4.

## 2026-12-01 — Codex — restored isolated ArchiGAN training

- Added `training/`, a packaged PyTorch reimplementation of the original 32³ voxel DCGAN with stable discriminator logits/BCE loss, DCGAN initialization, a discriminator-accuracy update guard, deterministic seeding, checkpoint/resume (model + optimizers + configs), fixed-latent epoch samples, and a checkpoint sampling CLI.
- Replaced the old hard-coded Windows/proprietary-data assumption with recursive `.npy`, `.npz`, and `.mat` loading, strict shape/finite-value validation, legacy 30³ padding, and deterministic synthetic building primitives for smoke tests. The historical `legacy/` files remain untouched.
- Kept the trainer outside the Sift runtime and documented the distinction between training this GAN from scratch and post-training a model-specific open-weight foundation model. Updated AGENTS, README, Tasks, Implementation Plan, Status, and ADR-022 accordingly.
- Checks: Python compile/TOML checks passed; 6/6 pytest tests passed; a CPU one-epoch synthetic run trained both networks, saved a checkpoint and fixed-latent samples, then the sampling CLI reloaded that checkpoint and generated two `[1, 32, 32, 32]` voxel grids. Existing-product regression checks passed: 258 Vitest tests, lint, and production build. E2E was not run because no browser runtime, persistence, viewer, or provider flow changed. PyTorch and outputs live only in ignored `training/.venv` and `training/runs`.
- Open risks: unconditional 32³ voxels are coarse; no dataset/license manifest or quantitative model-quality evaluation exists yet; no Sift import/conditioning; open-weight fine-tuning requires selecting a concrete model and hardware budget.
- Next: design R2 around architectural parameter conditioning, a licensed dataset manifest, train/validation splits, and quantitative occupancy/shape metrics; select an external open-weight model only if the owner prefers that path over evolving this DCGAN.

## 2026-10-31 — Claude — legacy files moved to `legacy/`

- Moved the legacy PyTorch prototype (`*.py`, notebook, `results/`) into `legacy/` with `git mv` (ADR-021); updated README, AGENTS.md and STATUS paths. Nothing deleted or edited. Owner: form over texture, so Tripo stays untextured.
- Checks: tsc, eslint, unit tests unaffected (no TS/product file references these paths).

## 2026-10-31 — Claude — dead-code cleanup

- Removed `lineageOf` (dead in production; only a test used it) and its assertion; added `@eslint/js` as an explicit devDependency (eslint config imports it); regenerated `docs/evidence/` from the current UI (`E2E_EVIDENCE=1`) and deleted the two stale Meshy-era screenshots (`09-hosted-model.png`, `09-paid-confirmation.png`; replaced by `*-tripo` versions).
- Audit method: scripted export-usage scan (no exports are fully unused; 28 are test-only — legitimate seams such as fixtures, `toLegacyProject`, `resetSpendLimiterForTests`), `tsc --noUnusedLocals/--noUnusedParameters` clean, dependency and CSS-class scans (only peer/type packages and dynamic class names flagged — false positives), no commented-out code or TODOs.
- Deliberately not done: removing the `export` keyword from ~80 symbols used only inside their own file (churn, no behavior gain); the legacy PyTorch files and `results/` (owner decision still pending — AGENTS.md forbids silent deletion).
- Checks: tsc, eslint, 258 unit tests, 33 Playwright tests. `npm audit --omit=dev`: 0 vulnerabilities; the full audit shows one **moderate dev-only** advisory (minimatch DoS, GHSA-g3hv-75wg-m249) reached through ESLint 9; its only offered fix is a breaking downgrade to eslint@4, so it is deliberately not applied — revisit when ESLint ships a patched minimatch.

## 2026-10-30 — Claude — architectural steering for Tripo prompts

- Added `src/lib/providers/architectural-style.ts` (ADR-020): brief-first prompt with contemporary-architecture clauses + a `negative_prompt` against vernacular/gothic/toy looks (terms the brief uses are exempt); retry once without `negative_prompt` if Tripo rejects it. Removed the old `composeArchitecturalPrompt` from `massing.ts`.
- Checks: lint, tsc, unit tests; four mutation checks caught. **Unverified:** whether it improves real Tripo output, and whether v3 accepts `negative_prompt`. Results are still untextured (`texture:false`) — an owner cost decision.
- Next: run the same brief before/after on production, tune `STYLE_CLAUSES` / `NEGATIVE_TERMS`; consider `texture: true`.

## 2026-10-09 — Claude — Tripo-only, node/connector removal, UI redesign, bloat pass

- **Providers (ADR-018):** Meshy, Hunyuan3D (fal) and Tencent adapters, env vars and docs removed; Tripo is the only hosted provider (`TRIPO_ENABLED`, `TRIPO_API_KEY`, `SIFT_ACCESS_CODE`, `SIFT_DAILY_LIMIT`). Projects saved with a removed provider still open: `settings.provider` is coerced to Local on load, jobs keep their raw provider and fail with a readable message. The provider-neutral interface/registry stays (small).
- **UI:** two identical provider cards (Local "Free", Tripo "≈ $0.30 per model (estimate)" + Unverified chip); visible Delete node button, Delete/Backspace, connector × control; reference-style layout (dotted canvas, floating pills, vertical left Add toolbar — closes the E4 toolbar deviation — docked sidebar with viewer card on top and an Inspector that expands when a node is selected; mobile bottom panel). Token-based CSS. Deleting a node with jobs previously broke saving; jobs of deleted nodes are now left out of the stored project but kept in memory for undo (an in-flight hosted job on a deleted node is lost on reload — a contracts change would be the cleaner fix).
- **Bloat (ADR-019):** removed `three-massing.ts`, moved `deriveMassing` to legacy fixtures, `/api/generate` procedural response is now `{kind:"local"}`, stale docs rewritten. Owner decision pending: legacy PyTorch files and `results/` at the repo root (AGENTS.md forbids silent deletion).
- **Checks (fresh clone):** lint, tsc, 252 unit tests, build, 33 Playwright tests, audit clean.
- **Not verified:** Tripo against a real account (docs unreachable; v3 contract from secondary sources); 1024/768 layouts only via axe/e2e, not visually; real devices (E2).
- **Next:** first real Tripo task (see DEPLOYMENT.md); owner decision on legacy Python files; optional LLM interpreter.

## 2026-10-08 — Claude — Tencent direct adapter + Tripo v3 (UNVERIFIED)

- Added `tencent-rapid` / `tencent-pro` (`src/lib/providers/tencent.ts`): TC3-HMAC-SHA256 signing via `node:crypto` (pure `signTc3`, tested against an independent derivation — no official vector exists), actions `SubmitHunyuanTo3D{Rapid,Pro}Job` / `Query…`, GLB selection from `ResultFile3Ds`, 24 h expiry, no cancel. Env: `TENCENT_HY3D_ENABLED`, `TENCENT_SECRET_ID`, `TENCENT_SECRET_KEY`. Wired through enum, registry, picker metadata, preflight, `.env.example`, e2e scenario 9 (now 6 providers).
- Tripo adapter moved to v3 (`openapi.tripo3d.ai/v3`, `/generation/text-to-model`, `/tasks/{id}`); result URLs reportedly expire ≈5 min, which the fresh-lookup `/model` route already handles.
- Added `npm run check:hosted` offline preflight and the setup checklist; owner chose Vercel team `gabelam`, domain `archigan.vercel.app`; Meshy skipped (free tier has no API keys).
- Open: a first real Tencent task will show the real `JobId` shape (shared task-id pattern may need loosening), region/host, result hosts, and whether Rapid takes English text. First real Tripo task validates v3.
- Next: owner creates Tencent/Tripo keys, enables one provider at a time with `SIFT_DAILY_LIMIT=3`, runs one task, and pastes the redacted error/result.

## 2026-10-08 — Claude — P1.02 multi-provider hosted generation (Hunyuan3D, Tripo, Meshy) — implemented, UNVERIFIED live

- **Server:** provider-neutral `HostedProvider` interface + registry (`src/lib/providers/{types,http,registry}.ts`); Meshy refactored onto it with its tests unchanged (one tightening: GLB downloads refuse redirects). New adapters `tripo.ts` (v2 `/task`, `text_to_model`, no cancel) and `hunyuan.ts` (fal.ai queue; `hunyuan3d-rapid` / `hunyuan3d-pro` ids). Per-provider fail-closed config (own flag + key + shared `SIFT_ACCESS_CODE`, `MESHY_ACCESS_CODE` fallback); one limiter counts per-IP/daily across providers (`SIFT_DAILY_LIMIT`, `MESHY_DAILY_LIMIT` fallback). Task routes take `?provider=` (default meshy); `/api/providers` is a secret-free catalog.
- **Contracts:** `providerSchema` extended additively (ADR-017). **Rollback rule:** older builds cannot read projects whose provider is `tripo`/`hunyuan3d-*`.
- **UI:** provider picker (Local, Hunyuan3D Rapid/Pro, Tripo, Meshy) with configured state, "unverified" label, estimated cost, setup guidance when disabled; paid dialog names the selected provider; polling/ingest/cancel use each job's own provider; Cancel only where the provider supports it, otherwise "Stop waiting".
- **Docs:** README, `.env.example`, DEPLOYMENT (config, smoke test, cost runbook), ARCHITECTURE, ADR-017, STATUS blockers.
- **Checks (this branch, see STATUS for final numbers):** lint, tsc, unit/component tests, build, Playwright (scenario 9 runs once per provider; security spec passes). Mutation checks done for the route fail-closed/fallback tests, adapter tests (3 each) and UI tests (8).
- **NOT verified:** fal.ai, Tripo and Meshy docs were all unreachable (egress proxy); adapters follow search-snippet summaries. No real-account call was made; all providers report `verified:false`. Cost figures are estimates (Tripo unconfirmed). E1–E4 remain outstanding; P1.01/P1.03 not started.
- **Next:** run the DEPLOYMENT smoke test per provider with throwaway keys; fix field names; resolve the Tripo v2/v3 endpoint question and fal app-id vs full-path URL question first.

## 2026-10-09 — Claude — owner decision: multi-provider hosted generation (ADR-016)

- Owner chose hosted AI generation with **Hunyuan3D (via fal.ai), Tripo, and Meshy**; Rodin rejected; local procedural remains the free default. Recorded as ADR-016; `TASKS.md` P1.02 rewritten with acceptance criteria; `STATUS.md` “Next action” now permits P1.02 only (E1–E4 still outstanding, P1.01/P1.03 still on hold).
- No code changed in this entry. Pricing in ADR-016 comes from public pages/search snippets and is unverified; `docs.meshy.ai` was unreachable from this environment and fal/Tripo docs may be too — if so, record each as a blocker in `STATUS.md` and keep adapters lenient and labelled unverified.
- Branch note: all work after PR #1 (P0.15–P0.21, gate review, handoff) lives only on `claude/determined-sagan-v8sy6v` and is not merged to `main`; new work should start from that branch's latest remote commit.

## 2026-10-09 — Claude — handoff: exceptions kept outstanding

- Owner instruction: keep exceptions E1–E4 outstanding; hand off to another session. No code changed in this entry; the MVP is deliberately **not** declared complete and P1 has **not** started.
- State: branch `claude/determined-sagan-v8sy6v` is pushed and in sync with its remote; PR #1 (P0.09–P0.14) was merged earlier, everything after P0.14 is on this branch only and **not yet merged to `main`** (no PR is open — open one when the owner asks). Last code commit `a76ad35`; Vercel status `success`.
- Fresh-clone verification at `a76ad35`: lint, tsc, 194 unit/component tests, build, audit clean, 25/25 Playwright (twice). Evidence screenshots in `docs/evidence/` are refreshed only with `E2E_EVIDENCE=1 npm run test:e2e`.
- Start the next session by reading `docs/STATUS.md` (gate review table, blockers table, “Next action”), then `docs/TASKS.md` and this log. Commands: `npm ci`, `npm run lint`, `npm run test`, `npm run test:e2e` (builds first; uses `/opt/pw-browsers/chromium` automatically in this container).
- Things the next session should know that are easy to miss: (1) hosted generation is fail-closed and needs `MESHY_ENABLED`, `MESHY_API_KEY` **and** `MESHY_ACCESS_CODE`; (2) data lives only in each visitor's browser (IndexedDB), so there is no server-side data to migrate or back up; (3) `vercel.json` pins `framework: nextjs` and `outputDirectory: .next` because the Vercel project still has an Output Directory override of `public`; (4) artifacts are immutable and append-only — never overwrite or delete them (ids are collision-checked); (5) the local interpreter only understands the vocabulary listed in `INTERPRETER_HELP`; (6) sample wording must use only words it honours; (7) async work must not apply results to a different open project (`openProjectId` guard, regression-tested); (8) the e2e suite mocks the hosted API — it never calls Meshy.
- Next: see STATUS “Next action” (E1 → E3 → E2 → E4), only on the owner's go-ahead.

## 2026-10-09 — Claude — P0 gate review

- Verified from a fresh clone (`a76ad35`): `npm ci`, lint, tsc, 194 unit/component tests, production build, audit clean, 25/25 Playwright tests twice; Vercel status `success`; tree clean after tests. Traced every requirement in `PRODUCT_REQUIREMENTS.md` and the Phase 6 gate in `IMPLEMENTATION_PLAN.md` against code/tests/evidence.
- Gaps found and fixed: descriptor text; principal sample did not match its specified brief (interpreter now parses “12-story”, “four-story podium”, “eight-story tower”, “every two floors”, “glazed”); render tone mapping ≠ viewer (parity test mutation-checked); undo/redo added (ADR-013); GLB validated by Khronos glTF-Validator; heading-order/ARIA-role a11y issues (axe now 0 violations of any impact); security e2e (no provider names/URLs/headers in client bundle, fail-closed endpoints); runbook (release/rollback/provider cost/performance budget); `E2E_BASE_URL` + bypass-secret support for smoke-testing a deployment; evidence screenshots only refresh with `E2E_EVIDENCE=1`; untracked `__pycache__` (ADR-015).
- Result: **PASS with exceptions E1–E4** recorded in `STATUS.md`. MVP intentionally NOT declared complete pending owner acceptance.
- Next: owner decision on E1–E4; then P1 work or exception closure (see STATUS “Next action”).

## 2026-10-09 — Claude — P0.21 portfolio completion (all P0 tasks implemented)

- Samples: `buildTerracedTowerStudy()` (built with the real domain functions; two branches, lineage, Render node with `autoRender`), plus Twin Towers and Cylindrical Residence; Courtyard Commons removed (ADR-011). `copyFromSample` now clones the whole board. First-run steps + “Explore the Terraced Tower Study”, canvas hint, `INTERPRETER_HELP` surfaced in inspector.
- Responsive rework (ADR-012): fixed hidden Save/All-projects/Import buttons on phones, hidden project name, inspector overlapping the canvas, stale prompt-dock CSS, media queries being overridden by later base rules; idle inspector is a slim tab; minimap hidden on small screens.
- **Bugs found by the new tests and fixed:** (1) deterministic sample ids collided with the generation artifact so a variation snapshot silently overwrote it → id collision guards in `commitVariations`/`runGeneration`/`editNodeGeometry`; (2) a render (or in-flight save) finishing after the user opened another project applied the first project’s state to the second (name/meta swapped) → `openProjectId` guard, regression-tested (mutation-checked); (3) autosave looped “Unsaved changes” because programmatic fit-view left `meta.viewport` stale → viewport re-read after save; (4) “crown roof” wording in samples was not understood by the local interpreter → samples use only honoured words and the vocabulary is documented in the UI.
- Docs: README rewritten (features, architecture, setup, credentials, tests, deploy, limitations, independence); ARCHITECTURE.md rewritten to match the code; STATUS/TASKS updated.
- Checks: lint clean, tsc clean, build passes, 190 unit/component tests, 18 Playwright tests (passed twice in a row), `npm audit` clean.
- Next: P0 gate review (see STATUS “Next action”). Remaining honest exceptions: live Meshy unverified; Chromium/software-GPU only; Vercel runtime behind protection unchecked.

## 2026-10-09 — Claude — P0.20 acceptance automation

- Added `@playwright/test`, `@axe-core/playwright`, jsdom + Testing Library (dev deps; `npm audit` clean), `playwright.config.ts` (production build via `next start`, container Chromium auto-detected), `e2e/helpers.ts` (IDB reader, canvas fingerprint, PNG decoder, minimal GLB builder, hosted-API fake, error watcher) and `e2e/acceptance.spec.ts` with one test per PRD scenario; `npm run test:e2e` / `test:all`; evidence screenshots + rendered PNGs in `docs/evidence/`.
- Findings fixed along the way: `--muted` text colour failed WCAG AA (4.27:1) → darkened; “Add next” label on the dark Generation node was ~2:1 → fixed; stale Model-inspector copy updated. Test-side races fixed (dashboard sample vs saved card while loading; reload inside the 900 ms autosave window).
- Checks: lint clean, tsc clean, build passes, 180 unit/component tests, 10/10 e2e (stable over repeated runs, ~47 s).
- Honest limits: scenario 9 is a mocked contract (live Meshy unverified); WebGL on SwiftShader only; no CI workflow committed; GLB scenario compares triangle/mesh counts and bounds with `computeLayout`, not pixel parity with the viewer.
- Next: P0.21 portfolio completion, then the P0 gate review.

## 2026-10-09 — Claude — P0.19 robust states and performance

- Added `limits.ts` (triangle/mesh budgets; enforced in `applyEdit`, viewer, GLB export; hosted GLB triangle cap), `backup.ts` (JSON export/import with validation, id-collision copy, missing-asset warnings), `probeStorage`, `viewer-fallback.tsx` (`ViewerFallback`, `ViewerBoundary`), `app/error.tsx`; viewer now probes WebGL, handles context loss with a restore button, uses `frameloop="demand"`, dpr cap, content-keyed spec (stops needless rebuilds on every autosave), PNG error feedback, GPU diagnostics hook `window.__siftGpu` (counts only). Banner for storage unavailable/save failed with Download backup / Retry save; dashboard “Import backup”.
- Checks: test 163/163, lint clean, build passes. Playwright: no-WebGL browser (fallback, GLB download, inspector, render-panel message), no-IndexedDB browser (banner, backup file), import backup, GPU geometry stable after heavy churn, idle 0 frames/2.5 s, context-loss → restore, 20 sequential 1024² offscreen renders OK.
- Found/fixed: viewer rebuilt the whole model on every unrelated state change; triangle cap (120k) was unreachable under the 240-floor schema cap → set to 60k.
- Open risks / blockers (see STATUS table): software-rasterizer-only GPU testing; backups exclude binary assets; Playwright scripts are still scratch files (P0.20 commits them).
- Next: P0.20 acceptance automation.

## 2026-10-09 — Claude — P0.18 Meshy async lifecycle (unverified live)

- Server: rewrote `providers/meshy.ts` (lenient normalization, error mapping, timeouts, allowlisted size-capped GLB download), added `providers/guard.ts` (fail-closed config, access code, per-IP + daily limiter) and `hosted-http.ts`; routes `POST /api/generate`, `GET|DELETE /api/generate/[taskId]`, `GET .../model`; `/api/providers` now also reports `accessCodeRequired`.
- Client: `hosted.ts` (pure job state machine, timeouts, backoff), `hosted-client.ts`, `paid-confirm.tsx` (explicit confirmation naming Meshy), inspector Hosted section, polling/ingest/cancel/resume in the shell, hosted GLB viewing in `model-preview.tsx` (GLTFLoader) and download. Jobs persist immediately on creation; schema gained optional `createdAt/updatedAt/outputExpiresAt` on jobs.
- Checks: test 153/153 (mocked contract + state tests), lint clean, build passes. Playwright against a **mocked** `/api/generate` verified: dialog before any request, 402 error, queued cancel, immediate job persistence, progress + 429 retry, reload-resume after re-entering the code, ingestion, viewing, reload restore.
- BLOCKERS (also in STATUS): `docs.meshy.ai` blocked by proxy (response field names unconfirmed), no Meshy key (no live call ever made), no Vercel log access. Manual smoke-test checklist added to `DEPLOYMENT.md`.
- Open risks: rate limits are per-instance; hosted meshes are not editable and cannot feed variation/render nodes; access code must be re-entered after reload; SSE streaming not implemented (polling only).
- Next: P0.19 robust states and performance.

## 2026-10-09 — Claude — blockers recorded

- Per the user’s instruction, blockers are now tracked in `docs/STATUS.md` → “Blockers and unverified items” (Meshy docs unreachable, no Meshy key, no Vercel access). Append new ones there and mention them in the handoff entry.

## 2026-10-09 — Claude — P0.17 complete persistence

- Added autosave (debounce + visibilitychange/pagehide flush + flush before navigating away), `projectSignature` change detection, save badge, persisted `settings.viewer` (optional in schema), controlled `ModelPreview` settings. Fixed a real race where an in-flight save’s `setMeta` rolled back newer edits (found by Playwright): saves now merge only name/updatedAt/artifacts/revisions.
- Answered user questions: storage is IndexedDB in each visitor’s browser (local, per browser profile + origin); no Supabase table is needed now; sync is P1.01.
- Checks: test 103/103, lint clean, build passes. Playwright: edit prompt/move node/pan/viewer changes → refresh without pressing Save → everything restored; flush on navigate keeps edits; localStorage/sessionStorage empty.
- Open risks: sample copies are not persisted until first change; autosave writes whole project each time (fine at current size); superseded render assets accumulate; unload-time IndexedDB writes are best-effort.
- Next: P0.18 Meshy lifecycle (paid-request guard first; the unauthenticated `/api/generate` is the main open security risk from the initial review).

## 2026-10-09 — Claude — P0.16 render artifact pipeline

- Added `render-settings.ts` (pure: settings parsing, `supportedResolutions`, `renderInputKey`), `render-image.ts` (offscreen three.js renderer + GPU probe), asset store functions in `storage.ts`, `recordRender` and render freshness (`pending` status) in `workflow.ts`, Render node button and inspector Render panel (settings, preview, download).
- Checks: test 97/97, lint clean, build passes. Playwright (headless Chromium/SwiftShader): decoded PNGs were exactly 1600×900, 1024×1024, 1920×1080; transparent background has real alpha; settings change / upstream edit → “Needs render”; reload restores the image from IndexedDB; download works; no page errors.
- Open risks: 1920×1080 availability relies on `maxRenderbufferSize`/viewport dims/`deviceMemory` heuristics, not an allocation test beyond a canvas-size check; render runs on the main thread; PNG geometry/view match is verified by dimensions/bbox/visual inspection, not an automated pixel diff in CI (P0.20).
- Next: P0.17 persistence audit — write a test that rebuilds the full Terraced Tower board with both branches + a render from storage.

## 2026-10-09 — Claude — P0.15 expanded 3D viewer (+ PR #1 merged, Vercel verified)

- Merged PR #1 (P0.09–P0.14 + Vercel fix) to `main`; Vercel status for the merge commit `47e43aa` was `success`. Branch restarted from `main` for new work.
- Added `viewer.ts` (pure presets/framing/metrics), view modes in `three-building.ts`, rewritten `model-preview.tsx` with a manually managed camera/controls rig (OrbitControls caches `up`, so the camera + controls are rebuilt per preset; frustum/aspect synced on resize).
- Checks: test 85/85, lint clean, build passes. Playwright screenshots confirm top/front/right/axonometric/perspective, all four modes, helpers, focus mode (dialog, Esc, focus returns to trigger), keyboard orbit/zoom/frame, and outer-canvas isolation. Console shows only the pre-existing `/favicon.ico` 404.
- Open risks: shadows are heavy in top view; viewer state is local (not persisted, not shared with the render node yet); GLB export ignores display mode by design; focus mode is a simple overlay without a full focus trap.
- Next: P0.16 render artifacts — reuse `viewer.ts` presets/modes so a render node can reproduce a view at 1024×1024 / 1600×900 offscreen.

## 2026-10-09 — Claude — P0.14 non-destructive branching

- Added `branchFrom`, `commitVariations`, `upstreamArtifactId`, `lineageOf`, `versionsOf`, `restoreVersion` to `workflow.ts`; Branch button on nodes, lane labels, versions fieldset in the inspector; `persist` now snapshots changed variations before saving (also triggered by textarea blur and inspector edits).
- Checks: test 71/71, lint clean, build passes. Playwright: branch → edit branch B floors, follow-up prompt on branch A → distinct previews → save → reload → identical geometry, labels, 6 nodes / 5 edges, correct per-branch version history; no page errors.
- Open risks: variation display still derives from its recipe (snapshots are lineage records, not the render source); no UI to delete a branch other than Backspace on nodes (artifacts remain); snapshots accumulate with each recipe change; blur-triggered autosave also saves other pending edits.
- Next: P0.15 expanded viewer.

## 2026-10-09 — Claude — P0.13 contextual inspector (+ Vercel output directory)

- Added `spec-edit.ts` (typed `SpecEdit`, `applyEdit` validated through `buildingSpecSchema`, replay/merge helpers), `editNodeGeometry` in `workflow.ts`, and `inspector.tsx`; canvas shrinks to make room for the inspector; provider switch moved from the header into the Generation inspector.
- Vercel: user reported `No Output Directory named "public"`; `vercel.json` now sets `outputDirectory: ".next"`. Commit `b0fc5f3` reports GitHub status `success`; app behavior behind protection still unverified. Recommended: also clear the Output Directory override in Project Settings.
- Checks: test 63/63, lint clean, build passes. Playwright: per-node inspector contents (no irrelevant controls), generation edit → revision + persisted, invalid edit message, variation edit leaves source unchanged, collapse/expand, reload restores both.
- Open risks: no UI to browse/restore earlier revisions yet (P0.14); each committed edit on a Generation node adds an artifact (no pruning); inspector volume selector defaults to the first volume.
- Next: P0.14 branching — show lineage and let a design fork into two visible branches.

## 2026-10-09 — Claude — P0.12 typed executable canvas

- UI moved onto `SiftProjectV2`: new `workflow.ts` (evaluate/connect/add/run/preview), typed handles in `studio-node.tsx`, rewritten `studio-shell.tsx` (add toolbar, Add-next menu, `isValidConnection`, viewport persistence). Storage API is v2-native; v1 samples moved to `legacy-fixtures.ts`; samples/projects are v2.
- Checks: test 54/54, lint clean, build passes. Playwright: example → Run → preview, contextual Render add, invalid port drag rejected, prompt edit → out-of-date → re-run, pan + save + reload restores viewport/nodes/edges; no page errors.
- Open risks: prompt dock removed (prompt now lives in the Prompt node); `/api/generate` legacy; render node inert; no per-node delete button (Backspace works).
- Next: user reported failing Vercel preview deployment — debug first; then P0.13/P0.14.

## 2026-10-09 — Claude — P0.11 project dashboard and CRUD

- Added `dashboard.tsx`, `projects.ts` (name validation, unique names, blank/sample-copy/rename helpers), `deleteProject` with tombstones in `storage.ts`, and `fake-indexeddb` (dev dep) storage tests. Shell now opens on the dashboard; brand/“All projects” returns to it; blank projects show example-brief chips and an empty preview.
- Checks: test 43/43, lint clean, build passes. Playwright flow verified first run → example → generate (autosave) → rename (incl. blank-name error) → reload → open → delete with confirmation → reload → sample copy; no page errors.
- Open risks: deletion is permanent; rename uniqueness is checked against loaded list only; `saveProject` of an open project whose record was deleted elsewhere revives it (intended).
- Next: P0.12 typed canvas (prompt/generation/model/render/variation nodes, port validation in `onConnect` using `graph.ts`, persisted viewport) — this is where the UI should move onto `SiftProjectV2`.

## 2026-10-08 — Claude — P0.10 architectural geometry engine

- Added `geometry.ts` (pure layout), `typologies.ts` (`detectTypology`, `deriveBuildingSpec`, `describeSpec`), `three-building.ts` (mesh builder + disposal); switched `model-preview.tsx` and `studio-shell.tsx` to `BuildingSpec`. `three-massing.ts` is retained but unused.
- Checks: test 34/34, lint clean, build passes; Playwright screenshots confirmed four visibly distinct typologies, no page errors.
- Open risks: spec is derived, not persisted; facade vertical/grid and courtyard voids unimplemented; slight shimmer on glazing bands at distance; viewer framing still fixed camera (P0.15).
- Next: P0.11 dashboard/CRUD, then P0.12–P0.14 to move the UI onto v2 and persist specs.

## 2026-10-08 — Claude — P0.09 canonical contracts and migration

- Added v2 Zod contracts to `contracts.ts`, port/connection/cycle validation in `graph.ts`, and v1→v2 migration plus `toLegacyProject` projection and `reconcileStores` in `migrate.ts`.
- Hardened `storage.ts`: atomic `update`, no dropping of unreadable records, legacy key kept read-only (fixes the silent-data-loss risk found in review). UI is unchanged.
- Checks: `npm run test` 20/20, `npm run lint` clean, `npm run build` passes. IndexedDB behavior itself is untested.
- Open risks: legacy edges that break port rules are dropped on migration (UI `onConnect` still allows arbitrary wiring); `BuildingSpec` from migration is approximate; project list capped at 30.
- Next: P0.10 geometry engine on `BuildingSpec`; consider adding `fake-indexeddb` tests. Review items not yet addressed: paid Meshy endpoint guard/status route (P0.18), tracked `__pycache__` files.

## 2026-10-08 — Codex — Vercel deployment recorded

- Recorded the user-created `booth-os/archigan` Vercel project, deployment URL, and dashboard link in `DEPLOYMENT.md` and README.
- Verified the deployment hostname reaches Vercel but redirects unauthenticated requests to Vercel SSO/Deployment Protection.
- Vercel connector inspection returned `403` for the `booth-os` scope; the fallback CLI is not installed. Target environment, source commit, logs, and protected application behavior therefore remain unverified.
- Tests: not rerun because only Markdown documentation changed.
- Next deployment action: use an authorized Vercel identity and the checklist in `DEPLOYMENT.md`; do not disable protection solely for automation.

## 2026-10-08 — Codex — Master brief reconciliation

- Added `PRODUCT_REQUIREMENTS.md` as the durable, implementation-oriented source for the full user-supplied master brief.
- Rebuilt `IMPLEMENTATION_PLAN.md` into Phases 0–6 with delivered baselines, remaining work, and strict exit gates.
- Reprioritized `TASKS.md`: the current app remains a verified foundation, while canonical contracts, richer geometry, project CRUD, typed canvas execution, inspector, branching, expanded viewer, render artifacts, complete persistence, Meshy lifecycle, robust states, acceptance automation, and portfolio completion are explicit P0 work.
- Updated agent rules, decisions, and status so neither Codex nor Claude Code can mistake the existing vertical slice for the master-brief definition of done.
- Tests: not rerun because this handoff changed Markdown coordination files only.
- Next: implement P0.09 canonical contracts/schema migration, followed by P0.10 architectural geometry.

## 2026-10-08 — Codex — Sift 2.0 foundation

- Preserved the clean legacy PyTorch project and documented it as historical/reference-only.
- Added shared agent rules, roadmap, task acceptance criteria, architecture/contracts, decisions, status, and this handoff log.
- Added the first local-first Next.js vertical slice: workflow graph, procedural 3D, refinement, local projects, samples, exports, and server-only provider boundary.
- Verified official public docs describe xFigura as a node-based multi-model workspace and Meshy v2 Text-to-3D as an async preview/refine API. No live Meshy account call was made.
- Checks: `npm run test` passed (6/6), `npm run lint` passed, `npm run build` passed, and `npm audit --audit-level=high` reported zero vulnerabilities.
- Browser smoke test: prompt + refinement regenerated a 20-level glass tower, IndexedDB save updated the local project list, R3F rendered successfully, and GLB serialization reached the completed download state.
- Next: add automated browser end-to-end coverage, or configure a paid Meshy test key and add explicit credit confirmation before attempting the P1 live-provider smoke test.

