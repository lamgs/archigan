# Editable ArchiGAN benchmark

ArchiGAN proposes building definitions from briefs or reference images. Sift is
the design workspace that can eventually consume them. This research contract
uses metre-based rectangular solids, repeated bays, and full-height courtyard
cuts. It compiles to component-labelled solid cells and an SVG plan. A future
geometry backend can add profile curves, lofts, and Rhino export.

Start with the [benchmark runbook](BENCHMARK.md) for machine requirements,
checkpoint staging, hosted GPU options, smoke tests, and result reporting.

From the repository root, with the existing Node dependencies installed:

```sh
node --test training/editable/benchmark.test.mts
node training/editable/benchmark.mts prepare training/runs/editable-benchmark
```

The executable suite is the R2 structured baseline. The planned R5 reconstruction
suite adds observed photographs and calibrated multi-input cases, scores withheld
evidence, and can compare native meshes with structured geometry. See the
[research sequence](../../docs/IMPLEMENTATION_PLAN.md#research-in-parallel).

The nine authored cases cover civic courtyards, a repeated market hall,
branching pavilions, three revisions, and two reference plans. Three cases
accept multiple layouts that satisfy geometric constraints. The prompt bundle
includes the schema and any revision input. Reference answers stay in the
grader. Keep these cases out of tuning data.

Run Qwen3.5-4B and Gemma 4 E4B against the same cases. The grader reports
missing or invalid outputs, missed requirements, unexpected added components,
edits outside the requested fields, and failed geometric constraints.
Predictions are keyed by case ID. For a diversity probe, run inference several
times with different `--seed` values and score each model's files together:

```sh
node training/editable/benchmark.mts variants training/runs/qwen-seed-1.json training/runs/qwen-seed-2.json
```

This counts distinct, passing compiled cell layouts, ignoring component
order. Small geometric changes count as distinct. Architect review is needed
to assess whether the results are meaningfully different concepts.

## Web corpus

Prioritize projects with plans, sections, or models and explicit permission for
the intended training use. Record a source URL, asset-level license, project ID,
and mapping to editable components for each accepted example. Keep related
views and revisions of a project in the same split.
See the [architectural precedent shortlist](precedents.md) for proposed studies.

## Original training studies

Three original studies apply ideas from The Interlace, SESC Pompéia, and Gando
Primary School to new briefs. Each provides a creation example and a revision.
The Interlace study uses perpendicular bars within the current rectangular
schema. The published project is cited as design inspiration. The examples
contain original geometry and text.

```sh
mkdir -p training/runs
node training/editable/studies.mts > training/runs/precedent-studies.jsonl
node --test training/editable/*.test.mts
```

Each JSONL record includes a project ID, split, precedent provenance, and
user/assistant messages. These six text examples can exercise a tuning data
pipeline. A useful training run will need a larger, independently reviewed set.
