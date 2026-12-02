# Editable ArchiGAN benchmark

ArchiGAN proposes building definitions from briefs or reference images. Sift is
the design workspace that can eventually consume them. This research contract
uses metre-based rectangular solids, repeated bays, and full-height courtyard
cuts. It compiles to component-labelled solid cells and an SVG plan. A future
geometry backend can add profile curves, lofts, and Rhino export.

From the repository root, with the existing Node dependencies installed:

```sh
node --test training/editable/benchmark.test.mts
node training/editable/benchmark.mts prepare training/runs/editable-benchmark
```

The nine authored cases cover civic courtyards, a repeated market hall,
branching pavilions, three revisions, and two reference plans. Three cases
accept multiple layouts that satisfy geometric constraints. The prompt bundle
includes the schema and any revision input. Reference answers stay in the
grader. Keep these cases out of tuning data.

For checkpoint inference, stage the model, its processor files, and a compatible
PyTorch environment. CairoSVG requires the Cairo shared library. The runner
rasterizes the reference plan locally and loads checkpoint files only from disk.

```sh
python -m pip install 'transformers>=5.5,<6' accelerate Pillow CairoSVG
python training/editable/infer.py /path/to/checkpoint training/runs/editable-benchmark training/runs/predictions.json
node training/editable/benchmark.mts grade training/runs/predictions.json
```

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
