# Run the editable ArchiGAN benchmark

This procedure runs the current structured smoke suite, which is the first part of R2. The [research sequence](../../docs/IMPLEMENTATION_PLAN.md#research-in-parallel) defines how R2, corpus work, R5 reconstruction and post-training fit together.

This compares the stock Qwen3.5-4B and Gemma 4 E4B instruction checkpoints on the same nine held-out architectural design tasks. The suite covers briefs, image references, and revisions. It scores valid geometry, requested dimensions and relationships, and preservation of components outside the requested edit. The synthetic studies used for training preparation are separate from these nine cases.

## Choose where to run

| Environment | When to use it |
| --- | --- |
| **Runpod GPU Pod** | Easiest fit for the existing commands. Launch a Linux PyTorch Pod, mount a volume for the checkout, weights, and results, and run the shell steps below. A 24 GB NVIDIA GPU is a starting point for sequential inference. Save results before stopping or terminating the Pod and check whether the volume continues to incur storage charges. [Runpod storage options](https://docs.runpod.io/pods/storage/types) |
| **Modal GPU job** | Good for repeatable remote runs. Package the same runner and Node grader into a job and attach a Volume for model snapshots and results. This repo does not provide a Modal job definition. [Modal GPUs](https://modal.com/docs/guide/gpu) · [Volumes](https://modal.com/docs/guide/volumes) |
| **Google Colab** | Good for an interactive smoke test. GPU type, availability, and session lifetime vary. Export predictions and logs outside the notebook VM at the end of each run. [Colab FAQ](https://research.google.com/colaboratory/faq.html) |
| **Hugging Face Inference Endpoint** | Good when a hosted service is preferable to a shell. Check that the backend supports both the exact checkpoint revision and image input. A small API adapter is required to send the same prompts and rasterized plans and return the grader's JSON format. Label endpoint results separately because serving defaults, quantization, and chat templates can differ. [Endpoint configuration](https://huggingface.co/docs/inference-endpoints/guides/configuration) |

Start with a rented GPU Pod if you want the same code path for benchmarking and a later adapter experiment. A sufficiently provisioned CPU machine can run the benchmark more slowly. The Codex Cloud workspace last had no visible GPU and blocked direct model hub downloads, but it can prepare and score runs offline.

## 1. Set up the machine

- Linux, Git, Node.js 24 with npm, and Python 3.11 or 3.12 with `venv`. Use a PyTorch build compatible with the machine's GPU driver. A provider PyTorch image can supply it. [PyTorch install selector](https://pytorch.org/get-started/locally/)
- The Cairo shared library for SVG rasterization. On Debian or Ubuntu, the package is `libcairo2`. Install it through the OS package manager if the image lacks it.
- Enough persistent disk space for both checkpoint snapshots, dependencies, and results. **50 GB free** is a practical initial allocation. Check the [Qwen checkpoint files](https://huggingface.co/Qwen/Qwen3.5-4B/tree/main) and [Gemma checkpoint files](https://huggingface.co/google/gemma-4-E4B-it/tree/main) before provisioning.
- Model-hub access for staging, or a copy of both complete snapshots including weights, configuration, tokenizer, processor, and chat template files.

Run these commands in Bash from a writable directory on the machine. If the repo is already present, enter it and record the exact commit you want to test.

```bash
git clone https://github.com/lamgs/archigan.git
cd archigan
git rev-parse HEAD
node --version
npm ci
nvidia-smi

# Use the provider's Python with working PyTorch.
python -m venv --system-site-packages training/.venv
source training/.venv/bin/activate
python -m pip install 'transformers>=5.5,<6' accelerate Pillow CairoSVG
python -c 'import cairosvg, torch; from transformers import AutoProcessor, AutoModelForImageTextToText; print(torch.__version__, torch.cuda.is_available()); assert torch.cuda.is_available()'

node --test training/editable/benchmark.test.mts
```

For CPU execution, omit the `nvidia-smi` commands and the CUDA assertion. If the provider image has no PyTorch, install the appropriate build inside the virtual environment before running the checks. Record the versions that work and reuse them for follow-up comparisons.

## 2. Stage the checkpoints and prepare the inputs

Copy the full revision SHA from each model's Hugging Face history and substitute it below. If you already have staged weights, point the runner to their directories and record their source revisions instead. Use `hf auth login` only if access to the chosen model requires it. [Hugging Face download instructions](https://huggingface.co/docs/hub/en/models-downloading)

```bash
model_dir="$PWD/training/runs/models"
run_dir="$PWD/training/runs/benchmark-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$model_dir" "$run_dir"

qwen_revision='REPLACE_WITH_QWEN_REVISION_SHA'
gemma_revision='REPLACE_WITH_GEMMA_REVISION_SHA'
hf download Qwen/Qwen3.5-4B --revision "$qwen_revision" --local-dir "$model_dir/qwen-$qwen_revision"
hf download google/gemma-4-E4B-it --revision "$gemma_revision" --local-dir "$model_dir/gemma-$gemma_revision"
qwen="$model_dir/qwen-$qwen_revision"
gemma="$model_dir/gemma-$gemma_revision"

node training/editable/benchmark.mts prepare "$run_dir/input"
git rev-parse HEAD > "$run_dir/git-revision.txt"
git status --short > "$run_dir/git-status.txt"
python -m pip freeze > "$run_dir/python-packages.txt"
nvidia-smi > "$run_dir/gpu.txt"
printf '%s\n' "Qwen/Qwen3.5-4B $qwen_revision" "google/gemma-4-E4B-it $gemma_revision" > "$run_dir/model-revisions.txt"
```

The runner loads local files only. Keep snapshots outside Git. Store the run directory somewhere durable and retain the input bundle with the results, especially if running from a checkout with local edits.

## 3. Smoke-test the image path, then run both baselines

The smoke run exercises a real image case, including rasterization and the model's processor. Inference creates a new output file, so choose a fresh file name for each retry.

```bash
cp -R "$run_dir/input" "$run_dir/smoke-input"
node --input-type=module -e '
  import { readFileSync, writeFileSync } from "node:fs";
  const path = process.argv[1];
  const imageCase = JSON.parse(readFileSync(path, "utf8")).find(({ image }) => image);
  if (!imageCase) throw new Error("Expected an image case");
  writeFileSync(path, JSON.stringify([imageCase]));
' "$run_dir/smoke-input/prompts.json"

for model in qwen gemma; do
  python training/editable/infer.py "${!model}" "$run_dir/smoke-input" "$run_dir/$model-smoke.json" || break
done
```

Look for a completed prediction from each model before launching the full run. Inspect output and GPU memory. If a model runs out of memory, use a larger GPU or document a quantized configuration as a separate experiment. If the smoke output is an invalid design, keep it as a model result and inspect whether it was truncated or whether inference failed.

```bash
for model in qwen gemma; do
  python training/editable/infer.py "${!model}" "$run_dir/input" "$run_dir/$model-greedy.json" || break
  node training/editable/benchmark.mts grade "$run_dir/$model-greedy.json" > "$run_dir/$model-grades.json" || break
done
```

Both runs use the same prepared prompts and 2,048-token output cap. Keep greedy predictions for correctness comparisons. For diversity, use the same sampled seeds for both models and grade each model's samples together.

```bash
for model in qwen gemma; do
  for seed in 11 22 33; do
    python training/editable/infer.py "${!model}" "$run_dir/input" "$run_dir/$model-$seed.json" --seed "$seed" || break 2
  done
  node training/editable/benchmark.mts variants "$run_dir/$model-11.json" "$run_dir/$model-22.json" "$run_dir/$model-33.json" > "$run_dir/$model-variants.json" || break
done
```

## 4. Save the result and decide what to tune

- Keep predictions, per-case grades, diversity summaries, input bundle, model revisions, checkout state, hardware, and package versions. Record the backend, dtype or quantization, output cap, and sampling settings alongside any runtime or cost comparison.
- Report passes out of nine for each stock model. Review image cases and revisions separately. Look at missed dimensions, violations of geometric constraints, and unintended edits. Check the layouts visually before treating a count of distinct passing cells as design diversity.
- For a hosted API, create the same JSON object keyed by case ID. Values are the predicted building definitions or the original response string if it cannot be parsed. Rasterize the same SVG references and send the same brief, optional source design, and schema. Feed predictions to the same grader and record API settings.
- Collect an independent, reviewed training set before tuning. The local study exporter, when available, supplies six examples to smoke-test ingestion. Keep whole project families separate across splits. A first LoRA pilot can target roughly 100–300 reviewed examples covering creation, plan-to-geometry, and edits.
- The repo does not yet include a LoRA training command for these checkpoints. Once the stock scores and data are ready, use a multimodal supervised fine-tuning recipe for the selected model and rerun the same benchmark against the adapter and its frozen baseline. [TRL multimodal fine-tuning guide](https://huggingface.co/docs/trl/main/training_vlm_sft)

## Planned comparison beyond the smoke suite

1. **Design from text (R2).** Keep the nine cases intact. Add separately versioned arbitrary-heading, irregular footprint, open-court and partial-edit cases. Compare local procedural, direct text-to-mesh and structured routes with matched briefs and an attempt cap. On the structured route, compare plain prompting, architectural steering and retrieved rules with the same checkpoint and seeds.
2. **Reconstruction (R5).** Compare hosted Tripo, a stock image-to-mesh checkpoint such as TRELLIS.2 if licensed and available, and the structured route. Group single image, multiple observed images and plan-plus-photo results. Preserve original units and registration or label a scale-aligned score explicitly. Score withheld outline/silhouette, dimensions, individual parts and open courts. A generated rear view is a hypothesis; observed rear views can be input evidence or held out for evaluation.
3. **Review and decide (R3/R6).** Record valid-output rate, diversity, architect preference with neutral views, edit preservation, measured error and uncertainty. Write the unit of cost and latency, every failed attempt, and time to an approved result. Set per-case thresholds before benchmarking from the source precision. Train the structured adapter after choosing the checkpoint and producing rights-cleared, reviewed examples. A separate native mesh tuning run depends on a reproducible failure after stock comparison and suitable calibrated image/geometry data.

These additions are a protocol. The current TypeScript grader consumes structured definitions and compilations. A future mesh scorer needs registration and representation-neutral comparisons, alongside the existing grader. Keep project families and their derivatives together across splits, and exclude held-out projects from retrieval in benchmark runs.
