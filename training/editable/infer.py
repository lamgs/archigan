"""Run the editable-design benchmark with a staged local vision-language model."""

import argparse
from io import BytesIO
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, help="Sample at temperature 0.7 with this seed. Default is greedy.")
    args = parser.parse_args()
    if not args.checkpoint.is_dir():
        parser.error("checkpoint must be a staged local directory")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    import cairosvg
    from PIL import Image
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, set_seed

    prompts = json.loads((args.benchmark / "prompts.json").read_text())
    schema = (args.benchmark / "schema.json").read_text()
    processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.checkpoint, local_files_only=True, dtype="auto", device_map="auto"
    ).eval()

    results = {}
    for index, prompt in enumerate(prompts):
        task = prompt["brief"]
        if "source" in prompt:
            task += "\nSource design:\n" + json.dumps(prompt["source"])
        content = []
        if "image" in prompt:
            image_path = args.benchmark / Path(prompt["image"]).name
            png = cairosvg.svg2png(bytestring=image_path.read_bytes())
            with Image.open(BytesIO(png)) as image:
                content.append({"type": "image", "image": image.convert("RGB")})
        content.append({"type": "text", "text": prompt["system"] + "\n" + task + "\nJSON Schema:\n" + schema})
        inputs = processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to(model.device)
        sampling = {"do_sample": False}
        if args.seed is not None:
            set_seed(args.seed + index)
            sampling = {"do_sample": True, "temperature": 0.7, "top_p": 0.9}
        with torch.inference_mode():
            tokens = model.generate(**inputs, max_new_tokens=args.max_new_tokens, **sampling)
        output = processor.batch_decode(tokens[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
        output = output.rsplit("</think>", 1)[-1].strip()
        if output.startswith("```") and output.endswith("```") and "\n" in output:
            output = output.split("\n", 1)[1][:-3].strip()
        try:
            results[prompt["id"]] = json.loads(output)
        except ValueError:
            results[prompt["id"]] = output

    with args.predictions.open("x", encoding="utf-8") as destination:
        json.dump(results, destination, indent=2)
        destination.write("\n")


if __name__ == "__main__":
    main()
