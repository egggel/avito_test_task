"""Generate exact price predictions with the final LoRA adapter."""

import argparse
import csv
from pathlib import Path

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoTokenizer

from dataset import (
    ANSWER_TOKENS, MAX_LENGTH, MODEL_ID, MODEL_REVISION, PREDICT_INSTRUCTION, prompt_ids, read_split,
)
from metrics import print_metrics, score_predictions


@torch.inference_mode()
def generate_predictions(model, tokenizer, rows, batch_size, budget):
    encoded = [
        prompt_ids(tokenizer, row, budget, instruction=PREDICT_INSTRUCTION)
        for row in tqdm(rows, desc="Tokenizing", unit="dialogue")
    ]
    order = sorted(range(len(rows)), key=lambda index: len(encoded[index][0]))
    predictions = [""] * len(rows)
    with tqdm(total=len(rows), desc="Predicting", unit="dialogue") as progress:
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            prompts = [encoded[index][0] for index in indices]
            inputs = tokenizer.pad({"input_ids": prompts}, return_tensors="pt").to("cuda")
            output = model.generate(
                **inputs,
                do_sample=False,
                use_cache=True,
                max_new_tokens=ANSWER_TOKENS,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
            answers = tokenizer.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            for index, answer in zip(indices, answers, strict=True):
                predictions[index] = answer.strip()
            progress.update(len(indices))
    print(f"Shortened dialogues: {sum(shortened for _, shortened in encoded)}.")
    return predictions


def write_predictions(path, rows, predictions, column):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["chat_id", column])
        writer.writerows((row["chat_id"], answer) for row, answer in zip(rows, predictions, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    output = args.output or Path("answer.csv" if args.split == "test" else "val_predictions.csv")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if output.exists():
        parser.error(f"Output already exists: {output}")
    if not all((args.adapter / name).is_file() for name in ("adapter_config.json", "adapter_model.safetensors")):
        parser.error(f"LoRA adapter files not found in {args.adapter}")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        parser.error("Expose one BF16 CUDA GPU using CUDA_VISIBLE_DEVICES.")

    rows = read_split(args.data_dir, args.split)
    if not rows:
        parser.error(f"No rows in {args.split}.csv")
    tokenizer = AutoTokenizer.from_pretrained(args.adapter, padding_side="left")
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, dtype=torch.bfloat16, attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(model, args.adapter).cuda().eval()
    budget = MAX_LENGTH - ANSWER_TOKENS if args.split == "val" else None
    predictions = generate_predictions(model, tokenizer, rows, args.batch_size, budget)

    column = "target" if args.split == "val" else "target_price"
    write_predictions(output, rows, predictions, column)
    if args.split == "val":
        print_metrics(score_predictions(rows, predictions))
    print(f"Saved {len(rows):,} predictions to {output}.")


if __name__ == "__main__":
    main()
