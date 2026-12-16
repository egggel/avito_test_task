"""Train the two-epoch BF16 LoRA adapter on one GPU."""

import argparse
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer

from dataset import (
    ANSWER_TOKENS, MAX_LENGTH, MODEL_ID, MODEL_REVISION, TRAIN_INSTRUCTION,
    prompt_ids, training_splits,
)


def tokenize_split(rows, tokenizer):
    examples = []
    shortened = 0
    for row in tqdm(rows, desc="Tokenizing", unit="dialogue"):
        answer = tokenizer.encode(row["target"], add_special_tokens=False) + [tokenizer.eos_token_id]
        if len(answer) > ANSWER_TOKENS:
            raise ValueError(f"Target exceeds {ANSWER_TOKENS} tokens for chat {row['chat_id']}")
        prompt, truncated = prompt_ids(
            tokenizer, row, MAX_LENGTH - ANSWER_TOKENS, instruction=TRAIN_INSTRUCTION,
        )
        shortened += truncated
        examples.append({
            "input_ids": prompt + answer,
            "completion_mask": [0] * len(prompt) + [1] * len(answer),
        })
    print(f"Tokenized {len(examples):,} dialogues. Shortened prompts: {shortened}.")
    return Dataset.from_list(examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("runs/two-epochs"))
    args = parser.parse_args()

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        parser.error("Expose one BF16 CUDA GPU using CUDA_VISIBLE_DEVICES.")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output directory.")

    train_rows, val_rows = training_splits(args.data_dir)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    train = tokenize_split(train_rows, tokenizer)
    val = tokenize_split(val_rows, tokenizer)

    set_seed(42)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, dtype=torch.bfloat16, attn_implementation="sdpa",
    )
    model.config.use_cache = False
    lora = LoraConfig(
        task_type="CAUSAL_LM",
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=(
            r".*language_model\.layers\.\d+\.(self_attn|linear_attn|mlp)\."
            r"(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj|down_proj)"
        ),
    )
    config = SFTConfig(
        output_dir=str(args.output),
        max_length=MAX_LENGTH,
        completion_only_loss=True,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        per_device_train_batch_size=4,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,
        train_sampling_strategy="group_by_length",
        learning_rate=1e-4,
        weight_decay=0.001,
        lr_scheduler_type="cosine_with_min_lr",
        lr_scheduler_kwargs={"min_lr": 5e-6},
        warmup_steps=0.03,
        num_train_epochs=2,
        logging_steps=20,
        eval_strategy="epoch",
        prediction_loss_only=True,
        save_strategy="no",
        report_to="none",
        seed=42,
    )
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=train,
        eval_dataset=val,
        processing_class=tokenizer,
        peft_config=lora,
    )
    trainer.model.print_trainable_parameters()
    trainer.train()
    adapter = args.output / "adapter"
    trainer.save_model(str(adapter))
    tokenizer.save_pretrained(adapter)
    print(f"Adapter saved to {adapter}.")


if __name__ == "__main__":
    main()
