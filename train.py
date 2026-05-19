"""LoRA SFT fine-tuning for Gemma-2B on a programming-tutor dataset.

Uses 4-bit quantization (bitsandbytes) on the base model and trains LoRA
adapters with `peft` + `trl.SFTTrainer`. Tested on a single Colab T4.

The adapter weights (a few hundred MB at most) are saved to `--output-dir`.
Use `inference.py` to load them on top of the base model, or merge + push
with `scripts/upload_to_hub.py`.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", default="google/gemma-2b-it")
    p.add_argument("--train-file", default="data/train.jsonl")
    p.add_argument("--output-dir", default="out/adapter")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8,
                   help="Effective batch = batch_size * grad_accum.")
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    print(f"Loading base model {args.base_model} in 4-bit...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
    )

    # LoRA targets the attention projections — q, k, v, o.
    # Targeting the MLP projections too would gain a touch of quality but
    # also pushes VRAM right against the T4 limit, so we keep it lean.
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )

    print(f"Loading dataset {args.train_file}...")
    dataset = load_dataset("json", data_files=args.train_file, split="train")

    sft_config = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        max_seq_length=args.max_seq_len,
        logging_steps=10,
        save_strategy="epoch",
        bf16=False,
        fp16=True,
        gradient_checkpointing=True,
        seed=args.seed,
        dataset_text_field="text",
        report_to=[],
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=lora_config,
        tokenizer=tokenizer,
        args=sft_config,
    )

    print("Starting training...")
    trainer.train()

    out = Path(args.output_dir)
    trainer.save_model(str(out))
    tokenizer.save_pretrained(str(out))
    print(f"Saved adapter + tokenizer to {out}")


if __name__ == "__main__":
    main()
