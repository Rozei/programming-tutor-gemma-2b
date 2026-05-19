"""Side-by-side qualitative eval: base model vs. tuned adapter.

For each prompt in `--prompts`, generates one completion from the base
Gemma-2B-IT and one from the tuned model (base + adapter), then writes a
markdown report so you can eyeball the difference.

Not an automated metric — small tutor adapters live or die on response
shape (length, code-density, tone) which is easier to check by eye than
to summarize with a single number.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


SYSTEM_HINT = (
    "You are a concise programming tutor. Answer with a short explanation "
    "followed by a minimal, runnable code snippet. Avoid disclaimers."
)


def build_prompt(question: str) -> str:
    user = f"{SYSTEM_HINT}\n\n{question.strip()}"
    return (
        "<start_of_turn>user\n"
        f"{user}\n"
        "<end_of_turn>\n"
        "<start_of_turn>model\n"
    )


def generate(model, tokenizer, prompt: str, max_new_tokens: int) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", default="google/gemma-2b-it")
    p.add_argument("--adapter", required=True)
    p.add_argument("--prompts", default="eval_prompts.txt")
    p.add_argument("--out", default="eval_output.md")
    p.add_argument("--max-new-tokens", type=int, default=300)
    args = p.parse_args()

    prompts = [line.strip() for line in Path(args.prompts).read_text().splitlines() if line.strip()]

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model, quantization_config=bnb_config, device_map="auto"
    )

    base.eval()
    tuned = PeftModel.from_pretrained(base, args.adapter)
    tuned.eval()

    lines = ["# Eval — base vs. tuned\n"]
    for q in prompts:
        prompt = build_prompt(q)
        base_text = generate(base, tokenizer, prompt, args.max_new_tokens)
        # PeftModel wraps the base model in-place; calling generate on `tuned` uses adapter weights.
        tuned_text = generate(tuned, tokenizer, prompt, args.max_new_tokens)
        lines.append(f"## Q: {q}\n")
        lines.append(f"**Base:**\n\n```\n{base_text}\n```\n")
        lines.append(f"**Tuned:**\n\n```\n{tuned_text}\n```\n")

    Path(args.out).write_text("\n".join(lines))
    print(f"Wrote eval report to {args.out}")


if __name__ == "__main__":
    main()
