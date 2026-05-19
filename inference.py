"""Interactive inference for the programming-tutor adapter.

Loads `google/gemma-2b-it` in 4-bit and applies the LoRA adapter from
`--adapter` (or fetches the published adapter from the Hub if `--adapter`
points to a repo id).
"""
from __future__ import annotations

import argparse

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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", default="google/gemma-2b-it")
    p.add_argument("--adapter", required=True,
                   help="Local path or HF repo id of the LoRA adapter.")
    p.add_argument("--max-new-tokens", type=int, default=400)
    p.add_argument("--temperature", type=float, default=0.4)
    args = p.parse_args()

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    print(f"Loading {args.base_model} in 4-bit...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model, quantization_config=bnb_config, device_map="auto"
    )
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()

    print("ready. enter a question (blank line to quit).")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            break

        prompt = build_prompt(question)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                do_sample=args.temperature > 0,
                pad_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        print(text.strip())


if __name__ == "__main__":
    main()
