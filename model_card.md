---
license: gemma
base_model: google/gemma-2b-it
library_name: peft
pipeline_tag: text-generation
language:
  - en
tags:
  - gemma
  - lora
  - peft
  - programming
  - tutor
  - fine-tuned
---

# programming-tutor-gemma-2b

A small **LoRA adapter** on top of [`google/gemma-2b-it`](https://huggingface.co/google/gemma-2b-it), fine-tuned to answer beginner programming questions with **short explanations + a minimal runnable code snippet**.

## Intended use

- Beginner-level Python questions ("how do I read a JSON file", "what's a list comprehension").
- Quick reference answers where you want code, not a 500-word essay.
- Educational / hobby use.

## Out-of-scope

- Production code generation.
- Advanced systems / concurrency / security questions — Gemma-2B is too small for those, regardless of fine-tuning.
- Languages other than English.
- Multi-turn dialogue (training was single-turn Q→A).

## How to use

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch.float16)

tok = AutoTokenizer.from_pretrained("google/gemma-2b-it")
base = AutoModelForCausalLM.from_pretrained("google/gemma-2b-it",
                                            quantization_config=bnb,
                                            device_map="auto")
model = PeftModel.from_pretrained(base, "Imrozkhan007/programming-tutor-gemma-2b")
model.eval()

def ask(q):
    prompt = (
        "<start_of_turn>user\n"
        "You are a concise programming tutor. Answer with a short explanation "
        "followed by a minimal, runnable code snippet.\n\n"
        f"{q}\n"
        "<end_of_turn>\n<start_of_turn>model\n"
    )
    out = model.generate(**tok(prompt, return_tensors="pt").to(model.device),
                        max_new_tokens=300, temperature=0.4, do_sample=True,
                        pad_token_id=tok.eos_token_id)
    return tok.decode(out[0], skip_special_tokens=True).split("<start_of_turn>model")[-1].strip()

print(ask("How do I read a JSON file in Python?"))
```

## Training summary

- **Base:** `google/gemma-2b-it`
- **Method:** LoRA via `peft` (rank 16, α 32, dropout 0.05, targets q/k/v/o projections)
- **Quantization:** 4-bit NF4 via `bitsandbytes` for the frozen base
- **Optimizer / schedule:** AdamW, cosine LR with 3% warmup, peak LR `2e-4`
- **Effective batch:** 16 (per-device 2 × grad-accum 8)
- **Epochs:** 2
- **Max sequence length:** 1024
- **Hardware:** Single Colab T4 (16 GB)

Training data was sampled from a public programming-Q&A dataset and reformatted into Gemma's chat-template tokens (`<start_of_turn>user … <end_of_turn>` / `<start_of_turn>model … <end_of_turn>`). See [`data_prep.py`](https://github.com/aaravmehta/programming-tutor-gemma-2b/blob/main/data_prep.py) in the training repo.

## Evaluation

This is a small narrow-scope adapter — there is no MMLU / HumanEval claim. Evaluation is a qualitative side-by-side spot check (`eval.py`) on a held-out set of beginner prompts. The tuned model produces noticeably:

- Shorter answers
- More concrete code snippets
- Fewer "As an AI language model…" disclaimers

than the un-tuned base.

## Limitations & risks

- **Small base model.** Expect occasional API hallucinations, especially for less popular libraries.
- **Single-turn focus.** Multi-turn refinements degrade quickly.
- **English only.**
- **Inherits Gemma's limitations and biases** — no additional safety tuning beyond what `gemma-2b-it` ships with.

## License

The adapter weights are released under MIT. Use of the merged model with the Gemma base weights is governed by [Google's Gemma Terms of Use](https://ai.google.dev/gemma/terms).
