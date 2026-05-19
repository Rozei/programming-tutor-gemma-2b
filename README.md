# programming-tutor-gemma-2b

Fine-tunes Google's [`gemma-2b-it`](https://huggingface.co/google/gemma-2b-it) into a small **programming-tutor assistant** using parameter-efficient fine-tuning (LoRA) with 4-bit quantization. The trained adapter is published at:

> **🤗 [huggingface.co/Imrozkhan007/programming-tutor-gemma-2b](https://huggingface.co/Imrozkhan007/programming-tutor-gemma-2b)**

The goal is intentionally narrow: take a small base model that runs comfortably on a free Colab T4, and teach it to give **short, code-focused answers to beginner programming questions** — concise explanation + a runnable snippet, no long preambles.

## Repository contents

| File | Purpose |
| --- | --- |
| `data_prep.py` | Loads a programming Q&A dataset and converts it into chat-formatted training examples. |
| `train.py` | LoRA SFT training loop on top of `gemma-2b-it` using `peft` + `trl.SFTTrainer`. |
| `inference.py` | Loads the base model + LoRA adapter and runs an interactive prompt. |
| `eval.py` | Generates side-by-side completions from the base model and the tuned model on a small held-out prompt set. |
| `scripts/upload_to_hub.py` | Pushes the merged adapter (or just the adapter weights) to the Hugging Face Hub. |
| `model_card.md` | Source for the model card published with the model. |
| `docs/TRAINING.md` | Notes on hyperparameters, why each was chosen, and what didn't work. |

## Hardware target

- **Single GPU**, 16 GB VRAM. Tested on a Colab T4. Should also fit on consumer-grade RTX 3060 / 4060.
- 4-bit quantization (`bitsandbytes`) on the base model + LoRA adapters keeps the trainable parameter count ≪ 1% of the full model.

## Quick start (local)

```bash
# 1. Setup
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Authenticate (so we can pull google/gemma-2b-it which is gated)
huggingface-cli login

# 3. Data
python data_prep.py --out data/train.jsonl

# 4. Train (writes a LoRA adapter to ./out/adapter)
python train.py \
    --base-model google/gemma-2b-it \
    --train-file data/train.jsonl \
    --output-dir out/adapter \
    --epochs 2 \
    --learning-rate 2e-4

# 5. Try it
python inference.py --adapter out/adapter

# 6. Publish
python scripts/upload_to_hub.py \
    --adapter out/adapter \
    --repo-id YOUR_USER/programming-tutor-gemma-2b
```

## Quick start (Colab)

The training script is small enough to run from a notebook. Copy `train.py` and `data_prep.py` into a Colab session, set runtime to T4 GPU, and:

```python
!pip install -q -r requirements.txt
!python data_prep.py --out data/train.jsonl
!python train.py --base-model google/gemma-2b-it --train-file data/train.jsonl --output-dir /content/out/adapter --epochs 2
```

A T4 finishes 2 epochs over a 5K-row dataset in roughly 25–35 minutes.

## Evaluation

This is a small, narrow tutor — there's no MMLU / HumanEval claim. Evaluation is a qualitative spot-check (`eval.py`): for each prompt in `eval_prompts.txt`, the script generates one completion from the base model and one from the tuned model and writes them side-by-side to `eval_output.md` for human review.

What we look for:

- **Shorter, more code-focused answers.** The base model tends to over-explain.
- **Fewer disclaimers** ("As an AI language model…").
- **Working snippets** for common beginner patterns (loops, list comprehensions, basic recursion, etc.).

What this **doesn't** test:

- Generation accuracy on advanced topics (concurrency, systems programming).
- Hallucination on out-of-distribution languages.

## Limitations

- **Small base model.** Gemma-2B is fast and cheap but undeniably limited; the tuned model can still hallucinate APIs, especially for less popular libraries.
- **Single-turn focus.** The training data is Q→A pairs; multi-turn dialogue follow-ups will degrade.
- **English only.**

## License

Code: MIT. The Gemma base model is governed by [Google's Gemma Terms of Use](https://ai.google.dev/gemma/terms) — adapters merged with Gemma weights inherit those terms.
