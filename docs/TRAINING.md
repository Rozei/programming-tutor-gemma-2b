# Training notes

A few decisions worth writing down before they evaporate.

## Why Gemma-2B-IT and not 7B?

The whole project has to fit in a free Colab T4. 7B in 4-bit only just fits in VRAM and trains painfully slowly with grad-checkpointing on; 2B fits comfortably with batch 2 × grad-accum 8 and finishes 2 epochs over a 5K-row dataset in ~30 minutes. For a *narrow* tutor where the goal is response shape (concise, code-first), the smaller base is plenty.

`gemma-2b-it` (instruction-tuned) is the right starting point over `gemma-2b` (base) because we're nudging an already-well-formatted assistant rather than teaching one to follow instructions from scratch.

## Why LoRA and not full fine-tuning?

- Trainable parameters drop from 2B → ~5M.
- VRAM budget for optimizer state collapses; AdamW on full params would not fit.
- Adapters are tiny on disk, easy to publish, easy to swap.

QLoRA (4-bit base + LoRA on top) is the dominant pattern for a reason — it's basically free quality on consumer hardware.

## Hyperparameters

| | Value | Rationale |
| --- | --- | --- |
| LoRA `r` | 16 | Sweet spot for 2B; 8 underfits, 32 wastes VRAM with negligible gain at this dataset size. |
| LoRA `α` | 32 | The customary `α = 2r`. |
| LoRA dropout | 0.05 | Light regularization; the dataset is small so we don't want to over-do it. |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj` | Attention only. Adding the MLPs (`gate_proj`, `up_proj`, `down_proj`) gains a touch of quality but pushes VRAM right against the T4 limit. |
| Peak LR | 2e-4 | Standard for LoRA over a quantized base. 3e-4 was unstable; 1e-4 underfit at 2 epochs. |
| Schedule | Cosine, 3% warmup | Default that works. |
| Effective batch | 16 | per-device 2 × grad-accum 8. T4 won't take more without OOM-ing on the longer sequences. |
| Epochs | 2 | Loss flattens by mid-epoch 2; epoch 3 starts to memorize. |
| Max seq len | 1024 | Most rows are well under 512; cap at 1024 to catch the long-tail snippets without paying too much in VRAM. |

## What didn't work

- **Full SFT on the MLP projections** — barely improved eval quality and took 1.6× longer per step.
- **3 epochs** — eval responses started repeating exact phrasings from the training set; clearly overfitting at this dataset size.
- **`bf16=True` on T4** — T4 doesn't support BF16 natively. FP16 is the right choice on this hardware.
- **`load_in_8bit=True`** — works but uses ~1.7× the VRAM of 4-bit NF4 with no measurable quality gain on a model this small.

## What I'd do next if I had more compute

- Add a **multi-turn instruction set** so the adapter handles follow-up questions ("now make it use async").
- Train an **eval set with ground-truth runnable snippets** and score with `pytest`-style harness rather than human eyeballing.
- Try **DPO** with thumbs-up/thumbs-down on the existing model's outputs — closer to the actual tutor experience than SFT alone.

## Reproducing

The training was deterministic-ish:

```bash
python data_prep.py --out data/train.jsonl --max-rows 5000 --seed 42
python train.py --base-model google/gemma-2b-it \
                --train-file data/train.jsonl \
                --output-dir out/adapter \
                --epochs 2 --learning-rate 2e-4 --seed 42
```

Run-to-run variance on the eval prompts is small but non-zero, mostly because of cuDNN non-determinism in the matmul kernels.
