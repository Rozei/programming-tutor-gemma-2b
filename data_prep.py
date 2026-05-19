"""Build the training dataset for the programming-tutor fine-tune.

Loads a programming-Q&A dataset from the Hub (the script defaults to
`iamtarun/python_code_instructions_18k_alpaca`, which is small enough to fit
in memory on a T4 host), converts each row into the Gemma chat format, and
writes a JSONL file that `train.py` consumes.

Each output row looks like:

    {"text": "<start_of_turn>user\\n<instruction>...<end_of_turn>\\n<start_of_turn>model\\n<answer>...<end_of_turn>"}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset


SYSTEM_HINT = (
    "You are a concise programming tutor. Answer with a short explanation "
    "followed by a minimal, runnable code snippet. Avoid disclaimers."
)


def format_example(instruction: str, response: str) -> str:
    """Wrap (instruction, response) in Gemma's chat-template tokens."""
    user = f"{SYSTEM_HINT}\n\n{instruction.strip()}"
    return (
        "<start_of_turn>user\n"
        f"{user}\n"
        "<end_of_turn>\n"
        "<start_of_turn>model\n"
        f"{response.strip()}\n"
        "<end_of_turn>"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="iamtarun/python_code_instructions_18k_alpaca")
    parser.add_argument("--split", default="train")
    parser.add_argument("--out", default="data/train.jsonl")
    parser.add_argument("--max-rows", type=int, default=5000,
                        help="Cap the dataset size; smaller is faster and usually enough for a small adapter.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ds = load_dataset(args.source, split=args.split)
    ds = ds.shuffle(seed=args.seed).select(range(min(args.max_rows, len(ds))))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with out_path.open("w") as f:
        for row in ds:
            instruction = (row.get("instruction") or "").strip()
            response = (row.get("output") or row.get("response") or "").strip()
            if not instruction or not response:
                continue
            text = format_example(instruction, response)
            f.write(json.dumps({"text": text}) + "\n")
            written += 1

    print(f"Wrote {written} examples to {out_path}")


if __name__ == "__main__":
    main()
