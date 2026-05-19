"""Push a trained LoRA adapter to the Hugging Face Hub.

Usage:
    python scripts/upload_to_hub.py \\
        --adapter out/adapter \\
        --repo-id YOUR_USER/programming-tutor-gemma-2b
"""
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi, create_repo


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True, help="Local path to the saved adapter directory.")
    p.add_argument("--repo-id", required=True, help="HF Hub repo id, e.g. user/repo.")
    p.add_argument("--private", action="store_true")
    p.add_argument("--commit-message", default="upload programming-tutor adapter")
    args = p.parse_args()

    folder = Path(args.adapter)
    if not folder.is_dir():
        raise SystemExit(f"Adapter folder not found: {folder}")

    create_repo(args.repo_id, exist_ok=True, private=args.private)

    api = HfApi()
    api.upload_folder(
        folder_path=str(folder),
        repo_id=args.repo_id,
        commit_message=args.commit_message,
    )

    # Also publish the model card if it exists at the repo root.
    card = Path("model_card.md")
    if card.exists():
        api.upload_file(
            path_or_fileobj=str(card),
            path_in_repo="README.md",
            repo_id=args.repo_id,
            commit_message="update model card",
        )

    print(f"✓ pushed {folder} → https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
