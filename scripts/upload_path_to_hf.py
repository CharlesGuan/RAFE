from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Upload a local folder to a Hugging Face repo.")
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--repo-type", choices=["model", "dataset", "space"], default="model")
    parser.add_argument("--local-path", required=True)
    parser.add_argument("--path-in-repo", default="")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--token", default=os.getenv("HF_TOKEN"))
    parser.add_argument("--commit-message", default="Upload artifact from public RAFE repo")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not args.token:
        raise ValueError("HF token is required. Set HF_TOKEN or pass --token.")

    local_path = Path(args.local_path)
    if not local_path.exists():
        raise FileNotFoundError(f"Local path does not exist: {local_path}")

    api = HfApi(token=args.token)
    api.create_repo(repo_id=args.repo_id, repo_type=args.repo_type, private=args.private, exist_ok=True)
    api.upload_folder(
        repo_id=args.repo_id,
        repo_type=args.repo_type,
        folder_path=str(local_path),
        path_in_repo=args.path_in_repo or None,
        commit_message=args.commit_message,
    )
    print(f"Uploaded {local_path} -> {args.repo_type}:{args.repo_id}/{args.path_in_repo}")


if __name__ == "__main__":
    main()

