from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

import sys

PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))

from rafe.project_paths import EXTRACT_DIR, MDA_RAW_DIR


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Upload MDA_Raw and Extract folders to a Hugging Face dataset repo.")
    parser.add_argument("--repo-id", default=os.getenv("RAFE_HF_DATASET_REPO_ID", "Vandy-NLPasset-26-G1/RAFE_Dataset"))
    parser.add_argument("--mda-root", default=str(MDA_RAW_DIR))
    parser.add_argument("--extract-root", default=str(EXTRACT_DIR))
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--token", default=os.getenv("HF_TOKEN"))
    parser.add_argument("--mda-path-in-repo", default="MDA_Raw")
    parser.add_argument("--extract-path-in-repo", default="Extract")
    parser.add_argument("--commit-message", default="Upload RAFE raw MDA and Extract snapshot")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not args.token:
        raise ValueError("HF token is required. Set HF_TOKEN or pass --token.")

    api = HfApi(token=args.token)
    api.create_repo(repo_id=args.repo_id, repo_type="dataset", private=args.private, exist_ok=True)

    mda_root = Path(args.mda_root)
    extract_root = Path(args.extract_root)
    if not mda_root.exists():
        raise FileNotFoundError(f"MDA root does not exist: {mda_root}")
    if not extract_root.exists():
        raise FileNotFoundError(f"Extract root does not exist: {extract_root}")

    api.upload_folder(
        repo_id=args.repo_id,
        repo_type="dataset",
        folder_path=str(mda_root),
        path_in_repo=args.mda_path_in_repo,
        commit_message=args.commit_message,
    )
    api.upload_folder(
        repo_id=args.repo_id,
        repo_type="dataset",
        folder_path=str(extract_root),
        path_in_repo=args.extract_path_in_repo,
        commit_message=args.commit_message,
    )
    print(f"Uploaded {mda_root} -> {args.repo_id}/{args.mda_path_in_repo}")
    print(f"Uploaded {extract_root} -> {args.repo_id}/{args.extract_path_in_repo}")


if __name__ == "__main__":
    main()

