from __future__ import annotations

import subprocess
import sys
from pathlib import Path


PROJ_ROOT = Path(__file__).resolve().parents[1]

COMMAND_MAP = {
    "download-filings": "download_sec_filings.py",
    "extract-subfactors": "extract_subfactors.py",
    "predict-sentiment": "predict_sentiment.py",
    "train-sft": "train_sft.py",
    "train-dpo": "train_dpo.py",
    "train-grpo": "train_grpo.py",
    "train-online-dpo": "train_online_dpo.py",
    "build-sft-dataset": "build_sft_dataset.py",
    "build-dpo-dataset": "build_dpo_dataset.py",
    "annotate": "annotation_app.py",
}


def main() -> int:
    argv = sys.argv[1:]
    if not argv or argv[0] in {"-h", "--help"}:
        commands = "\n".join(f"  {name}" for name in sorted(COMMAND_MAP))
        print("RAFE command line\n")
        print("Available commands:")
        print(commands)
        print("\nRun `rafe <command> --help` for command-specific flags.")
        return 0

    command = argv[0]
    script_name = COMMAND_MAP.get(command)
    if script_name is None:
        print(f"Unknown command: {command}", file=sys.stderr)
        print("Run `rafe --help` to see available commands.", file=sys.stderr)
        return 2

    script_path = PROJ_ROOT / "scripts" / script_name
    completed = subprocess.run([sys.executable, str(script_path), *argv[1:]], cwd=str(PROJ_ROOT))
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
