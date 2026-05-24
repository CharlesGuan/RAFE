from __future__ import annotations

import subprocess
import sys
from pathlib import Path


PROJ_ROOT = Path(__file__).resolve().parents[1]

COMMAND_MAP = {
    "download-filings": "download_sec_filings.py",
    "extract-subfactors": "extract_subfactors.py",
    "predict-sentiment": "predict_sentiment.py",
    "performance-factor": "performance_metrics.py",
    "performance-filing": "performance_metrics.py",
    "train-sft": "train_sft.py",
    "train-dpo": "train_dpo.py",
    "train-grpo": "train_grpo.py",
    "train-online-dpo": "train_online_dpo.py",
    "build-sft-dataset": "build_sft_dataset.py",
    "build-dpo-dataset": "build_dpo_dataset.py",
    "annotate": "annotation_app.py",
}

TRAIN_STAGE_MAP = {
    "sft": "train_sft.py",
    "dpo": "train_dpo.py",
    "grpo": "train_grpo.py",
    "online-dpo": "train_online_dpo.py",
    "online_dpo": "train_online_dpo.py",
}


def _print_top_level_help() -> int:
    commands = "\n".join(f"  {name}" for name in sorted({*COMMAND_MAP.keys(), "performance", "train"}))
    print("RAFE command line\n")
    print("Available commands:")
    print(commands)
    print("\nRun `rafe <command> --help` for command-specific flags.")
    return 0


def _print_train_help() -> int:
    print("RAFE train\n")
    print("Usage:")
    print("  rafe train --stage sft [args...]")
    print("  rafe train --stage dpo [args...]")
    print("  rafe train --stage grpo [args...]")
    print("  rafe train --stage online-dpo [args...]")
    print("\nThis command forwards remaining flags to the stage-specific training script.")
    return 0


def _print_performance_help() -> int:
    print("RAFE performance\n")
    print("Usage:")
    print("  rafe performance factor [args...]")
    print("  rafe performance filing [args...]")
    print("\nThis command forwards remaining flags to `scripts/performance_metrics.py`.")
    return 0


def _extract_stage(argv: list[str]) -> tuple[str | None, list[str]]:
    remaining: list[str] = []
    stage: str | None = None
    i = 0
    while i < len(argv):
        token = argv[i]
        if token == "--stage":
            if i + 1 >= len(argv):
                return None, remaining
            stage = argv[i + 1]
            i += 2
            continue
        if token.startswith("--stage="):
            stage = token.split("=", 1)[1]
            i += 1
            continue
        remaining.append(token)
        i += 1
    return stage, remaining


def _run_script(script_name: str, argv: list[str]) -> int:
    script_path = PROJ_ROOT / "scripts" / script_name
    completed = subprocess.run([sys.executable, str(script_path), *argv], cwd=str(PROJ_ROOT))
    return completed.returncode


def main() -> int:
    argv = sys.argv[1:]
    if not argv or argv[0] in {"-h", "--help"}:
        return _print_top_level_help()

    command = argv[0]
    if command == "performance":
        perf_argv = argv[1:]
        if not perf_argv or perf_argv == ["-h"] or perf_argv == ["--help"]:
            return _print_performance_help()
        kind = perf_argv[0].strip().lower()
        if kind not in {"factor", "filing"}:
            print("`rafe performance` requires `factor` or `filing`.", file=sys.stderr)
            return 2
        return _run_script("performance_metrics.py", [kind, *perf_argv[1:]])
    if command == "train":
        train_argv = argv[1:]
        if not train_argv or train_argv == ["-h"] or train_argv == ["--help"]:
            return _print_train_help()
        stage, remaining = _extract_stage(train_argv)
        script_name = TRAIN_STAGE_MAP.get((stage or "").strip().lower())
        if script_name is None:
            if any(token in {"-h", "--help"} for token in train_argv):
                return _print_train_help()
            print("`rafe train` requires `--stage` with one of: sft, dpo, grpo, online-dpo", file=sys.stderr)
            return 2
        return _run_script(script_name, remaining)

    script_name = COMMAND_MAP.get(command)
    if script_name is None:
        print(f"Unknown command: {command}", file=sys.stderr)
        print("Run `rafe --help` to see available commands.", file=sys.stderr)
        return 2

    if command == "performance-factor":
        return _run_script(script_name, ["factor", *argv[1:]])
    if command == "performance-filing":
        return _run_script(script_name, ["filing", *argv[1:]])
    return _run_script(script_name, argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
