#!/usr/bin/env python3
"""Phase 4 Qwen2.5-VL-7B QLoRA training launcher (supports safe --dry-run on CPU laptops)."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from medvision_align.train.experiment_logger import (  # noqa: E402
    build_swift_sft_command,
    load_experiment_matrix,
    write_experiment_manifest,
)


def main() -> int:
    p = argparse.ArgumentParser(description="Launch or dry-run a MedVision-Align QLoRA experiment.")
    p.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "train" / "exp_matrix.yaml")
    p.add_argument("--exp", type=str, required=True, help="Experiment key from exp_matrix.yaml (e.g., C_qlora_r8, D_qlora_r16).")
    p.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "full_3600")
    p.add_argument("--model-path", type=str, default=None, help="Override local model path on lab GPU server.")
    p.add_argument("--dry-run", action="store_true", help="Validate paths, emit manifest, and print command without launching GPU training.")
    args = p.parse_args()

    matrix = load_experiment_matrix(args.config)
    cmd = build_swift_sft_command(matrix, args.exp, model_path=args.model_path, data_dir=args.data_dir)
    manifest_out = REPO_ROOT / "outputs" / args.exp / "run_manifest.json"
    write_experiment_manifest(
        manifest_out,
        exp_name=args.exp,
        matrix=matrix,
        cmd=cmd,
        data_dir=args.data_dir,
        status="DryRun_Pending" if args.dry_run else "Started",
    )

    print(f"[MedVision-Align] Experiment: {args.exp}")
    print(f"[MedVision-Align] Manifest:   {manifest_out}")
    print("[MedVision-Align] Command:")
    print("  " + " ".join(shlex.quote(c) for c in cmd))

    if args.dry_run:
        print("[DRY-RUN] Verified config & manifest; GPU training NOT started.")
        return 0

    proc = subprocess.run(cmd, check=False)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
