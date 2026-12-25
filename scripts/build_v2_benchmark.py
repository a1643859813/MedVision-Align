#!/usr/bin/env python3
"""Build the shortcut-free v2 Frozen Benchmark & Group E balanced training dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from medvision_align.data.v2_benchmark import build_v2_benchmark  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="Build MedVision-Align v2 frozen benchmark and Group E training set.")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "v2_frozen_benchmark")
    p.add_argument("--base-samples", type=int, default=2400)
    p.add_argument("--seed", type=int, default=202601)
    p.add_argument("--dedup-backbone", choices=["dinov2_vits14", "clip_vitb32", "hog_fallback"], default="hog_fallback")
    args = p.parse_args()

    summary = build_v2_benchmark(
        args.out_dir,
        base_samples=args.base_samples,
        seed=args.seed,
        dedup_backbone=args.dedup_backbone,
    )
    print(json.dumps(summary["split_counts"], ensure_ascii=False, indent=2))
    print(f"[OK] Built v2 benchmark -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
