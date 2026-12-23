#!/usr/bin/env python3
"""Standalone CLI to run the MedVision-Align hard zero-leakage audit gate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from medvision_align.eval.leakage_audit import audit_dataset_splits, format_audit_markdown  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="Verify zero data leakage across Train, Dev, and 6 frozen Test sets.")
    p.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "pilot_500")
    p.add_argument("--phash-threshold", type=int, default=6)
    p.add_argument("--content-threshold", type=float, default=0.85)
    p.add_argument("--json-out", type=Path, default=None)
    args = p.parse_args()

    report = audit_dataset_splits(
        args.data_dir,
        phash_hamming_threshold=args.phash_threshold,
        content_similarity_threshold=args.content_threshold,
    )
    print(format_audit_markdown(report))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
