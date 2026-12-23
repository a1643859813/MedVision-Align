#!/usr/bin/env python3
"""Build the Paired Same-Prompt / Opposite-Label Counterfactual Conflict Test Set."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from medvision_align.data.counterfactual_pairs import materialize_counterfactual_set  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="Build paired counterfactual conflict evaluation set.")
    p.add_argument("--pairs", type=int, default=60)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "audit_counterfactual_pairs")
    args = p.parse_args()

    meta = materialize_counterfactual_set(args.out_dir, num_pairs=args.pairs, seed=args.seed)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
