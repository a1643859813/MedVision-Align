#!/usr/bin/env python3
"""Phase 6 CLI: 6-dimension evaluation with dual-track VLM-native vs Guard attribution."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from medvision_align.data.splitter import FROZEN_TEST_SPLITS  # noqa: E402
from medvision_align.eval.metrics import evaluate_dual_track  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    p = argparse.ArgumentParser(description="Evaluate predictions across all 6 frozen test splits (VLM-native vs VLM+Guard).")
    p.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "full_3600")
    p.add_argument("--pred-file", type=Path, default=None, help="JSONL file with {sample_id, prediction, latency_ms}.")
    p.add_argument("--mode", choices=["predictions", "mock_oracle"], default="predictions")
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    pred_by_id: dict[str, dict[str, Any]] = {}
    if args.mode == "predictions":
        if not args.pred_file or not args.pred_file.is_file():
            print("[ERROR] --pred-file is required in predictions mode.", file=sys.stderr)
            return 1
        for item in _load_jsonl(args.pred_file):
            pred_by_id[item["sample_id"]] = item

    results: dict[str, Any] = {"data_dir": str(args.data_dir), "mode": args.mode, "splits": {}}
    for split in FROZEN_TEST_SPLITS:
        gold = _load_jsonl(args.data_dir / "splits" / f"{split}.jsonl")
        if args.mode == "mock_oracle":
            local_preds = {r["sample_id"]: {"prediction": r["target"], "latency_ms": 1.0} for r in gold}
        else:
            local_preds = pred_by_id
        results["splits"][split] = evaluate_dual_track(gold, local_preds)

    print(json.dumps(results, ensure_ascii=False, indent=2))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
