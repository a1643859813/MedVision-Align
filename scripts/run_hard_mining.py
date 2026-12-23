#!/usr/bin/env python3
"""Phase 5 CLI: Hard-example mining strictly on Dev split + Round-2 train synthesis."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from medvision_align.mining.hard_example_miner import (  # noqa: E402
    assert_not_frozen_test,
    classify_dev_badcases,
    format_badcase_markdown,
    synthesize_round2_sft_dataset,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    p = argparse.ArgumentParser(description="Run Dev-only hard-example mining and synthesize Round-2 remediation data.")
    p.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "full_3600")
    p.add_argument("--dev-preds", type=Path, required=True, help="JSONL predictions on splits/dev.jsonl ONLY.")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "hard_mining")
    p.add_argument("--upsample-factor", type=int, default=2)
    args = p.parse_args()

    assert_not_frozen_test("dev", args.dev_preds)
    dev_records = _load_jsonl(args.data_dir / "splits" / "dev.jsonl")
    pred_by_id = {item["sample_id"]: item for item in _load_jsonl(args.dev_preds)}

    report = classify_dev_badcases(dev_records, pred_by_id)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "badcase_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out_dir / "badcase_report.md").write_text(format_badcase_markdown(report), encoding="utf-8")

    r2_meta = synthesize_round2_sft_dataset(
        args.data_dir / "sft" / "train_ms_swift.jsonl",
        dev_records,
        report,
        args.data_dir / "sft" / "train_round2_remediation.jsonl",
        upsample_factor=args.upsample_factor,
    )
    (args.out_dir / "round2_synthesis.json").write_text(json.dumps(r2_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(format_badcase_markdown(report))
    print(f"[OK] Round-2 SFT dataset written: {r2_meta['out_sft_path']} ({r2_meta['round2_total_count']} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
