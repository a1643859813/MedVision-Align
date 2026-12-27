#!/usr/bin/env python3
"""Prepare frozen external DocVQA (200) + ChartQA (200) validation subsets for forgetting regression.

Raw images are saved under gitignored `data/external_general_vqa/images/` and NEVER committed to Git.
Only deterministic sample IDs, provenance/license metadata, and SHA-256 freeze checksums are recorded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def _save_pil_image(img_obj: Any, dst: Path) -> None:
    from PIL import Image

    dst.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(img_obj, Image.Image):
        img_obj.convert("RGB").save(dst, format="PNG")
    elif isinstance(img_obj, dict) and img_obj.get("bytes"):
        import io

        Image.open(io.BytesIO(img_obj["bytes"])).convert("RGB").save(dst, format="PNG")
    else:
        raise TypeError(f"Unsupported image object type: {type(img_obj)}")


def main() -> int:
    p = argparse.ArgumentParser(description="Prepare frozen DocVQA + ChartQA external general regression subsets.")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "external_general_vqa")
    p.add_argument("--docvqa-n", type=int, default=200)
    p.add_argument("--chartqa-n", type=int, default=200)
    args = p.parse_args()

    try:
        from datasets import load_dataset
    except ImportError:
        print("[ERROR] `datasets` package is required. Install with: pip install datasets", file=sys.stderr)
        return 1

    root = args.out_dir
    img_root = root / "images"
    splits_dir = root / "splits"
    manifests_dir = root / "manifests"
    for d in (img_root, splits_dir, manifests_dir):
        d.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []

    # 1. DocVQA validation subset
    print(f"[1/2] Loading DocVQA validation subset (n={args.docvqa_n}) ...")
    doc_ds = load_dataset("lmms-lab/DocVQA", "DocVQA", split="validation", streaming=True)
    for idx, row in enumerate(doc_ds):
        if idx >= args.docvqa_n:
            break
        sid = f"docvqa_val_{idx:04d}"
        rel_img = f"images/docvqa/{sid}.png"
        _save_pil_image(row["image"], root / rel_img)
        answers = row.get("answers") or []
        if isinstance(answers, str):
            answers = [answers]
        records.append({
            "sample_id": sid,
            "benchmark": "docvqa",
            "source_id": str(row.get("questionId", idx)),
            "source_repo": "lmms-lab/DocVQA",
            "license": "DocVQA Research / Task-Specific (non-redistributable)",
            "question": str(row["question"]),
            "answers": [str(a) for a in answers],
            "image_path": rel_img,
        })

    # 2. ChartQA test subset
    print(f"[2/2] Loading ChartQA test subset (n={args.chartqa_n}) ...")
    chart_ds = load_dataset("HuggingFaceM4/ChartQA", split="test", streaming=True)
    for idx, row in enumerate(chart_ds):
        if idx >= args.chartqa_n:
            break
        sid = f"chartqa_test_{idx:04d}"
        rel_img = f"images/chartqa/{sid}.png"
        _save_pil_image(row["image"], root / rel_img)
        label = row.get("label")
        answers = label if isinstance(label, list) else ([str(label)] if label is not None else [])
        records.append({
            "sample_id": sid,
            "benchmark": "chartqa",
            "source_id": str(idx),
            "source_repo": "HuggingFaceM4/ChartQA",
            "license": "GPL-3.0 / ChartQA Research (non-redistributable)",
            "question": str(row["query"]),
            "answers": [str(a) for a in answers],
            "image_path": rel_img,
        })

    out_jsonl = splits_dir / "external_general_vqa.jsonl"
    out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    manifest = {
        "total": len(records),
        "docvqa_count": sum(1 for r in records if r["benchmark"] == "docvqa"),
        "chartqa_count": sum(1 for r in records if r["benchmark"] == "chartqa"),
        "jsonl_sha256": hashlib.sha256(out_jsonl.read_bytes()).hexdigest(),
    }
    (manifests_dir / "external_vqa_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Prepared {len(records)} external general VQA cases -> {out_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
