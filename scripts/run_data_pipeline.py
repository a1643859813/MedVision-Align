#!/usr/bin/env python3
"""End-to-end MedVision-Align data governance & leak-free split pipeline CLI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from medvision_align.data.dedup import run_content_aware_dedup  # noqa: E402
from medvision_align.data.public_adapters import load_dataset_registry  # noqa: E402
from medvision_align.data.schema_validator import validate_dataset  # noqa: E402
from medvision_align.data.splitter import assign_group_first_splits, materialize_splits  # noqa: E402
from medvision_align.data.synth_templates import generate_pilot_records, render_document  # noqa: E402
from medvision_align.eval.leakage_audit import audit_dataset_splits, format_audit_markdown  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run MedVision-Align data governance & strict isolation pipeline.")
    p.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "data_pipeline.yaml")
    p.add_argument("--samples", type=int, default=500, help="Total raw synthetic samples to generate (pilot default: 500).")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "pilot_500")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--backbone", type=str, default=None, choices=["dinov2_vits14", "clip_vitb32", "hog_fallback"])
    p.add_argument("--allow-hf-download", action="store_true", help="Allow downloading DINOv2/CLIP weights from HuggingFace if not cached.")
    return p.parse_args()


def _render_funnel_md(summary: dict[str, Any]) -> str:
    dedup = summary["dedup"]
    val = summary["schema_validation"]
    splits = summary["splits"]["split_counts"]
    audit = summary["leakage_audit"]
    lines = [
        "# MedVision-Align Data Governance Funnel Report",
        "",
        f"- **Output Directory**: `{summary['out_dir']}`",
        f"- **Seed**: `{summary['seed']}`",
        f"- **Visual Dedup Backbone Requested**: `{dedup['backbone_requested']}`",
        f"- **Visual Dedup Backbone Used**: `{dedup['backbone_used']}`",
    ]
    if dedup.get("fallback_reason"):
        lines.append(f"- **Backbone Fallback Note**: `{dedup['fallback_reason']}`")
    lines += [
        "",
        "## Stage Funnel",
        "",
        "| Stage | Count / Result | Notes |",
        "|---|---:|---|",
        f"| 1. Raw Generated Records | {summary['raw_generated']} | 12 templates, disjoint ID/OOD fonts & entities |",
        f"| 2. Schema + Provenance Valid | {val['valid']} / {val['total']} ({val['pass_rate']*100:.1f}%) | Draft 2020-12 JSON Schema |",
        f"| 3. Exact Binary Duplicates Dropped | {dedup['exact_binary_duplicates']} | Same SHA-256 + content match |",
        f"| 4. True Near-Duplicates Dropped | {dedup['true_near_duplicates_dropped']} | pHash/FAISS similar + content match |",
        f"| 5. Same-Template Diff-Content Preserved | {dedup['same_template_diff_content_records']} records ({dedup['same_template_diff_content_pairs']} pairs) | Visually similar layout, different clinical values -> KEPT |",
        f"| 6. Post-Dedup Kept Records | {dedup['kept_records']} | Grouped by `dup_cluster_id` BEFORE split & augment |",
        f"| 7. Leakage Audit Gate | {'PASS (0 leaks)' if audit['passed'] else 'FAIL'} | 6 hard checks across Train/Dev vs 6 Frozen Tests |",
        "",
        "## Split Distribution",
        "",
        "| Split | Samples | Role |",
        "|---|---:|---|",
    ]
    roles = {
        "train": "Training (post-split mild + hard-reject augmentations)",
        "dev": "Validation & Hard-Example Mining (NEVER touches frozen test)",
        "id_test": "Frozen Test 1: In-Distribution unseen samples",
        "ood_template": "Frozen Test 2: Unseen layouts & OOD fonts",
        "ood_entity": "Frozen Test 3: Unseen clinical indicators & drugs",
        "robustness": "Frozen Test 4: Blur / glare / occlusion / rotation rejection",
        "cross_modal_conflict": "Frozen Test 5: Text-image clinical contradiction",
        "general_vqa": "Frozen Test 6: General doc/chart regression control",
    }
    for s, c in splits.items():
        lines.append(f"| `{s}` | {c} | {roles.get(s, '')} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    cfg: dict[str, Any] = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))
    dedup_cfg = cfg.get("dedup", {})
    backbone = args.backbone or str(dedup_cfg.get("backbone", "dinov2_vits14"))

    # 1. Validate provenance & license registry
    registry = load_dataset_registry()

    # 2. Generate clean synthetic records + clean rendered PIL images (BEFORE any augmentation)
    records = generate_pilot_records(total_samples=args.samples, seed=seed)
    val_report = validate_dataset(records)
    if val_report["invalid"] > 0:
        print(f"[ERROR] Schema validation failed on {val_report['invalid']} records!", file=sys.stderr)
        return 1

    clean_images = [render_document(r["template_id"], r["render_spec"], font_path=r.get("font_path")) for r in records]
    clean_images_by_id = {r["sample_id"]: img for r, img in zip(records, clean_images)}

    # 3. Content-aware visual near-duplicate detection (pHash + DINOv2/CLIP + FAISS)
    dedup_stats = run_content_aware_dedup(
        records,
        clean_images,
        backbone=backbone,
        model_id=str(dedup_cfg.get("model_id", "facebook/dinov2-small")),
        clip_model_id=str(dedup_cfg.get("clip_model_id", "openai/clip-vit-base-patch32")),
        phash_hamming_threshold=int(dedup_cfg.get("phash_hamming_threshold", 6)),
        faiss_cosine_threshold=float(dedup_cfg.get("faiss_cosine_threshold", 0.96)),
        content_similarity_threshold=float(dedup_cfg.get("content_similarity_threshold", 0.85)),
        require_content_match_for_dedup=bool(dedup_cfg.get("require_content_match_for_dedup", True)),
        local_files_only=not args.allow_hf_download,
    )

    # 4. Strict group-first Train / Dev / 6x Frozen Test splitting (BEFORE augmentation)
    split_buckets = assign_group_first_splits(records, seed=seed)

    # 5. Post-split augmentation, PNG export, JSONL + ms-swift SFT export, and freeze checksums
    mat_summary = materialize_splits(
        split_buckets,
        clean_images_by_id,
        args.out_dir,
        seed=seed,
        quality_cfg=cfg.get("quality", {}),
    )

    # 6. Run hard leakage audit gate
    audit_report = audit_dataset_splits(
        args.out_dir,
        phash_hamming_threshold=int(dedup_cfg.get("phash_hamming_threshold", 6)),
        content_similarity_threshold=float(dedup_cfg.get("content_similarity_threshold", 0.85)),
    )

    manifests_dir = args.out_dir / "manifests"
    summary = {
        "out_dir": str(args.out_dir),
        "seed": seed,
        "registered_datasets": sorted(registry.keys()),
        "raw_generated": len(records),
        "schema_validation": val_report,
        "dedup": dedup_stats,
        "splits": mat_summary,
        "leakage_audit": audit_report,
    }
    (manifests_dir / "pipeline_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (manifests_dir / "data_funnel_report.md").write_text(_render_funnel_md(summary), encoding="utf-8")
    (manifests_dir / "leakage_audit_report.md").write_text(format_audit_markdown(audit_report), encoding="utf-8")

    print(f"[OK] Generated {len(records)} samples -> {args.out_dir}")
    print(f"     Dedup backbone used: {dedup_stats['backbone_used']}")
    print(f"     True dups dropped: {dedup_stats['exact_binary_duplicates'] + dedup_stats['true_near_duplicates_dropped']}, "
          f"same_template_diff_content preserved: {dedup_stats['same_template_diff_content_records']}")
    print(f"     Splits: {mat_summary['split_counts']}")
    print(f"     Leakage Audit Gate: {'PASS' if audit_report['passed'] else 'FAIL'}")
    return 0 if audit_report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
