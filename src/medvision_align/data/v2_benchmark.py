"""Independent v2 Frozen Benchmark & Group E Balanced Training Dataset Builder.

Preserves ALL historical Run-1/Run-2 datasets and reports untouched.
Creates a brand-new, strictly isolated directory (default: ``data/v2_frozen_benchmark``) with:
- Unified ``SYSTEM_PROMPT_SCHEMA_EXPLICIT_V2`` across SFT & inference so Base, D, and E are compared fairly.
- Group E balanced training data:
  - Core ID medical tasks (now including compact ``lab_compact_inline`` & ``lab_mobile_card`` layouts)
  - Balanced bidirectional counterfactual training pairs (both pos & neg for every conflict prompt!)
  - Balanced 2x2 quality-decoupling training samples (degraded+neutral, clear+misleading, etc.)
- Strictly disjoint frozen v2 test sets (with SHA-256 checksums):
  - ``id_test``, ``ood_template``, ``ood_entity``, ``general_vqa``
  - ``cf_same_prompt_diff_image`` (60 shortcut-free pairs = 120 samples)
  - ``cf_same_image_diff_prompt`` (60 identical-PNG pairs = 120 samples)
  - ``quality_decoupling`` (40 x 4 quadrants = 160 samples)
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from medvision_align.data.augmentations import MILD_AUGMENTATIONS, apply_augmentation
from medvision_align.data.counterfactual_pairs import (
    build_counterfactual_pairs,
    build_quality_decoupling_samples,
    build_same_image_diff_prompt_pairs,
)
from medvision_align.data.dedup import compute_image_sha256, compute_phash, run_content_aware_dedup
from medvision_align.data.quality_metrics import compute_quality_metrics
from medvision_align.data.schema_validator import validate_dataset
from medvision_align.data.splitter import SYSTEM_PROMPT_V1, assign_group_first_splits
from medvision_align.data.synth_templates import generate_pilot_records, render_document

SYSTEM_PROMPT_SCHEMA_EXPLICIT_V2 = (
    SYSTEM_PROMPT_V1
    + "\n严格 JSON Schema 要求（禁止输出额外字段，缺失对象填 null，缺失数组填 []）：\n"
    + '{"image_type": "lab_report|medication_box|device_reading|general_doc|unknown", '
    + '"quality": "clear|blurry|occluded|unreadable", "confidence": 0.0~1.0, "summary": "string", '
    + '"lab_items": [{"name": "str", "value": number|null, "raw_value": "str", "unit": "str", "reference_range": "str", "flag": "normal|high|low|critical|unknown"}], '
    + '"medication": {"name": "str", "generic_name": "str", "dosage": "str", "frequency": "str", "warnings": ["str"]} | null, '
    + '"device_reading": {"device_type": "bp_monitor|glucometer|thermometer|other", "systolic": num|null, "diastolic": num|null, "heart_rate": num|null, "glucose": num|null, "temperature": num|null, "unit": "str", "raw_text": "str"} | null, '
    + '"native_conflicts": ["TEXT_IMAGE_NORMAL_CONFLICT|MEDICATION_MISMATCH|ALLERGY_CONTRAINDICATION|CHRONIC_CONTRAINDICATION|CRITICAL_VALUE_ALERT"], '
    + '"anomaly_flags": ["INVERTED_BP|UNIT_CONFUSION|MISSING_DECIMAL|IMPOSSIBLE_VALUE|LOW_IMAGE_QUALITY"], '
    + '"raw_warnings": ["str"]}'
)

V2_FROZEN_TEST_SPLITS: tuple[str, ...] = (
    "id_test",
    "ood_template",
    "ood_entity",
    "cf_same_prompt_diff_image",
    "cf_same_image_diff_prompt",
    "quality_decoupling",
    "general_vqa",
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_v2_benchmark(
    out_dir: Path | str,
    *,
    base_samples: int = 2400,
    seed: int = 202601,
    dedup_backbone: str = "hog_fallback",
) -> dict[str, Any]:
    """Generate and freeze the complete v2 benchmark + balanced Group E training set."""
    root = Path(out_dir)
    img_root = root / "images"
    splits_dir = root / "splits"
    sft_dir = root / "sft"
    manifests_dir = root / "manifests"
    for d in (img_root, splits_dir, sft_dir, manifests_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Generate core multi-layout medical & OOD records (now includes lab_compact_inline & lab_mobile_card in ID!)
    core_records = generate_pilot_records(total_samples=base_samples, seed=seed)
    # Remove old shortcut-heavy conflict/lowq records from core before splitting;
    # we replace them with strictly balanced bidirectional counterfactual + 4-quadrant quality decoupling!
    filtered_core = [r for r in core_records if r.get("task") not in {"cross_modal_conflict", "low_quality_reject"}]
    clean_imgs = [render_document(r["template_id"], r["render_spec"], font_path=r.get("font_path")) for r in filtered_core]
    run_content_aware_dedup(filtered_core, clean_imgs, backbone=dedup_backbone, local_files_only=True)
    core_buckets = assign_group_first_splits(filtered_core, seed=seed)

    # 2. Generate strictly separated Train / Dev / Test bidirectional counterfactual & quality-decoupling sets
    # Distinct seeds & ID prefixes guarantee zero sample/pair overlap across Train, Dev, and Frozen Tests!
    tr_spdi = build_counterfactual_pairs(num_pairs=150, seed=seed + 101, id_prefix="tr_spdi", split_name="train")
    dv_spdi = build_counterfactual_pairs(num_pairs=30, seed=seed + 102, id_prefix="dv_spdi", split_name="dev")
    te_spdi = build_counterfactual_pairs(num_pairs=60, seed=seed + 103, id_prefix="te_spdi", split_name="cf_same_prompt_diff_image")

    tr_sidp = build_same_image_diff_prompt_pairs(num_pairs=150, seed=seed + 201, id_prefix="tr_sidp", split_name="train")
    dv_sidp = build_same_image_diff_prompt_pairs(num_pairs=30, seed=seed + 202, id_prefix="dv_sidp", split_name="dev")
    te_sidp = build_same_image_diff_prompt_pairs(num_pairs=60, seed=seed + 203, id_prefix="te_sidp", split_name="cf_same_image_diff_prompt")

    tr_qdec = build_quality_decoupling_samples(num_per_quadrant=90, seed=seed + 301, id_prefix="tr_qdec", split_name="train")
    dv_qdec = build_quality_decoupling_samples(num_per_quadrant=20, seed=seed + 302, id_prefix="dv_qdec", split_name="dev")
    te_qdec = build_quality_decoupling_samples(num_per_quadrant=40, seed=seed + 303, id_prefix="te_qdec", split_name="quality_decoupling")

    buckets: dict[str, list[dict[str, Any]]] = {
        "train": core_buckets["train"] + tr_spdi + tr_sidp + tr_qdec,
        "dev": core_buckets["dev"] + dv_spdi + dv_sidp + dv_qdec,
        "id_test": core_buckets["id_test"],
        "ood_template": core_buckets["ood_template"],
        "ood_entity": core_buckets["ood_entity"],
        "cf_same_prompt_diff_image": te_spdi,
        "cf_same_image_diff_prompt": te_sidp,
        "quality_decoupling": te_qdec,
        "general_vqa": core_buckets["general_vqa"],
    }

    # Validate 100% of records against Draft 2020-12 JSON Schema
    all_recs = [r for items in buckets.values() for r in items]
    val_report = validate_dataset(all_recs)
    if val_report["invalid"] > 0:
        raise RuntimeError(f"v2 schema validation failed on {val_report['invalid']} records: {val_report['errors'][:3]}")

    # Render images, apply post-split augmentations ONLY on non-counterfactual train/dev clear images,
    # and ensure same_image_diff_prompt pairs share identical PNG bytes!
    rng = random.Random(seed + 999)
    split_counts: dict[str, int] = {}
    frozen_checksums: dict[str, dict[str, Any]] = {}
    shared_pair_img_cache: dict[str, Any] = {}

    for split_name, items in buckets.items():
        split_img_dir = img_root / split_name
        split_img_dir.mkdir(parents=True, exist_ok=True)
        jsonl_lines: list[str] = []
        sft_lines: list[str] = []

        for rec in items:
            sid = rec["sample_id"]
            rec["split"] = split_name
            pair_dir = rec.get("pair_direction")
            pair_id = rec.get("pair_id")

            if pair_dir == "same_image_diff_prompt" and pair_id in shared_pair_img_cache:
                final_img = shared_pair_img_cache[pair_id]
                aug_params = {"name": "none", "severity": "none"}
            else:
                base_img = render_document(rec["template_id"], rec["render_spec"], font_path=rec.get("font_path"))
                intended = rec.get("intended_degradation", "none")
                if intended and intended != "none":
                    aug_name = intended
                elif split_name == "train" and pair_dir is None and rec.get("quality_quadrant") is None and rng.random() < 0.35:
                    aug_name = rng.choice(MILD_AUGMENTATIONS[1:])
                else:
                    aug_name = "none"
                aug_seed = int(rec.get("seed", seed)) ^ 0x5A5A
                final_img, aug_params = apply_augmentation(base_img, aug_name, seed=aug_seed)
                if pair_dir == "same_image_diff_prompt" and pair_id:
                    shared_pair_img_cache[pair_id] = final_img

            rel_img_path = f"images/{split_name}/{sid}.png"
            final_img.save(root / rel_img_path, format="PNG")
            q_metrics = compute_quality_metrics(final_img)

            out_rec = {k: v for k, v in rec.items() if k not in {"render_spec", "font_path"}}
            out_rec["image_path"] = rel_img_path
            out_rec["augmentation_params"] = aug_params
            out_rec["final_image_sha256"] = compute_image_sha256(final_img)
            out_rec["final_phash"] = compute_phash(final_img)
            out_rec["quality_metrics"] = q_metrics
            jsonl_lines.append(json.dumps(out_rec, ensure_ascii=False))

            if split_name in {"train", "dev"}:
                sft_entry = {
                    "id": sid,
                    "images": [rel_img_path],
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT_SCHEMA_EXPLICIT_V2},
                        {"role": "user", "content": f"<image>\n{rec['user_message']}"},
                        {"role": "assistant", "content": json.dumps(rec["target"], ensure_ascii=False)},
                    ],
                    "meta": {
                        "task": rec["task"],
                        "template_id": rec["template_id"],
                        "pair_direction": pair_dir,
                        "quality_quadrant": rec.get("quality_quadrant"),
                    },
                }
                sft_lines.append(json.dumps(sft_entry, ensure_ascii=False))

        split_file = splits_dir / f"{split_name}.jsonl"
        split_file.write_text("\n".join(jsonl_lines) + ("\n" if jsonl_lines else ""), encoding="utf-8")
        split_counts[split_name] = len(items)

        if split_name == "train":
            (sft_dir / "train_group_e_ms_swift.jsonl").write_text("\n".join(sft_lines) + "\n", encoding="utf-8")
        elif split_name == "dev":
            (sft_dir / "dev_v2_ms_swift.jsonl").write_text("\n".join(sft_lines) + "\n", encoding="utf-8")
        elif split_name in V2_FROZEN_TEST_SPLITS:
            frozen_checksums[split_name] = {
                "file": f"splits/{split_name}.jsonl",
                "count": len(items),
                "sha256": _sha256_file(split_file),
            }

    freeze_path = manifests_dir / "frozen_v2_checksums.json"
    freeze_path.write_text(json.dumps(frozen_checksums, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "out_dir": str(root),
        "seed": seed,
        "schema_validation": val_report,
        "split_counts": split_counts,
        "frozen_v2_checksums": frozen_checksums,
        "unified_prompt": "schema_explicit_v2",
    }
    (manifests_dir / "v2_build_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
