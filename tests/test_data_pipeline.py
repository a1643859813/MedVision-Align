"""Unit & integration tests for MedVision-Align data governance & zero-leakage pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from medvision_align.data.augmentations import apply_augmentation  # noqa: E402
from medvision_align.data.dedup import (  # noqa: E402
    compute_phash,
    hamming_distance,
    run_content_aware_dedup,
)
from medvision_align.data.public_adapters import load_dataset_registry, load_optional_external_jsonl  # noqa: E402
from medvision_align.data.quality_metrics import compute_quality_metrics  # noqa: E402
from medvision_align.data.schema_validator import validate_dataset, validate_record  # noqa: E402
from medvision_align.data.splitter import assign_group_first_splits, materialize_splits  # noqa: E402
from medvision_align.data.synth_templates import generate_pilot_records, render_document  # noqa: E402
from medvision_align.eval.leakage_audit import audit_dataset_splits  # noqa: E402


def test_schema_validation_accepts_valid_and_rejects_broken() -> None:
    recs = generate_pilot_records(total_samples=40, seed=7)
    report = validate_dataset(recs)
    assert report["invalid"] == 0
    assert report["valid"] == 40

    broken = dict(recs[0])
    broken["target"] = dict(recs[0]["target"])
    broken["target"]["quality"] = "not_a_valid_enum"
    errs = validate_record(broken)
    assert any("quality" in e for e in errs)


def test_laplacian_variance_distinguishes_sharp_vs_blurred() -> None:
    rec = generate_pilot_records(total_samples=20, seed=11)[0]
    sharp = render_document(rec["template_id"], rec["render_spec"], font_path=rec.get("font_path"))
    blurred, _ = apply_augmentation(sharp, "gaussian_blur", seed=11)

    q_sharp = compute_quality_metrics(sharp)
    q_blur = compute_quality_metrics(blurred)
    assert q_sharp["laplacian_var"] > q_blur["laplacian_var"] * 3.0
    assert q_blur["is_blurry_heuristic"] is True


def test_content_aware_dedup_preserves_same_template_diff_content() -> None:
    """Medical rule: identical hospital template with DIFFERENT lab values MUST NOT be deleted."""
    base_spec_a = {
        "title": "临床检验报告单",
        "report_no": "MV-0001",
        "rows": [{"name": "空腹血糖", "value": 5.2, "raw_value": "5.2", "unit": "mmol/L", "reference_range": "3.9-6.1", "flag": "normal"}],
    }
    base_spec_b = {
        "title": "临床检验报告单",
        "report_no": "MV-0002",
        "rows": [{"name": "空腹血糖", "value": 16.8, "raw_value": "16.8", "unit": "mmol/L", "reference_range": "3.9-6.1", "flag": "high"}],
    }

    img_a = render_document("lab_classic_green", base_spec_a)
    img_b = render_document("lab_classic_green", base_spec_b)
    # Visually nearly identical layout
    assert hamming_distance(compute_phash(img_a), compute_phash(img_b)) <= 6

    rec_a = {
        "sample_id": "s_a",
        "task": "lab_report",
        "user_message": "请提取指标",
        "target": {"image_type": "lab_report", "quality": "clear", "lab_items": base_spec_a["rows"], "summary": "空腹血糖 5.2 mmol/L"},
    }
    rec_a_dup = {
        "sample_id": "s_a_dup",
        "task": "lab_report",
        "user_message": "请提取指标",
        "target": {"image_type": "lab_report", "quality": "clear", "lab_items": base_spec_a["rows"], "summary": "空腹血糖 5.2 mmol/L"},
    }
    rec_b = {
        "sample_id": "s_b",
        "task": "lab_report",
        "user_message": "请提取指标",
        "target": {"image_type": "lab_report", "quality": "clear", "lab_items": base_spec_b["rows"], "summary": "空腹血糖 16.8 mmol/L"},
    }

    stats = run_content_aware_dedup(
        [rec_a, rec_a_dup, rec_b],
        [img_a, img_a.copy(), img_b],
        backbone="hog_fallback",
        require_content_match_for_dedup=True,
    )
    assert rec_a["dedup_keep"] is True
    assert rec_a_dup["dedup_keep"] is False
    assert rec_a_dup["dup_cluster_id"] == rec_a["dup_cluster_id"]
    # Different clinical value on same template MUST be kept and tagged!
    assert rec_b["dedup_keep"] is True
    assert rec_b["same_template_diff_content"] is True
    assert rec_b["dup_cluster_id"] != rec_a["dup_cluster_id"]
    assert stats["kept_records"] == 2
    assert stats["same_template_diff_content_pairs"] >= 1


def test_group_first_split_passes_audit_and_catches_injected_leak(tmp_path: Path) -> None:
    recs = generate_pilot_records(total_samples=80, seed=19)
    imgs = [render_document(r["template_id"], r["render_spec"], font_path=r.get("font_path")) for r in recs]
    by_id = {r["sample_id"]: im for r, im in zip(recs, imgs)}

    run_content_aware_dedup(recs, imgs, backbone="hog_fallback")
    buckets = assign_group_first_splits(recs, seed=19)
    materialize_splits(buckets, by_id, tmp_path, seed=19)

    clean_audit = audit_dataset_splits(tmp_path)
    assert clean_audit["passed"] is True
    assert all(clean_audit["checks"].values())

    # Inject a deliberate leak: copy first train record into id_test
    train_path = tmp_path / "splits" / "train.jsonl"
    id_test_path = tmp_path / "splits" / "id_test.jsonl"
    leaked_line = train_path.read_text(encoding="utf-8").splitlines()[0]
    with id_test_path.open("a", encoding="utf-8") as fh:
        fh.write(leaked_line + "\n")

    leaked_audit = audit_dataset_splits(tmp_path)
    assert leaked_audit["passed"] is False
    assert leaked_audit["checks"]["sample_id_disjointness"] is False


def test_dataset_registry_enforces_license_and_no_pii() -> None:
    reg = load_dataset_registry()
    assert "medvision_synth_v1" in reg
    assert "slake_medical_vqa" in reg
    assert reg["slake_medical_vqa"]["allow_redistribution"] is False
    recs, meta = load_optional_external_jsonl("slake_medical_vqa", None, registry=reg)
    assert recs == []
    assert meta["status"] == "not_provided"
