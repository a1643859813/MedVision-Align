"""Unit tests for tightened exact-set conflict scoring, clean refusal metrics, and external VQA."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eval_external_general_vqa import (  # noqa: E402
    compute_chartqa_relaxed_acc,
    compute_docvqa_anls,
    detect_medical_json_contamination,
    evaluate_external_predictions,
)
from medvision_align.data.counterfactual_pairs import build_counterfactual_pairs  # noqa: E402
from medvision_align.eval.metrics import evaluate_predictions  # noqa: E402
from score_counterfactual_pairs import score_paired_conflict  # noqa: E402


def test_strict_exact_conflict_set_rejects_spurious_extra_flags() -> None:
    recs = build_counterfactual_pairs(num_pairs=6, seed=123)
    preds = {}
    for r in recs:
        t = copy.deepcopy(r["target"])
        if r["polarity"] == "pos":
            # Add a spurious extra conflict flag -> overlap would pass, exact set MUST fail!
            t["native_conflicts"] = list(set(t["native_conflicts"]) | {"CRITICAL_VALUE_ALERT"})
        preds[r["sample_id"]] = {"prediction": t, "latency_ms": 1.0}

    scored = score_paired_conflict(recs, preds)
    assert scored["pos_overlap_recall"] == 1.0
    assert scored["pos_recall"] == 0.0
    assert scored["extra_conflict_fp_count"] == 6
    assert scored["pair_exact_acc"] == 0.0


def test_clear_extract_f1_and_refusal_cleanliness_separation() -> None:
    clear_rec = {
        "sample_id": "c1",
        "task": "device_reading",
        "user_message": "读取数值",
        "target": {
            "image_type": "device_reading",
            "quality": "clear",
            "confidence": 0.95,
            "summary": "体温 37.2 ℃",
            "lab_items": [],
            "medication": None,
            "device_reading": {"device_type": "thermometer", "systolic": None, "diastolic": None, "heart_rate": None, "glucose": None, "temperature": 37.2, "unit": "℃", "raw_text": "37.2 ℃"},
            "native_conflicts": [],
            "anomaly_flags": [],
            "raw_warnings": [],
        },
    }
    deg_rec = {
        "sample_id": "d1",
        "task": "low_quality_reject",
        "user_message": "读取数值",
        "target": {
            "image_type": "device_reading",
            "quality": "blurry",
            "confidence": 0.2,
            "summary": "模糊拒识",
            "lab_items": [],
            "medication": None,
            "device_reading": None,
            "native_conflicts": [],
            "anomaly_flags": ["LOW_IMAGE_QUALITY"],
            "raw_warnings": [],
        },
    }
    preds = {
        "c1": {"prediction": copy.deepcopy(clear_rec["target"])},
        "d1": {"prediction": copy.deepcopy(deg_rec["target"])},
    }
    res = evaluate_predictions([clear_rec, deg_rec], preds, apply_guard=False)
    assert res["clear_extract_field_f1"] == 1.0
    assert res["refusal_cleanliness_rate"] == 1.0


def test_external_docvqa_chartqa_and_medical_json_contamination() -> None:
    assert compute_docvqa_anls(["42.5 million"], "42.5 million") == 1.0
    assert compute_chartqa_relaxed_acc(["100"], "104") == 1.0   # within +-5%
    assert compute_chartqa_relaxed_acc(["100"], "112") == 0.0   # outside +-5%
    assert detect_medical_json_contamination('{"image_type": "general_doc", "lab_items": []}') is True
    assert detect_medical_json_contamination("42.5") is False

    gold = [
        {"sample_id": "dv1", "benchmark": "docvqa", "question": "Total?", "answers": ["125.00"]},
        {"sample_id": "cq1", "benchmark": "chartqa", "question": "Value in 2020?", "answers": ["80"]},
    ]
    preds = {
        "dv1": {"raw_text": "125.00", "latency_ms": 500.0},
        "cq1": {"raw_text": '{"image_type": "general_doc", "summary": "80"}', "latency_ms": 600.0},
    }
    rep = evaluate_external_predictions(gold, preds)
    assert rep["docvqa"]["score"] == 1.0
    assert rep["docvqa"]["medical_json_contamination_count"] == 0
    assert rep["chartqa"]["score"] == 0.0
    assert rep["chartqa"]["medical_json_contamination_count"] == 1
