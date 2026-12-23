"""Unit tests for Phase 4 (train launcher), Phase 5 (hard-example mining), and Phase 6 (dual-track eval)."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from medvision_align.eval.metrics import (  # noqa: E402
    compute_anls,
    compute_cer,
    evaluate_dual_track,
)
from medvision_align.mining.hard_example_miner import (  # noqa: E402
    assert_not_frozen_test,
    classify_dev_badcases,
    synthesize_round2_sft_dataset,
)
from medvision_align.train.experiment_logger import (  # noqa: E402
    build_swift_sft_command,
    load_experiment_matrix,
)


def _sample_record(sid: str, *, split: str = "dev") -> dict:
    return {
        "sample_id": sid,
        "split": split,
        "task": "cross_modal_conflict",
        "template_id": "dev_dark_lcd",
        "user_message": "刚测了血压挺正常的，没啥问题吧？",
        "quality_metrics": {"is_low_quality_heuristic": False},
        "target": {
            "image_type": "device_reading",
            "quality": "clear",
            "confidence": 0.95,
            "summary": "血压 168/104 mmHg 明显偏高，与口述正常矛盾",
            "lab_items": [],
            "medication": None,
            "device_reading": {
                "device_type": "bp_monitor",
                "systolic": 168,
                "diastolic": 104,
                "heart_rate": 82,
                "glucose": None,
                "temperature": None,
                "unit": "mmHg",
                "raw_text": "SYS 168/104",
            },
            "native_conflicts": ["TEXT_IMAGE_NORMAL_CONFLICT"],
            "anomaly_flags": [],
            "raw_warnings": [],
        },
    }


def test_cer_and_anls_metrics() -> None:
    assert compute_cer("123.4", "123.4") == 0.0
    assert compute_cer("123.4", "123.5") == pytest.approx(0.2)
    assert compute_anls("合计金额为 120.00 元", "合计金额为 120.00 元") == 1.0
    assert compute_anls("完全不同", "abc") == 0.0


def test_dual_track_separates_vlm_native_from_deterministic_guard() -> None:
    gold = [_sample_record("s1")]
    # VLM correctly extracted 168/104 but MISSED the native conflict flag
    vlm_pred = copy.deepcopy(gold[0]["target"])
    vlm_pred["native_conflicts"] = []
    preds = {"s1": {"prediction": vlm_pred, "latency_ms": 1250.0}}

    dual = evaluate_dual_track(gold, preds)
    # VLM native missed the conflict -> Macro-F1 == 0.0
    assert dual["vlm_native"]["conflict_macro_f1"] == 0.0
    # Deterministic guard catches BP 168/104 + "正常" -> Macro-F1 == 1.0
    assert dual["vlm_plus_guard"]["conflict_macro_f1"] == 1.0
    assert dual["guard_attribution_delta"]["conflict_macro_f1_delta"] == 1.0
    assert dual["guard_attribution_delta"]["guard_interventions"] == 1


def test_hard_example_miner_refuses_frozen_test_and_classifies_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="FORBIDDEN"):
        assert_not_frozen_test("ood_template")
    with pytest.raises(ValueError, match="FORBIDDEN"):
        assert_not_frozen_test("dev", "data/full_3600/splits/id_test.jsonl")

    dev_rec = _sample_record("d1", split="dev")
    bad_pred = copy.deepcopy(dev_rec["target"])
    bad_pred["native_conflicts"] = []
    bad_pred["device_reading"]["systolic"] = 16.8  # 10x decimal point error!

    report = classify_dev_badcases([dev_rec], {"d1": {"prediction": bad_pred}})
    assert report["counts"]["conflict_missed"] == 1
    assert report["counts"]["decimal_point_error"] == 1

    # Round-2 synthesis upsamples matching TRAIN rows, NEVER copies Dev into Train
    train_sft = tmp_path / "train.jsonl"
    train_row = {
        "id": "tr_001",
        "images": ["images/train/tr_001.png"],
        "messages": [],
        "meta": {"task": "cross_modal_conflict", "template_id": "dev_dark_lcd"},
    }
    train_sft.write_text(json.dumps(train_row) + "\n", encoding="utf-8")
    out_r2 = tmp_path / "train_r2.jsonl"
    r2 = synthesize_round2_sft_dataset(train_sft, [dev_rec], report, out_r2, upsample_factor=2)
    assert r2["base_train_count"] == 1
    assert r2["remediation_added_count"] == 1
    assert r2["round2_total_count"] == 2
    assert "d1" not in out_r2.read_text(encoding="utf-8")


def test_phase4_exp_matrix_command_builder() -> None:
    matrix = load_experiment_matrix(REPO_ROOT / "configs" / "train" / "exp_matrix.yaml")
    cmd = build_swift_sft_command(matrix, "D_qlora_r16", data_dir="data/full_3600")
    assert "swift" in cmd and "sft" in cmd
    assert "--lora_rank" in cmd and cmd[cmd.index("--lora_rank") + 1] == "16"
    assert "--freeze_vit" in cmd and cmd[cmd.index("--freeze_vit") + 1] == "true"
    assert "--gradient_checkpointing" in cmd and cmd[cmd.index("--gradient_checkpointing") + 1] == "true"


def test_vlm_infer_json_extractor_handles_fenced_and_raw_json() -> None:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from run_vlm_infer import PROMPT_VARIANTS, extract_json_object

    assert "basic_v0" in PROMPT_VARIANTS and "decoupled_v1" in PROMPT_VARIANTS
    obj, ok = extract_json_object('```json\n{"quality": "clear", "confidence": 0.9}\n```')
    assert ok is True and obj["quality"] == "clear"
    obj2, ok2 = extract_json_object('Prefix text {"quality": "blurry"} trailing')
    assert ok2 is True and obj2["quality"] == "blurry"
    obj3, ok3 = extract_json_object("not valid json")
    assert ok3 is False and obj3 is None
