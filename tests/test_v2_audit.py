"""Unit tests for v2 shortcut-free counterfactual data, quality decoupling, and paired scoring."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from medvision_align.data.counterfactual_pairs import (  # noqa: E402
    build_counterfactual_pairs,
    build_quality_decoupling_samples,
    build_same_image_diff_prompt_pairs,
)
from medvision_align.data.dedup import compute_image_sha256  # noqa: E402
from medvision_align.data.synth_templates import render_document  # noqa: E402
from score_counterfactual_pairs import score_paired_conflict, score_quality_decoupling  # noqa: E402


def test_spdi_pairs_have_identical_non_target_metadata() -> None:
    recs = build_counterfactual_pairs(num_pairs=18, seed=77)
    by_pair = {}
    for r in recs:
        by_pair.setdefault(r["pair_id"], {})[r["polarity"]] = r
    for pid, pair in by_pair.items():
        neg_s, pos_s = pair["neg"]["render_spec"], pair["pos"]["render_spec"]
        assert pair["neg"]["template_id"] == pair["pos"]["template_id"]
        assert pair["neg"]["font_family"] == pair["pos"]["font_family"]
        assert pair["neg"]["user_message"] == pair["pos"]["user_message"]
        for meta_key in ("report_no", "batch_no", "timestamp"):
            assert neg_s.get(meta_key) == pos_s.get(meta_key), f"{pid} leaked {meta_key}"


def test_sidp_pairs_render_identical_png_bytes() -> None:
    recs = build_same_image_diff_prompt_pairs(num_pairs=12, seed=88)
    by_pair = {}
    for r in recs:
        by_pair.setdefault(r["pair_id"], {})[r["polarity"]] = r
    for pid, pair in by_pair.items():
        im_neg = render_document(pair["neg"]["template_id"], pair["neg"]["render_spec"], font_path=pair["neg"].get("font_path"))
        im_pos = render_document(pair["pos"]["template_id"], pair["pos"]["render_spec"], font_path=pair["pos"].get("font_path"))
        assert compute_image_sha256(im_neg) == compute_image_sha256(im_pos), f"{pid} PNG mismatch"
        assert pair["neg"]["user_message"] != pair["pos"]["user_message"]
        assert bool(pair["neg"]["target"]["native_conflicts"]) != bool(pair["pos"]["target"]["native_conflicts"])


def test_quality_decoupling_covers_all_4_quadrants_and_scorer_works() -> None:
    recs = build_quality_decoupling_samples(num_per_quadrant=4, seed=55)
    assert len(recs) == 16
    quads = {r["quality_quadrant"] for r in recs}
    assert quads == {"degraded_neutral", "clear_misleading", "degraded_blurry", "clear_neutral"}
    oracle_preds = {r["sample_id"]: {"prediction": copy.deepcopy(r["target"]), "latency_ms": 1.0} for r in recs}
    scored = score_quality_decoupling(recs, oracle_preds)
    assert scored["quadrants"]["degraded_neutral"]["low_quality_far"] == 0.0
    assert scored["quadrants"]["clear_misleading"]["low_quality_frr"] == 0.0


def test_paired_conflict_scorer_oracle_and_constant_text_shortcut() -> None:
    recs = build_counterfactual_pairs(num_pairs=12, seed=66)
    oracle = {r["sample_id"]: {"prediction": copy.deepcopy(r["target"]), "latency_ms": 1.0} for r in recs}
    res_oracle = score_paired_conflict(recs, oracle)
    assert res_oracle["pair_exact_acc"] == 1.0

    # Constant positive predictor (simulates pure text shortcut) -> pair_exact_acc MUST be 0.0!
    always_pos = {}
    for r in recs:
        t = copy.deepcopy(r["target"])
        t["native_conflicts"] = ["TEXT_IMAGE_NORMAL_CONFLICT"]
        always_pos[r["sample_id"]] = {"prediction": t, "latency_ms": 1.0}
    res_shortcut = score_paired_conflict(recs, always_pos)
    assert res_shortcut["neg_specificity"] == 0.0
    assert res_shortcut["pair_exact_acc"] == 0.0
