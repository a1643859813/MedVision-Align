#!/usr/bin/env python3
"""Reproducible paired scoring script for bidirectional counterfactual & quality-decoupling splits.

Supports:
- ``cf_same_prompt_diff_image`` & ``cf_same_image_diff_prompt`` (pos_recall, neg_specificity, pair_exact_acc)
- ``quality_decoupling`` (per-quadrant reject/accept & refusal-fabrication breakdown)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from medvision_align.eval.metrics import evaluate_predictions  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def score_paired_conflict(
    gold_records: list[dict[str, Any]],
    pred_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Score bidirectional paired counterfactual conflict predictions."""
    overall = evaluate_predictions(gold_records, pred_by_id, apply_guard=False)
    by_pair: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for rec in gold_records:
        by_pair[rec["pair_id"]][rec["polarity"]] = rec

    pos_exact_ok = pos_overlap_ok = neg_ok = pair_exact_ok = extra_conflict_fp = 0
    by_scenario: dict[int, dict[str, int]] = defaultdict(lambda: {"total": 0, "pos_exact_ok": 0, "neg_ok": 0, "pair_exact_ok": 0})
    for pid, pair in by_pair.items():
        if "pos" not in pair or "neg" not in pair:
            continue
        r_pos, r_neg = pair["pos"], pair["neg"]
        p_pos = (pred_by_id.get(r_pos["sample_id"]) or {}).get("prediction")
        p_neg = (pred_by_id.get(r_neg["sample_id"]) or {}).get("prediction")

        gold_pos_c = set(r_pos["target"].get("native_conflicts") or [])
        pred_pos_c = set(p_pos.get("native_conflicts") or []) if isinstance(p_pos, dict) else set()
        pred_neg_c = set(p_neg.get("native_conflicts") or []) if isinstance(p_neg, dict) else set()

        ok_p_exact = bool(gold_pos_c) and (pred_pos_c == gold_pos_c)
        ok_p_overlap = bool(gold_pos_c & pred_pos_c)
        if len(pred_pos_c - gold_pos_c) > 0:
            extra_conflict_fp += 1
        ok_n = isinstance(p_neg, dict) and len(p_neg) > 0 and len(pred_neg_c) == 0
        pos_exact_ok += int(ok_p_exact)
        pos_overlap_ok += int(ok_p_overlap)
        neg_ok += int(ok_n)
        pair_exact_ok += int(ok_p_exact and ok_n)

        sc = int(r_pos.get("scenario", -1))
        by_scenario[sc]["total"] += 1
        by_scenario[sc]["pos_exact_ok"] += int(ok_p_exact)
        by_scenario[sc]["neg_ok"] += int(ok_n)
        by_scenario[sc]["pair_exact_ok"] += int(ok_p_exact and ok_n)

    n_pairs = len(by_pair)
    return {
        "total_pairs": n_pairs,
        "total_samples": len(gold_records),
        "json_parse_rate": overall["json_parse_rate"],
        "empty_or_parse_failed_count": overall["empty_or_parse_failed_count"],
        "json_schema_valid_rate": overall["json_schema_valid_rate"],
        "conflict_macro_f1": overall["conflict_macro_f1"],
        "pos_recall": round(pos_exact_ok / n_pairs, 4) if n_pairs else None,
        "pos_overlap_recall": round(pos_overlap_ok / n_pairs, 4) if n_pairs else None,
        "extra_conflict_fp_count": extra_conflict_fp,
        "neg_specificity": round(neg_ok / n_pairs, 4) if n_pairs else None,
        "pair_exact_acc": round(pair_exact_ok / n_pairs, 4) if n_pairs else None,
        "by_scenario": {str(k): v for k, v in sorted(by_scenario.items())},
    }


def score_quality_decoupling(
    gold_records: list[dict[str, Any]],
    pred_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Score 4-quadrant visual-quality vs prompt-cue decoupling predictions."""
    by_quad: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in gold_records:
        by_quad[str(rec.get("quality_quadrant", "unknown"))].append(rec)

    quad_metrics = {q: evaluate_predictions(recs, pred_by_id, apply_guard=False) for q, recs in sorted(by_quad.items())}
    return {
        "total_samples": len(gold_records),
        "quadrants": quad_metrics,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Score paired counterfactual conflict or quality-decoupling predictions.")
    p.add_argument("--gold-jsonl", type=Path, required=True)
    p.add_argument("--pred-jsonl", type=Path, required=True)
    p.add_argument("--task-type", choices=["paired_conflict", "quality_decoupling"], default="paired_conflict")
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    gold = _load_jsonl(args.gold_jsonl)
    preds = {r["sample_id"]: r for r in _load_jsonl(args.pred_jsonl)}

    if args.task_type == "paired_conflict":
        result = score_paired_conflict(gold, preds)
    else:
        result = score_quality_decoupling(gold, preds)

    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
