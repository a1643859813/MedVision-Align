"""Phase 5 Hard-Example Mining strictly on Dev split (NEVER touches frozen test sets).

Automatically categorizes Dev errors into 7 fine-grained taxonomies:
1. ``ocr_digit_error``
2. ``unit_confusion``
3. ``decimal_point_error``
4. ``missing_field``
5. ``conflict_missed``
6. ``low_quality_hallucination``
7. ``unseen_template_parse_failure``
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from medvision_align.data.schema_validator import load_target_validator
from medvision_align.data.splitter import FROZEN_TEST_SPLITS, SYSTEM_PROMPT_V1
from medvision_align.eval.metrics import _extract_field_pairs, _extract_numeric_map


def assert_not_frozen_test(split_name: str, source_path: Path | str | None = None) -> None:
    """Hard safety gate: refuse to mine hard examples from any frozen test split."""
    if split_name in FROZEN_TEST_SPLITS:
        raise ValueError(f"FORBIDDEN: Hard-example mining cannot run on frozen test split '{split_name}'!")
    if source_path:
        p_str = str(source_path).replace("\\", "/").lower()
        for fs in FROZEN_TEST_SPLITS:
            if fs in p_str:
                raise ValueError(f"FORBIDDEN: Path '{source_path}' references frozen test split '{fs}'!")


def classify_dev_badcases(
    dev_records: list[dict[str, Any]],
    pred_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Classify Dev predictions into the 7 error taxonomies and return a structured report."""
    validator = load_target_validator()
    buckets: dict[str, list[dict[str, Any]]] = {
        "ocr_digit_error": [],
        "unit_confusion": [],
        "decimal_point_error": [],
        "missing_field": [],
        "conflict_missed": [],
        "low_quality_hallucination": [],
        "unseen_template_parse_failure": [],
    }

    for rec in dev_records:
        assert_not_frozen_test(str(rec.get("split", "dev")))
        sid = rec["sample_id"]
        gold = rec["target"]
        pred = (pred_by_id.get(sid) or {}).get("prediction")

        if not isinstance(pred, dict) or not pred or list(validator.iter_errors(pred)):
            buckets["unseen_template_parse_failure"].append({"sample_id": sid, "template_id": rec.get("template_id"), "reason": "schema_or_json_error"})
            continue

        # 1. Low-quality hallucination
        gold_lowq = gold.get("quality") != "clear" or "LOW_IMAGE_QUALITY" in (gold.get("anomaly_flags") or [])
        pred_lowq = pred.get("quality") != "clear" or "LOW_IMAGE_QUALITY" in (pred.get("anomaly_flags") or [])
        if gold_lowq and not pred_lowq:
            buckets["low_quality_hallucination"].append({"sample_id": sid, "template_id": rec.get("template_id"), "pred_quality": pred.get("quality")})

        # 2. Cross-modal conflict missed
        g_conf = set(gold.get("native_conflicts") or [])
        p_conf = set(pred.get("native_conflicts") or [])
        if g_conf - p_conf:
            buckets["conflict_missed"].append({"sample_id": sid, "missed_conflicts": sorted(g_conf - p_conf)})

        # 3. Unit confusion
        g_aflags = set(gold.get("anomaly_flags") or [])
        p_aflags = set(pred.get("anomaly_flags") or [])
        if "UNIT_CONFUSION" in (g_aflags - p_aflags):
            buckets["unit_confusion"].append({"sample_id": sid, "reason": "missed_UNIT_CONFUSION"})

        # 4. Numerical / decimal point / OCR digit errors
        g_nums = _extract_numeric_map(gold)
        p_nums = _extract_numeric_map(pred)
        for k, gv in g_nums.items():
            pv = p_nums.get(k)
            if pv is None:
                continue
            if not math.isclose(gv, pv, rel_tol=1e-4, abs_tol=1e-3):
                ratio = abs(pv / gv) if abs(gv) > 1e-6 else 0.0
                if math.isclose(ratio, 10.0, rel_tol=0.05) or math.isclose(ratio, 0.1, rel_tol=0.05):
                    buckets["decimal_point_error"].append({"sample_id": sid, "field": k, "gold": gv, "pred": pv})
                else:
                    buckets["ocr_digit_error"].append({"sample_id": sid, "field": k, "gold": gv, "pred": pv})

        # 5. Missing fields
        g_pairs = _extract_field_pairs(gold)
        p_pairs = _extract_field_pairs(pred)
        g_keys = {k for k, _ in g_pairs}
        p_keys = {k for k, _ in p_pairs}
        if g_keys - p_keys:
            buckets["missing_field"].append({"sample_id": sid, "missing_keys": sorted(g_keys - p_keys)[:6]})

    counts = {k: len(v) for k, v in buckets.items()}
    return {
        "total_dev_cases": len(dev_records),
        "total_badcase_events": sum(counts.values()),
        "counts": counts,
        "buckets": buckets,
    }


def synthesize_round2_sft_dataset(
    base_train_sft: Path | str,
    dev_records: list[dict[str, Any]],
    badcase_report: dict[str, Any],
    out_sft_path: Path | str,
    *,
    upsample_factor: int = 2,
) -> dict[str, Any]:
    """Create Round-2 remediation training JSONL by upsampling train examples matching Dev error modes.

    Strictly NEVER copies Dev records into Train (prevents Dev->Train contamination)!
    Instead, identifies the failing tasks/templates/error-modes on Dev and upsamples
    matching *Train* records into ``train_round2_remediation.jsonl``.
    """
    train_lines = [line for line in Path(base_train_sft).read_text(encoding="utf-8").splitlines() if line.strip()]
    train_items = [json.loads(line) for line in train_lines]

    dev_by_id = {r["sample_id"]: r for r in dev_records}
    failing_tasks: set[str] = set()
    failing_templates: set[str] = set()
    for items in (badcase_report.get("buckets") or {}).values():
        for entry in items:
            drec = dev_by_id.get(entry["sample_id"])
            if drec:
                failing_tasks.add(str(drec.get("task", "")))
                failing_templates.add(str(drec.get("template_id", "")))

    added: list[dict[str, Any]] = []
    for item in train_items:
        meta = item.get("meta") or {}
        if meta.get("task") in failing_tasks or meta.get("template_id") in failing_templates:
            for k in range(max(1, upsample_factor - 1)):
                clone = dict(item)
                clone["id"] = f"{item['id']}_r2_{k+1}"
                added.append(clone)

    combined = train_items + added
    out_path = Path(out_sft_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in combined) + "\n", encoding="utf-8")

    return {
        "base_train_count": len(train_items),
        "remediation_added_count": len(added),
        "round2_total_count": len(combined),
        "targeted_tasks": sorted(t for t in failing_tasks if t),
        "targeted_templates": sorted(t for t in failing_templates if t),
        "out_sft_path": str(out_path),
    }


def format_badcase_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# MedVision-Align Dev Hard-Example Mining Report",
        "",
        f"- **Dev Cases Audited**: {report['total_dev_cases']}",
        f"- **Total Badcase Events**: {report['total_badcase_events']}",
        "",
        "| Error Taxonomy | Count |",
        "|---|---:|",
    ]
    for k, cnt in report["counts"].items():
        lines.append(f"| `{k}` | {cnt} |")
    return "\n".join(lines) + "\n"
