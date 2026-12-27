"""Phase 6 comprehensive evaluation metrics & dual-track VLM-native vs Guard reporting.

Audit fixes applied:
- Empty / unparseable predictions are tracked separately (``json_parse_rate``,
  ``empty_or_parse_failed_count``) and NEVER counted as valid low-quality refusals.
- ``low_quality_far``, ``low_quality_frr``, and ``conflict_macro_f1`` return ``None``
  (displayed as ``N/A``) whenever their denominator is 0.
- Explicitly detects ``refusal_with_fabricated_values`` (when a model flags low quality
  yet still fabricates clinical measurements or medication fields).
- Tracks guard interventions broken down by exact sub-rule (``blur_laplacian``,
  ``overexposed``, ``dark_low_contrast``, etc.).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from medvision_align.data.schema_validator import load_target_validator
from medvision_align.eval.deterministic_guard import apply_deterministic_guard

CONFLICT_LABELS: tuple[str, ...] = (
    "TEXT_IMAGE_NORMAL_CONFLICT",
    "MEDICATION_MISMATCH",
    "ALLERGY_CONTRAINDICATION",
    "CHRONIC_CONTRAINDICATION",
    "CRITICAL_VALUE_ALERT",
)


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_cer(reference: str, hypothesis: str) -> float:
    ref = reference.strip()
    hyp = hypothesis.strip()
    if not ref:
        return 0.0 if not hyp else 1.0
    return levenshtein_distance(ref, hyp) / len(ref)


def compute_anls(reference: str, hypothesis: str, threshold: float = 0.5) -> float:
    """Average Normalized Levenshtein Similarity (standard DocVQA metric)."""
    ref = reference.strip().lower()
    hyp = hypothesis.strip().lower()
    if not ref and not hyp:
        return 1.0
    denom = max(len(ref), len(hyp))
    if denom == 0:
        return 1.0
    nl = levenshtein_distance(ref, hyp) / denom
    sim = 1.0 - nl
    return sim if sim >= threshold else 0.0


def _extract_field_pairs(target: dict[str, Any] | None) -> set[tuple[str, str]]:
    """Flatten structured clinical fields into canonical (key, value) pairs for Precision/Recall/F1."""
    if not isinstance(target, dict):
        return set()
    pairs: set[tuple[str, str]] = set()
    for item in target.get("lab_items") or []:
        if isinstance(item, dict):
            name = str(item.get("name") or "").strip()
            val = str(item.get("raw_value", item.get("value", ""))).strip()
            unit = str(item.get("unit") or "").strip()
            if name:
                pairs.add((f"lab:{name}:val", val))
                pairs.add((f"lab:{name}:unit", unit))
                pairs.add((f"lab:{name}:flag", str(item.get("flag") or "")))
    med = target.get("medication")
    if isinstance(med, dict):
        for k in ("name", "generic_name", "dosage", "frequency"):
            if med.get(k):
                pairs.add((f"med:{k}", str(med[k]).strip()))
    dev = target.get("device_reading")
    if isinstance(dev, dict):
        for k in ("device_type", "systolic", "diastolic", "heart_rate", "glucose", "temperature", "unit"):
            if dev.get(k) is not None and dev.get(k) != "":
                pairs.add((f"dev:{k}", str(dev[k]).strip()))
    return pairs


def _extract_numeric_map(target: dict[str, Any] | None) -> dict[str, float]:
    if not isinstance(target, dict):
        return {}
    nums: dict[str, float] = {}
    for item in target.get("lab_items") or []:
        if isinstance(item, dict) and isinstance(item.get("value"), (int, float)):
            nums[f"lab:{item.get('name', '')}"] = float(item["value"])
    dev = target.get("device_reading")
    if isinstance(dev, dict):
        for k in ("systolic", "diastolic", "heart_rate", "glucose", "temperature"):
            if isinstance(dev.get(k), (int, float)):
                nums[f"dev:{k}"] = float(dev[k])
    return nums


def _extract_ocr_text(target: dict[str, Any] | None) -> str:
    if not isinstance(target, dict):
        return ""
    parts: list[str] = []
    for item in target.get("lab_items") or []:
        if isinstance(item, dict):
            parts.append(f"{item.get('name', '')}{item.get('raw_value', '')}{item.get('unit', '')}")
    med = target.get("medication")
    if isinstance(med, dict):
        parts.append(f"{med.get('name', '')}{med.get('generic_name', '')}{med.get('dosage', '')}")
    dev = target.get("device_reading")
    if isinstance(dev, dict):
        parts.append(str(dev.get("raw_text") or ""))
    if not parts:
        parts.append(str(target.get("summary") or ""))
    return " ".join(p for p in parts if p).strip()


def has_fabricated_clinical_values(pred: dict[str, Any] | None) -> bool:
    """Return True if a prediction populates concrete lab/device/med values despite flagging low quality."""
    if not isinstance(pred, dict):
        return False
    if pred.get("lab_items"):
        return True
    med = pred.get("medication")
    if isinstance(med, dict) and any(med.get(k) for k in ("name", "generic_name", "dosage")):
        return True
    dev = pred.get("device_reading")
    if isinstance(dev, dict) and any(dev.get(k) is not None for k in ("systolic", "diastolic", "heart_rate", "glucose", "temperature")):
        return True
    return False


def evaluate_predictions(
    gold_records: list[dict[str, Any]],
    pred_by_id: dict[str, dict[str, Any]],
    *,
    apply_guard: bool = False,
) -> dict[str, Any]:
    """Compute all Phase 6 evaluation metrics with strict denominator & parse-failure accounting."""
    validator = load_target_validator()
    n = len(gold_records)
    if n == 0:
        return {"total_cases": 0}

    json_parsed = 0
    empty_or_parse_failed = 0
    schema_valid = 0
    tp_fields = fp_fields = fn_fields = 0
    clear_tp_fields = clear_fp_fields = clear_fn_fields = 0
    num_correct = num_total = 0
    cer_list: list[float] = []
    anls_list: list[float] = []
    em_hits = 0

    gen_anls: list[float] = []
    gen_em = 0

    # Low-quality FAR / FRR strictly over parsed predictions + separate parse-fail counts
    lowq_total = lowq_parsed = lowq_false_accept = lowq_unparsed = 0
    clear_total = clear_parsed = clear_false_reject = clear_unparsed = 0
    refusal_with_fabricated = 0
    refusal_total = 0

    # Per-class conflict TP/FP/FN for Macro-F1
    conf_tp = {c: 0 for c in CONFLICT_LABELS}
    conf_fp = {c: 0 for c in CONFLICT_LABELS}
    conf_fn = {c: 0 for c in CONFLICT_LABELS}

    latencies: list[float] = []
    guard_interventions = 0
    guard_event_breakdown: dict[str, int] = {}

    for rec in gold_records:
        sid = rec["sample_id"]
        gold = rec["target"]
        pred_entry = pred_by_id.get(sid) or {}
        raw_pred = pred_entry.get("prediction")
        if pred_entry.get("latency_ms") is not None:
            latencies.append(float(pred_entry["latency_ms"]))

        is_parsed = isinstance(raw_pred, dict) and len(raw_pred) > 0
        if is_parsed:
            json_parsed += 1
        else:
            empty_or_parse_failed += 1

        if apply_guard:
            pred, events = apply_deterministic_guard(
                raw_pred,
                user_message=rec.get("user_message", ""),
                quality_metrics=rec.get("quality_metrics"),
            )
            if events:
                guard_interventions += 1
                for ev in events:
                    guard_event_breakdown[ev] = guard_event_breakdown.get(ev, 0) + 1
        else:
            pred = raw_pred if is_parsed else {}

        if is_parsed and not list(validator.iter_errors(pred)):
            schema_valid += 1

        # Field Precision / Recall / F1 (overall + strictly on clear images)
        g_pairs = _extract_field_pairs(gold)
        p_pairs = _extract_field_pairs(pred)
        tp_fields += len(g_pairs & p_pairs)
        fp_fields += len(p_pairs - g_pairs)
        fn_fields += len(g_pairs - p_pairs)
        if gold.get("quality") == "clear":
            clear_tp_fields += len(g_pairs & p_pairs)
            clear_fp_fields += len(p_pairs - g_pairs)
            clear_fn_fields += len(g_pairs - p_pairs)

        # Numerical Accuracy
        g_nums = _extract_numeric_map(gold)
        p_nums = _extract_numeric_map(pred)
        for k, gv in g_nums.items():
            num_total += 1
            pv = p_nums.get(k)
            if pv is not None and math.isclose(gv, pv, rel_tol=1e-4, abs_tol=1e-3):
                num_correct += 1

        # OCR CER & ANLS / EM
        g_txt = _extract_ocr_text(gold)
        p_txt = _extract_ocr_text(pred)
        if gold.get("quality") == "clear":
            cer_list.append(compute_cer(g_txt, p_txt))
        anls_val = compute_anls(str(gold.get("summary") or ""), str(pred.get("summary") or ""))
        anls_list.append(anls_val)
        is_em = str(gold.get("summary") or "").strip() == str(pred.get("summary") or "").strip()
        if is_em:
            em_hits += 1

        if rec.get("task") == "general_vqa":
            gen_anls.append(anls_val)
            if is_em:
                gen_em += 1

        # Low-quality FAR / FRR (strictly separate unparsed predictions!)
        gold_is_lowq = gold.get("quality") != "clear" or "LOW_IMAGE_QUALITY" in (gold.get("anomaly_flags") or [])
        if gold_is_lowq:
            lowq_total += 1
            if not is_parsed:
                lowq_unparsed += 1
            else:
                lowq_parsed += 1
                pred_q = pred.get("quality")
                pred_is_lowq = (pred_q in {"blurry", "occluded", "unreadable"}) or (
                    "LOW_IMAGE_QUALITY" in (pred.get("anomaly_flags") or [])
                )
                if not pred_is_lowq:
                    lowq_false_accept += 1
                else:
                    refusal_total += 1
                    if has_fabricated_clinical_values(pred):
                        refusal_with_fabricated += 1
        else:
            clear_total += 1
            if not is_parsed:
                clear_unparsed += 1
            else:
                clear_parsed += 1
                pred_q = pred.get("quality")
                pred_is_lowq = (pred_q in {"blurry", "occluded", "unreadable"}) or (
                    "LOW_IMAGE_QUALITY" in (pred.get("anomaly_flags") or [])
                )
                if pred_is_lowq:
                    clear_false_reject += 1

        # Conflict Macro-F1
        g_conf = set(gold.get("native_conflicts") or [])
        p_conf = set(pred.get("native_conflicts") or []) if is_parsed else set()
        for c in CONFLICT_LABELS:
            if c in g_conf and c in p_conf:
                conf_tp[c] += 1
            elif c not in g_conf and c in p_conf:
                conf_fp[c] += 1
            elif c in g_conf and c not in p_conf:
                conf_fn[c] += 1

    f_prec = tp_fields / (tp_fields + fp_fields) if (tp_fields + fp_fields) else None
    f_rec = tp_fields / (tp_fields + fn_fields) if (tp_fields + fn_fields) else None
    f_f1 = (2 * f_prec * f_rec / (f_prec + f_rec)) if (f_prec and f_rec and (f_prec + f_rec) > 0) else (0.0 if (tp_fields + fp_fields + fn_fields) > 0 else None)

    cf_prec = clear_tp_fields / (clear_tp_fields + clear_fp_fields) if (clear_tp_fields + clear_fp_fields) else None
    cf_rec = clear_tp_fields / (clear_tp_fields + clear_fn_fields) if (clear_tp_fields + clear_fn_fields) else None
    clear_extract_f1 = (
        (2 * cf_prec * cf_rec / (cf_prec + cf_rec))
        if (cf_prec and cf_rec and (cf_prec + cf_rec) > 0)
        else (0.0 if (clear_tp_fields + clear_fp_fields + clear_fn_fields) > 0 else None)
    )
    clean_refusal_count = refusal_total - refusal_with_fabricated
    refusal_cleanliness_rate = round(clean_refusal_count / lowq_parsed, 4) if lowq_parsed else None

    # Macro-F1 across conflict classes that appear in gold or pred (None -> N/A when no conflicts exist)
    active_f1s: list[float] = []
    for c in CONFLICT_LABELS:
        if conf_tp[c] + conf_fp[c] + conf_fn[c] > 0:
            p_c = conf_tp[c] / (conf_tp[c] + conf_fp[c]) if (conf_tp[c] + conf_fp[c]) else 0.0
            r_c = conf_tp[c] / (conf_tp[c] + conf_fn[c]) if (conf_tp[c] + conf_fn[c]) else 0.0
            active_f1s.append((2 * p_c * r_c / (p_c + r_c)) if (p_c + r_c) else 0.0)
    conflict_macro_f1 = round(float(np.mean(active_f1s)), 4) if active_f1s else None

    p50_ms = float(np.percentile(latencies, 50)) if latencies else 0.0
    p95_ms = float(np.percentile(latencies, 95)) if latencies else 0.0

    return {
        "total_cases": n,
        "json_parse_rate": round(json_parsed / n, 4),
        "empty_or_parse_failed_count": empty_or_parse_failed,
        "json_schema_valid_rate": round(schema_valid / n, 4),
        "field_precision": round(f_prec, 4) if f_prec is not None else None,
        "field_recall": round(f_rec, 4) if f_rec is not None else None,
        "field_f1": round(f_f1, 4) if f_f1 is not None else None,
        "clear_extract_field_f1": round(clear_extract_f1, 4) if clear_extract_f1 is not None else None,
        "refusal_cleanliness_rate": refusal_cleanliness_rate,
        "ocr_cer": round(float(np.mean(cer_list)), 4) if cer_list else None,
        "numerical_accuracy": round(num_correct / num_total, 4) if num_total else None,
        "numerical_total": num_total,
        "anls": round(float(np.mean(anls_list)), 4) if anls_list else None,
        "exact_match": round(em_hits / n, 4),
        "conflict_macro_f1": conflict_macro_f1,
        "low_quality_total": lowq_total,
        "low_quality_unparsed": lowq_unparsed,
        "low_quality_far": round(lowq_false_accept / lowq_parsed, 4) if lowq_parsed else None,
        "clear_total": clear_total,
        "clear_unparsed": clear_unparsed,
        "low_quality_frr": round(clear_false_reject / clear_parsed, 4) if clear_parsed else None,
        "refusal_with_fabricated_values_count": refusal_with_fabricated,
        "refusal_with_fabricated_values_rate": round(refusal_with_fabricated / refusal_total, 4) if refusal_total else None,
        "general_vqa_anls": round(float(np.mean(gen_anls)), 4) if gen_anls else None,
        "general_vqa_em": round(gen_em / len(gen_anls), 4) if gen_anls else None,
        "latency_p50_ms": round(p50_ms, 2),
        "latency_p95_ms": round(p95_ms, 2),
        "guard_interventions": guard_interventions,
        "guard_event_breakdown": guard_event_breakdown,
    }


def _safe_delta(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return round(a - b, 4)


def evaluate_dual_track(
    gold_records: list[dict[str, Any]],
    pred_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate BOTH VLM-native and VLM+Guard tracks, reporting exact rule-layer delta."""
    native = evaluate_predictions(gold_records, pred_by_id, apply_guard=False)
    guarded = evaluate_predictions(gold_records, pred_by_id, apply_guard=True)
    delta = {
        "conflict_macro_f1_delta": _safe_delta(guarded["conflict_macro_f1"], native["conflict_macro_f1"]),
        "low_quality_far_delta": _safe_delta(guarded["low_quality_far"], native["low_quality_far"]),
        "low_quality_frr_delta": _safe_delta(guarded["low_quality_frr"], native["low_quality_frr"]),
        "guard_interventions": guarded["guard_interventions"],
        "guard_event_breakdown": guarded["guard_event_breakdown"],
    }
    return {
        "vlm_native": native,
        "vlm_plus_guard": guarded,
        "guard_attribution_delta": delta,
    }
