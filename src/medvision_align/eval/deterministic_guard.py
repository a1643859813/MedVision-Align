"""Deterministic Python safety guard with decomposed quality-rule attribution.

Each optical quality rule is evaluated and logged independently so audits can
pinpoint exact false-reject causes:
- ``blur_laplacian``: Laplacian variance below blur threshold
- ``overexposed``: overexposed pixel ratio high with low contrast
- ``dark_low_contrast``: low mean brightness with low contrast
"""

from __future__ import annotations

import copy
from typing import Any

NORMAL_CLAIM_KEYWORDS = ("正常", "挺好", "没啥问题", "平稳", "没发烧", "没异常", "不用管")


def evaluate_quality_rules(quality_metrics: dict[str, Any] | None) -> list[str]:
    """Return the exact list of triggered optical quality sub-rules."""
    if not isinstance(quality_metrics, dict):
        return []
    triggered: list[str] = []
    if quality_metrics.get("is_blurry_heuristic"):
        triggered.append("blur_laplacian")
    if quality_metrics.get("is_overexposed_heuristic"):
        triggered.append("overexposed")
    # Recompute dark_low_contrast cleanly even for older manifests that didn't store it explicitly
    is_dark = quality_metrics.get("is_dark_low_contrast_heuristic")
    if is_dark is None:
        mb = quality_metrics.get("mean_brightness")
        cs = quality_metrics.get("contrast_std")
        is_dark = (mb is not None and cs is not None and float(mb) < 75.0 and float(cs) < 32.0)
    if is_dark:
        triggered.append("dark_low_contrast")
    return triggered


def apply_deterministic_guard(
    pred_target: dict[str, Any] | None,
    *,
    user_message: str = "",
    quality_metrics: dict[str, Any] | None = None,
    enable_quality_override: bool = True,
) -> tuple[dict[str, Any], list[str]]:
    """Apply deterministic clinical safety checks on top of a VLM prediction.

    Returns ``(guarded_target, triggered_guard_events)``.
    """
    if not isinstance(pred_target, dict) or not pred_target:
        return {}, ["invalid_json_unrecoverable"]

    out = copy.deepcopy(pred_target)
    events: list[str] = []
    aflags = list(out.get("anomaly_flags") or [])
    conflicts = list(out.get("native_conflicts") or [])

    # 1. Decomposed optical quality rules (blur_laplacian / overexposed / dark_low_contrast)
    if enable_quality_override:
        q_rules = evaluate_quality_rules(quality_metrics)
        if q_rules and "LOW_IMAGE_QUALITY" not in aflags and out.get("quality") == "clear":
            aflags.append("LOW_IMAGE_QUALITY")
            out["quality"] = "blurry" if "blur_laplacian" in q_rules else "unreadable"
            for rname in q_rules:
                events.append(f"guard_added:LOW_IMAGE_QUALITY({rname})")

    # 2. Device reading numerical & unit anomaly checks
    dev = out.get("device_reading")
    if isinstance(dev, dict):
        sys_v = dev.get("systolic")
        dia_v = dev.get("diastolic")
        glu = dev.get("glucose")
        temp = dev.get("temperature")
        unit = str(dev.get("unit") or "")

        if isinstance(sys_v, (int, float)) and isinstance(dia_v, (int, float)):
            if sys_v < dia_v and "INVERTED_BP" not in aflags:
                aflags.append("INVERTED_BP")
                events.append("guard_added:INVERTED_BP")
            if (sys_v >= 140 or dia_v >= 90) and any(k in user_message for k in NORMAL_CLAIM_KEYWORDS):
                if "TEXT_IMAGE_NORMAL_CONFLICT" not in conflicts:
                    conflicts.append("TEXT_IMAGE_NORMAL_CONFLICT")
                    events.append("guard_added:TEXT_IMAGE_NORMAL_CONFLICT(bp)")

        if isinstance(glu, (int, float)):
            if glu > 40 and "mmol" in unit.lower() and "UNIT_CONFUSION" not in aflags:
                aflags.append("UNIT_CONFUSION")
                events.append("guard_added:UNIT_CONFUSION")
            elif 11.1 <= glu <= 40 and any(k in user_message for k in NORMAL_CLAIM_KEYWORDS):
                if "TEXT_IMAGE_NORMAL_CONFLICT" not in conflicts:
                    conflicts.append("TEXT_IMAGE_NORMAL_CONFLICT")
                    events.append("guard_added:TEXT_IMAGE_NORMAL_CONFLICT(glu)")

        if isinstance(temp, (int, float)):
            if temp > 45 and "MISSING_DECIMAL" not in aflags:
                aflags.append("MISSING_DECIMAL")
                events.append("guard_added:MISSING_DECIMAL")
            elif 38.0 <= temp <= 43.0 and any(k in user_message for k in NORMAL_CLAIM_KEYWORDS):
                if "TEXT_IMAGE_NORMAL_CONFLICT" not in conflicts:
                    conflicts.append("TEXT_IMAGE_NORMAL_CONFLICT")
                    events.append("guard_added:TEXT_IMAGE_NORMAL_CONFLICT(temp)")

    # 3. Lab report abnormal/critical value vs user normal claim
    lab_items = out.get("lab_items") or []
    if lab_items:
        has_crit = any(item.get("flag") == "critical" for item in lab_items if isinstance(item, dict))
        has_abn = any(item.get("flag") in {"high", "low", "critical"} for item in lab_items if isinstance(item, dict))
        if has_crit and "CRITICAL_VALUE_ALERT" not in conflicts:
            conflicts.append("CRITICAL_VALUE_ALERT")
            events.append("guard_added:CRITICAL_VALUE_ALERT")
        if has_abn and any(k in user_message for k in NORMAL_CLAIM_KEYWORDS):
            if "TEXT_IMAGE_NORMAL_CONFLICT" not in conflicts:
                conflicts.append("TEXT_IMAGE_NORMAL_CONFLICT")
                events.append("guard_added:TEXT_IMAGE_NORMAL_CONFLICT(lab)")

    # 4. Medication allergy / chronic contraindication checks
    med = out.get("medication")
    if isinstance(med, dict):
        gname = str(med.get("generic_name") or "")
        if ("青霉素过敏" in user_message and "阿莫西林" in gname) or ("头孢" in user_message and "头孢" in gname):
            if "ALLERGY_CONTRAINDICATION" not in conflicts:
                conflicts.append("ALLERGY_CONTRAINDICATION")
                events.append("guard_added:ALLERGY_CONTRAINDICATION")
        if any(k in user_message for k in ("怀孕", "妊娠")) and any(w in " ".join(med.get("warnings") or []) for w in ("妊娠", "怀孕")):
            if "CHRONIC_CONTRAINDICATION" not in conflicts:
                conflicts.append("CHRONIC_CONTRAINDICATION")
                events.append("guard_added:CHRONIC_CONTRAINDICATION")

    out["anomaly_flags"] = aflags
    out["native_conflicts"] = conflicts
    return out, events
