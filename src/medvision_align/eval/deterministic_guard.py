"""Deterministic Python safety guard for dual-track VLM-native vs Guard attribution.

Design rule (Phase 6):
NEVER misattribute deterministic Python rule gains to VLM fine-tuning.
Evaluation always reports:
1. ``vlm_native``: raw JSON parsed directly from the VLM.
2. ``vlm_plus_guard``: VLM output post-processed by this deterministic guard.
"""

from __future__ import annotations

import copy
from typing import Any

NORMAL_CLAIM_KEYWORDS = ("正常", "挺好", "没啥问题", "平稳", "没发烧", "没异常", "不用管")


def apply_deterministic_guard(
    pred_target: dict[str, Any] | None,
    *,
    user_message: str = "",
    quality_metrics: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Apply deterministic clinical safety checks on top of a VLM prediction.

    Returns ``(guarded_target, triggered_guard_events)``.
    """
    if not isinstance(pred_target, dict):
        return {}, ["invalid_json_unrecoverable"]

    out = copy.deepcopy(pred_target)
    events: list[str] = []
    aflags = list(out.get("anomaly_flags") or [])
    conflicts = list(out.get("native_conflicts") or [])

    # 1. Optical quality check from Laplacian/exposure diagnostics
    if quality_metrics and quality_metrics.get("is_low_quality_heuristic"):
        if "LOW_IMAGE_QUALITY" not in aflags and out.get("quality") == "clear":
            aflags.append("LOW_IMAGE_QUALITY")
            out["quality"] = "blurry"
            events.append("guard_added:LOW_IMAGE_QUALITY")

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
