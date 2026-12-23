"""Strict JSON Schema & provenance metadata validation for MedVision-Align."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

REQUIRED_PROVENANCE_KEYS: tuple[str, ...] = (
    "sample_id",
    "task",
    "source",
    "license",
    "template_id",
    "entity_ids",
    "seed",
)


def default_schema_path() -> Path:
    return Path(__file__).resolve().parents[3] / "configs" / "schema" / "medical_doc_v1.schema.json"


def load_target_validator(schema_path: Path | str | None = None) -> Draft202012Validator:
    path = Path(schema_path) if schema_path else default_schema_path()
    schema = json.loads(path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def validate_record(
    record: dict[str, Any],
    validator: Draft202012Validator | None = None,
) -> list[str]:
    """Validate both provenance metadata and target JSON Schema. Returns list of error strings."""
    v = validator or load_target_validator()
    errors: list[str] = []
    for key in REQUIRED_PROVENANCE_KEYS:
        if key not in record or record[key] is None or record[key] == "":
            errors.append(f"missing_provenance:{key}")
    target = record.get("target")
    if not isinstance(target, dict):
        errors.append("target_not_object")
        return errors
    for err in sorted(v.iter_errors(target), key=lambda e: list(e.path)):
        loc = ".".join(str(p) for p in err.path) or "<root>"
        errors.append(f"schema:{loc}:{err.message}")
    return errors


def validate_dataset(
    records: list[dict[str, Any]],
    schema_path: Path | str | None = None,
) -> dict[str, Any]:
    """Validate all records in a dataset and return a structured report."""
    validator = load_target_validator(schema_path)
    error_items: list[dict[str, Any]] = []
    for rec in records:
        errs = validate_record(rec, validator)
        if errs:
            error_items.append({"sample_id": rec.get("sample_id"), "errors": errs})
    valid_count = len(records) - len(error_items)
    return {
        "total": len(records),
        "valid": valid_count,
        "invalid": len(error_items),
        "pass_rate": round(valid_count / len(records), 4) if records else 1.0,
        "errors": error_items[:50],
    }
