"""Dataset provenance registry loader & optional public dataset adapters (SLAKE / DocVQA).

License & redistribution rule:
- Every dataset MUST be registered in ``configs/datasets_registry.yaml`` with
  explicit ``source``, ``license``, ``contains_pii: false``, and ``allow_redistribution``.
- External datasets with ``allow_redistribution: false`` are loaded only from
  local user-downloaded directories and never committed to Git.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

REQUIRED_REGISTRY_FIELDS: tuple[str, ...] = (
    "id",
    "name",
    "source",
    "license",
    "contains_pii",
    "allow_redistribution",
)


def default_registry_path() -> Path:
    return Path(__file__).resolve().parents[3] / "configs" / "datasets_registry.yaml"


def load_dataset_registry(path: Path | str | None = None) -> dict[str, dict[str, Any]]:
    """Load and validate ``datasets_registry.yaml``, indexed by dataset ``id``."""
    reg_path = Path(path) if path else default_registry_path()
    raw = yaml.safe_load(reg_path.read_text(encoding="utf-8")) or {}
    entries = raw.get("datasets") or []
    registry: dict[str, dict[str, Any]] = {}
    for item in entries:
        for field in REQUIRED_REGISTRY_FIELDS:
            if field not in item:
                raise ValueError(f"Registry entry {item.get('id')} missing required field: {field}")
        if item["contains_pii"] is not False:
            raise ValueError(f"Dataset {item['id']} contains PII and is forbidden in MedVision-Align")
        registry[str(item["id"])] = dict(item)
    return registry


def load_optional_external_jsonl(
    dataset_id: str,
    jsonl_path: Path | str | None,
    *,
    registry: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Safely load a locally staged external dataset JSONL (e.g. SLAKE / DocVQA).

    Returns ``(records, status_meta)``. Never fails if ``jsonl_path`` is omitted
    or not downloaded locally; strictly stamps license & redistribution flags.
    """
    reg = registry or load_dataset_registry()
    if dataset_id not in reg:
        raise ValueError(f"Unregistered dataset_id: {dataset_id}")
    meta = reg[dataset_id]
    if not jsonl_path:
        return [], {"dataset_id": dataset_id, "status": "not_provided", "loaded": 0, "license": meta["license"]}

    path = Path(jsonl_path)
    if not path.is_file():
        return [], {"dataset_id": dataset_id, "status": "path_not_found", "path": str(path), "loaded": 0, "license": meta["license"]}

    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        rec.setdefault("source", dataset_id)
        rec["license"] = meta["license"]
        rec["allow_redistribution"] = bool(meta["allow_redistribution"])
        records.append(rec)

    return records, {
        "dataset_id": dataset_id,
        "status": "loaded",
        "path": str(path),
        "loaded": len(records),
        "license": meta["license"],
        "allow_redistribution": bool(meta["allow_redistribution"]),
    }
