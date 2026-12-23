"""Structured experiment run tracker & ms-swift command builder (Phase 4)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


def load_experiment_matrix(config_path: Path | str) -> dict[str, Any]:
    return yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))


def build_swift_sft_command(
    matrix: dict[str, Any],
    exp_name: str,
    *,
    model_path: str | None = None,
    data_dir: Path | str | None = None,
) -> list[str]:
    """Construct a reproducible ``swift sft`` CLI command for a training experiment."""
    exps = matrix.get("experiments") or {}
    if exp_name not in exps:
        raise ValueError(f"Unknown experiment: {exp_name}. Available: {sorted(exps.keys())}")
    exp = exps[exp_name]
    if not exp.get("train_required", False):
        raise ValueError(f"Experiment {exp_name} is inference-only (train_required=false).")

    defaults = matrix.get("defaults") or {}
    ds_root = Path(data_dir or matrix.get("dataset_dir", "data/full_3600"))
    train_file = ds_root / exp["train_file"]
    val_file = ds_root / exp["val_file"]

    cmd = [
        "swift", "sft",
        "--model", str(model_path or matrix.get("base_model", "Qwen/Qwen2.5-VL-7B-Instruct")),
        "--train_type", "lora",
        "--torch_dtype", str(defaults.get("torch_dtype", "bfloat16")),
        "--quant_bits", str(defaults.get("quant_bits", 4)),
        "--bnb_4bit_quant_type", str(defaults.get("bnb_4bit_quant_type", "nf4")),
        "--freeze_vit", str(defaults.get("freeze_vit", True)).lower(),
        "--freeze_aligner", str(defaults.get("freeze_aligner", True)).lower(),
        "--gradient_checkpointing", str(defaults.get("gradient_checkpointing", True)).lower(),
        "--target_modules", str(defaults.get("lora_target_modules", "all-linear")),
        "--lora_rank", str(exp.get("lora_rank", 16)),
        "--lora_alpha", str(exp.get("lora_alpha", 32)),
        "--lora_dropout", str(exp.get("lora_dropout", 0.05)),
        "--dataset", str(train_file),
        "--val_dataset", str(val_file),
        "--max_length", str(defaults.get("max_length", 1536)),
        "--per_device_train_batch_size", str(defaults.get("per_device_train_batch_size", 1)),
        "--gradient_accumulation_steps", str(defaults.get("gradient_accumulation_steps", 16)),
        "--learning_rate", str(defaults.get("learning_rate", 1e-4)),
        "--num_train_epochs", str(defaults.get("num_train_epochs", 3)),
        "--warmup_ratio", str(defaults.get("warmup_ratio", 0.05)),
        "--lr_scheduler_type", str(defaults.get("lr_scheduler_type", "cosine")),
        "--save_steps", str(defaults.get("save_steps", 50)),
        "--eval_steps", str(defaults.get("eval_steps", 50)),
        "--logging_steps", str(defaults.get("logging_steps", 5)),
        "--seed", str(defaults.get("seed", 42)),
        "--output_dir", str(exp.get("output_dir", f"outputs/{exp_name}")),
    ]
    return cmd


def write_experiment_manifest(
    out_path: Path | str,
    *,
    exp_name: str,
    matrix: dict[str, Any],
    cmd: list[str] | None,
    data_dir: Path | str,
    status: str = "Pending",
    metrics: dict[str, Any] | None = None,
) -> Path:
    """Persist full training/eval reproducibility manifest (params, dataset checksums, VRAM, status)."""
    ds_root = Path(data_dir)
    freeze_file = ds_root / "manifests" / "frozen_test_checksums.json"
    freeze_sha = hashlib.sha256(freeze_file.read_bytes()).hexdigest()[:16] if freeze_file.is_file() else "missing"

    payload = {
        "experiment": exp_name,
        "status": status,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": matrix.get("base_model"),
        "hardware_target": matrix.get("hardware_target"),
        "dataset_dir": str(ds_root),
        "frozen_test_manifest_sha256_prefix": freeze_sha,
        "config": matrix["experiments"][exp_name],
        "defaults": matrix.get("defaults", {}),
        "command": cmd,
        "metrics": metrics or {
            "trainable_params": "Pending",
            "trainable_ratio_pct": "Pending",
            "peak_vram_mib": "Pending",
            "train_runtime_sec": "Pending",
            "samples_per_sec": "Pending",
            "final_train_loss": "Pending",
            "final_val_loss": "Pending",
        },
    }
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return target
