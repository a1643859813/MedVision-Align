"""Strict group-first Train / Dev / 6x Frozen Test splitter and post-split augmenter.

Anti-leakage invariant:
1. All deduplication clustering (`dup_cluster_id`) and OOD holdout routing happen
   strictly BEFORE any physical augmentation or image rendering to disk.
2. All 6 frozen test sets (`id_test`, `ood_template`, `ood_entity`, `robustness`,
   `cross_modal_conflict`, `general_vqa`) are sealed with SHA-256 checksums.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from PIL import Image

from .augmentations import MILD_AUGMENTATIONS, apply_augmentation
from .dedup import compute_image_sha256, compute_phash
from .quality_metrics import compute_quality_metrics

FROZEN_TEST_SPLITS: tuple[str, ...] = (
    "id_test",
    "ood_template",
    "ood_entity",
    "robustness",
    "cross_modal_conflict",
    "general_vqa",
)

ALL_SPLITS: tuple[str, ...] = ("train", "dev") + FROZEN_TEST_SPLITS

SYSTEM_PROMPT_V1 = (
    "你是严谨的医疗文档多模态解析助手。请仅根据图片与用户陈述输出严格合法的 JSON，"
    "包含 image_type、quality、confidence、summary、lab_items、medication、device_reading、"
    "native_conflicts、anomaly_flags、raw_warnings 字段。"
    "若图像模糊、反光或关键区域被遮挡，必须标记 quality 为 blurry/occluded/unreadable "
    "并在 anomaly_flags 中包含 LOW_IMAGE_QUALITY，严禁猜测数值。"
    "若图像光学清晰但数值或单位存在异常（如高低压倒置、小数点缺失、单位错标），"
    "必须保持 quality=clear 并如实提取原值，同时在 anomaly_flags 中标注对应异常。"
)


def _split_clusters(
    records: list[dict[str, Any]],
    ratios: tuple[float, float, float],
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split records by `dup_cluster_id` into 3 buckets without breaking any cluster."""
    by_cluster: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_cluster.setdefault(rec["dup_cluster_id"], []).append(rec)

    clusters = list(by_cluster.values())
    rng.shuffle(clusters)

    total = len(records)
    t_train = int(round(total * ratios[0]))
    t_dev = int(round(total * ratios[1]))

    b_train: list[dict[str, Any]] = []
    b_dev: list[dict[str, Any]] = []
    b_test: list[dict[str, Any]] = []

    for clu in clusters:
        if len(b_test) == 0 and ratios[2] > 0:
            b_test.extend(clu)
        elif len(b_dev) == 0 and ratios[1] > 0:
            b_dev.extend(clu)
        elif len(b_train) < t_train:
            b_train.extend(clu)
        elif len(b_dev) < t_dev:
            b_dev.extend(clu)
        else:
            b_test.extend(clu)
    return b_train, b_dev, b_test


def assign_group_first_splits(
    records: list[dict[str, Any]],
    *,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Assign deduplicated records into Train, Dev, and 6 frozen Test splits.

    Only records with ``dedup_keep=True`` enter the splits.
    """
    rng = random.Random(seed)
    kept = [r for r in records if r.get("dedup_keep", True)]

    buckets: dict[str, list[dict[str, Any]]] = {s: [] for s in ALL_SPLITS}

    ood_tpl: list[dict[str, Any]] = []
    ood_ent: list[dict[str, Any]] = []
    general: list[dict[str, Any]] = []
    conflict: list[dict[str, Any]] = []
    lowq: list[dict[str, Any]] = []
    clean_id: list[dict[str, Any]] = []

    for rec in kept:
        if rec.get("is_ood_template"):
            ood_tpl.append(rec)
        elif rec.get("is_ood_entity"):
            ood_ent.append(rec)
        elif rec.get("task") == "general_vqa":
            general.append(rec)
        elif rec.get("task") == "cross_modal_conflict":
            conflict.append(rec)
        elif rec.get("task") == "low_quality_reject":
            lowq.append(rec)
        else:
            clean_id.append(rec)

    # 1. Strict OOD holdouts -> 100% frozen test sets
    buckets["ood_template"].extend(ood_tpl)
    buckets["ood_entity"].extend(ood_ent)

    # 2. General VQA -> keep ~50% in frozen general_vqa test, rest in train/dev for general-mix experiments
    g_tr, g_dv, g_te = _split_clusters(general, (0.35, 0.15, 0.50), rng)
    buckets["train"].extend(g_tr)
    buckets["dev"].extend(g_dv)
    buckets["general_vqa"].extend(g_te)

    # 3. Cross-modal conflict -> train/dev + frozen cross_modal_conflict test
    c_tr, c_dv, c_te = _split_clusters(conflict, (0.50, 0.15, 0.35), rng)
    buckets["train"].extend(c_tr)
    buckets["dev"].extend(c_dv)
    buckets["cross_modal_conflict"].extend(c_te)

    # 4. Low-quality reject -> train/dev (teaches rejection!) + frozen robustness test
    l_tr, l_dv, l_te = _split_clusters(lowq, (0.50, 0.15, 0.35), rng)
    buckets["train"].extend(l_tr)
    buckets["dev"].extend(l_dv)
    buckets["robustness"].extend(l_te)

    # 5. Clean ID medical tasks (stratified by task to guarantee balanced coverage)
    by_task: dict[str, list[dict[str, Any]]] = {}
    for rec in clean_id:
        by_task.setdefault(rec["task"], []).append(rec)
    for task_name in sorted(by_task.keys()):
        t_tr, t_dv, t_te = _split_clusters(by_task[task_name], (0.70, 0.15, 0.15), rng)
        buckets["train"].extend(t_tr)
        buckets["dev"].extend(t_dv)
        buckets["id_test"].extend(t_te)

    for split_name, items in buckets.items():
        for rec in items:
            rec["split"] = split_name
    return buckets


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def materialize_splits(
    split_buckets: dict[str, list[dict[str, Any]]],
    clean_images_by_id: dict[str, Image.Image],
    out_dir: Path | str,
    *,
    seed: int = 42,
    quality_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply post-split augmentations, write PNGs, JSONL splits, ms-swift SFT files, and freeze checksums."""
    root = Path(out_dir)
    img_root = root / "images"
    splits_dir = root / "splits"
    sft_dir = root / "sft"
    manifests_dir = root / "manifests"
    for d in (img_root, splits_dir, sft_dir, manifests_dir):
        d.mkdir(parents=True, exist_ok=True)

    q_cfg = quality_cfg or {}
    rng = random.Random(seed + 1009)
    split_counts: dict[str, int] = {}
    frozen_checksums: dict[str, dict[str, Any]] = {}

    for split_name in ALL_SPLITS:
        items = split_buckets.get(split_name, [])
        split_img_dir = img_root / split_name
        split_img_dir.mkdir(parents=True, exist_ok=True)

        jsonl_lines: list[str] = []
        sft_lines: list[str] = []

        for rec in items:
            sid = rec["sample_id"]
            base_img = clean_images_by_id[sid]
            intended = rec.get("intended_degradation", "none")

            if intended and intended != "none":
                aug_name = intended
            elif split_name == "train" and rng.random() < 0.45:
                aug_name = rng.choice(MILD_AUGMENTATIONS[1:])
            elif split_name in {"dev", "id_test", "ood_template", "ood_entity", "cross_modal_conflict"} and rng.random() < 0.25:
                aug_name = rng.choice(MILD_AUGMENTATIONS[1:])
            else:
                aug_name = "none"

            aug_seed = int(rec.get("seed", seed)) ^ 0x5A5A
            final_img, aug_params = apply_augmentation(base_img, aug_name, seed=aug_seed)

            rel_img_path = f"images/{split_name}/{sid}.png"
            abs_img_path = root / rel_img_path
            final_img.save(abs_img_path, format="PNG")

            q_metrics = compute_quality_metrics(
                final_img,
                laplacian_blur_threshold=float(q_cfg.get("laplacian_blur_threshold", 85.0)),
                overexposed_pixel_threshold=int(q_cfg.get("overexposed_pixel_threshold", 245)),
                overexposed_ratio_threshold=float(q_cfg.get("overexposed_ratio_threshold", 0.35)),
            )

            out_rec = {k: v for k, v in rec.items() if k not in {"render_spec", "font_path"}}
            out_rec["image_path"] = rel_img_path
            out_rec["augmentation_origin"] = sid
            out_rec["augmentation_params"] = aug_params
            out_rec["final_image_sha256"] = compute_image_sha256(final_img)
            out_rec["final_phash"] = compute_phash(final_img)
            out_rec["quality_metrics"] = q_metrics

            jsonl_lines.append(json.dumps(out_rec, ensure_ascii=False))

            if split_name in {"train", "dev"}:
                sft_entry = {
                    "id": sid,
                    "images": [rel_img_path],
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT_V1},
                        {"role": "user", "content": f"<image>\n{rec['user_message']}"},
                        {"role": "assistant", "content": json.dumps(rec["target"], ensure_ascii=False)},
                    ],
                    "meta": {
                        "task": rec["task"],
                        "template_id": rec["template_id"],
                        "dup_cluster_id": rec["dup_cluster_id"],
                    },
                }
                sft_lines.append(json.dumps(sft_entry, ensure_ascii=False))

        split_file = splits_dir / f"{split_name}.jsonl"
        split_file.write_text("\n".join(jsonl_lines) + ("\n" if jsonl_lines else ""), encoding="utf-8")
        split_counts[split_name] = len(items)

        if split_name in {"train", "dev"}:
            sft_file = sft_dir / f"{split_name}_ms_swift.jsonl"
            sft_file.write_text("\n".join(sft_lines) + ("\n" if sft_lines else ""), encoding="utf-8")

        if split_name in FROZEN_TEST_SPLITS:
            frozen_checksums[split_name] = {
                "file": f"splits/{split_name}.jsonl",
                "count": len(items),
                "sha256": _sha256_file(split_file),
            }

    freeze_path = manifests_dir / "frozen_test_checksums.json"
    freeze_path.write_text(json.dumps(frozen_checksums, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "split_counts": split_counts,
        "frozen_test_checksums": frozen_checksums,
        "freeze_manifest_path": str(freeze_path),
    }
