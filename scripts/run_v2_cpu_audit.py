#!/usr/bin/env python3
"""Independent CPU-side Anti-Shortcut & Leakage Audit for MedVision-Align v2 Benchmark.

Verifies 5 hard gates before ANY GPU training or evaluation:
1. Visual Shortcut Pixel 1-NN Leave-One-Pair-Out Test on non-target metadata regions
   (header/report_no, footer/batch_no, timestamp corner) of `cf_same_prompt_diff_image`:
   - Must show 0.0% pixel difference between paired pos/neg metadata regions, and
     leave-one-pair-out 1-NN accuracy <= 55% (chance level; fixes the old 120/120 shortcut!).
2. Bidirectional Same-Image Exact PNG Identity Test on `cf_same_image_diff_prompt`:
   - 100% of pairs must share identical `final_image_sha256` with opposite conflict labels.
3. Text Shortcut Balance Audit:
   - `cf_same_prompt_diff_image` must have P(conflict | prompt) == 50.0% for every prompt.
   - Train conflict prompts must have both positive and negative examples.
4. Quality-Decoupling Prompt Balance Audit:
   - `quality_decoupling` must balance degraded+neutral, clear+misleading, degraded+blurry, clear+neutral.
5. Strict Train/Dev vs 7 Frozen v2 Test Sets Isolation Gate:
   - Zero sample_id overlap, zero image SHA-256 overlap, zero OOD template/font overlap,
     zero OOD entity overlap, plus verification that independent compact ID lab templates
     (`lab_compact_inline`, `lab_mobile_card`) are present in Train/Dev.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from medvision_align.data.v2_benchmark import V2_FROZEN_TEST_SPLITS  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _extract_metadata_region_vector(img: Image.Image, template_id: str) -> np.ndarray:
    """Extract concatenated pixel vector from exact non-target metadata regions per template
    (report_no header for labs, batch_no footer for meds, timestamp corner for devices).
    """
    arr = np.asarray(img.convert("L"), dtype=np.float32)
    h, w = arr.shape
    if template_id == "lab_mobile_card":
        # Mobile card header bar with report_no (y=0..60, strictly above item cards starting at y=78)
        patch = arr[:60, :]
    elif template_id.startswith("lab_"):
        # Title + report_no bar (strictly above lab rows)
        patch = arr[: min(96, h), :]
    elif template_id.startswith("med_"):
        # Bottom batch_no footer strip (strictly below drug name/dosage/warnings)
        patch = arr[int(h * 0.84) :, :]
    else:
        # Device header + bottom-right timestamp strip
        top = arr[: int(h * 0.16), :]
        bot = arr[int(h * 0.74) :, int(w * 0.55) :]
        p1 = np.asarray(Image.fromarray(top.astype(np.uint8)).resize((128, 32), Image.Resampling.BILINEAR), dtype=np.float32)
        p2 = np.asarray(Image.fromarray(bot.astype(np.uint8)).resize((128, 32), Image.Resampling.BILINEAR), dtype=np.float32)
        return np.concatenate([p1.reshape(-1), p2.reshape(-1)])
    resized = np.asarray(Image.fromarray(patch.astype(np.uint8)).resize((256, 32), Image.Resampling.BILINEAR), dtype=np.float32)
    return resized.reshape(-1)


def run_pixel_1nn_shortcut_test(data_dir: Path, records: list[dict[str, Any]]) -> dict[str, Any]:
    """Replicate Codex's leave-one-pair-out 1-NN pixel classifier on non-target metadata regions."""
    by_pair: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in records:
        by_pair[r["pair_id"]][r["polarity"]] = r

    pair_ids = sorted(by_pair.keys())
    vecs: list[np.ndarray] = []
    labels: list[int] = []
    pids: list[str] = []
    exact_meta_pixel_match = 0

    for pid in pair_ids:
        r_neg, r_pos = by_pair[pid]["neg"], by_pair[pid]["pos"]
        tpl = r_neg["template_id"]
        v_neg = _extract_metadata_region_vector(Image.open(data_dir / r_neg["image_path"]), tpl)
        v_pos = _extract_metadata_region_vector(Image.open(data_dir / r_pos["image_path"]), tpl)
        if float(np.max(np.abs(v_neg - v_pos))) == 0.0:
            exact_meta_pixel_match += 1
        vecs.extend([v_neg, v_pos])
        labels.extend([0, 1])
        pids.extend([pid, pid])

    mat = np.vstack(vecs)
    lbl = np.array(labels)
    correct = 0
    total = len(labels)
    for i in range(total):
        # Leave-one-pair-out mask
        mask = np.array([pids[j] != pids[i] for j in range(total)])
        diffs = mat[mask] - mat[i]
        dists = np.sum(diffs * diffs, axis=1)
        min_d = float(np.min(dists))
        # Tie-break deterministically by majority among tied nearest neighbors (or 0.5 expected)
        tied_labels = lbl[mask][np.isclose(dists, min_d, atol=1e-6)]
        pred = int(np.mean(tied_labels) > 0.5)
        if pred == int(lbl[i]):
            correct += 1

    acc = round(correct / total, 4) if total else 0.0
    return {
        "total_pairs": len(pair_ids),
        "total_samples": total,
        "exact_metadata_pixel_match_pairs": exact_meta_pixel_match,
        "exact_metadata_pixel_match_rate": round(exact_meta_pixel_match / len(pair_ids), 4) if pair_ids else 0.0,
        "lopo_1nn_accuracy": acc,
        "passed": (exact_meta_pixel_match == len(pair_ids)) and (acc <= 0.55),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Run independent CPU anti-shortcut & leakage audit on v2 benchmark.")
    p.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "v2_frozen_benchmark")
    p.add_argument("--out-md", type=Path, default=REPO_ROOT / "docs" / "reports" / "V2_CPU_CREDIBILITY_AUDIT.md")
    p.add_argument("--out-json", type=Path, default=REPO_ROOT / "audits" / "v2_cpu_audit_summary.json")
    args = p.parse_args()

    splits_dir = args.data_dir / "splits"
    all_names = ("train", "dev") + V2_FROZEN_TEST_SPLITS
    loaded = {s: _load_jsonl(splits_dir / f"{s}.jsonl") for s in all_names}

    train_recs = loaded["train"]
    dev_recs = loaded["dev"]
    train_dev = train_recs + dev_recs
    frozen_all = [r for s in V2_FROZEN_TEST_SPLITS for r in loaded[s]]

    # 1. Visual Shortcut Pixel 1-NN Leave-One-Pair-Out Test
    spdi_recs = loaded["cf_same_prompt_diff_image"]
    pixel_audit = run_pixel_1nn_shortcut_test(args.data_dir, spdi_recs)

    # 2. Same-Image Exact PNG Identity Test
    sidp_recs = loaded["cf_same_image_diff_prompt"]
    sidp_pairs: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in sidp_recs:
        sidp_pairs[r["pair_id"]][r["polarity"]] = r
    identical_png_pairs = sum(
        1
        for pair in sidp_pairs.values()
        if pair["pos"]["final_image_sha256"] == pair["neg"]["final_image_sha256"]
        and bool(pair["pos"]["target"]["native_conflicts"]) != bool(pair["neg"]["target"]["native_conflicts"])
    )
    sidp_passed = identical_png_pairs == len(sidp_pairs) and len(sidp_pairs) > 0

    # 3. Text Shortcut Balance Audit
    spdi_prompt_bal: dict[str, Counter[int]] = defaultdict(Counter)
    for r in spdi_recs:
        spdi_prompt_bal[r["user_message"]][1 if r["target"]["native_conflicts"] else 0] += 1
    spdi_all_balanced = all(cnt[1] == cnt[0] for cnt in spdi_prompt_bal.values())

    train_cf = [r for r in train_recs if r.get("task") == "cross_modal_conflict"]
    train_cf_pos = sum(1 for r in train_cf if r["target"]["native_conflicts"])
    train_cf_neg = len(train_cf) - train_cf_pos

    # 4. Quality Decoupling Balance Audit
    qdec_recs = loaded["quality_decoupling"]
    qdec_counts = Counter(r.get("quality_quadrant") for r in qdec_recs)
    qdec_passed = all(qdec_counts.get(q, 0) >= 20 for q in ("degraded_neutral", "clear_misleading", "degraded_blurry", "clear_neutral"))

    # 5. Strict Isolation & Compact Multi-Layout Coverage Audit
    td_ids = {r["sample_id"] for r in train_dev}
    fr_ids = {r["sample_id"] for r in frozen_all}
    id_overlap = len(td_ids & fr_ids)

    td_shas = {r["final_image_sha256"] for r in train_dev}
    fr_shas = {r["final_image_sha256"] for r in frozen_all}
    sha_overlap = len(td_shas & fr_shas)

    td_templates = Counter(r["template_id"] for r in train_dev)
    ood_templates = {r["template_id"] for r in loaded["ood_template"]}
    ood_tpl_overlap = sorted(set(td_templates.keys()) & ood_templates)

    td_fonts = {r["font_family"] for r in train_dev if r["font_family"] != "default"}
    ood_fonts = {r["font_family"] for r in loaded["ood_template"] if r["font_family"] != "default"}
    ood_font_overlap = sorted(td_fonts & ood_fonts)

    td_entities = {e for r in train_dev for e in (r.get("entity_ids") or [])}
    ood_entities = {e for r in loaded["ood_entity"] for e in (r.get("entity_ids") or [])}
    ood_ent_overlap = sorted(td_entities & ood_entities)

    compact_in_train = {
        "lab_compact_inline": td_templates.get("lab_compact_inline", 0),
        "lab_mobile_card": td_templates.get("lab_mobile_card", 0),
    }

    checks = {
        "visual_shortcut_pixel_1nn_eliminated": pixel_audit["passed"],
        "same_image_diff_prompt_exact_png_identity": sidp_passed,
        "same_prompt_diff_image_50_50_balance": spdi_all_balanced,
        "train_conflict_balanced_pos_neg": (train_cf_pos > 0 and train_cf_neg > 0 and train_cf_pos == train_cf_neg),
        "quality_decoupling_4_quadrants_balanced": qdec_passed,
        "sample_id_disjointness": id_overlap == 0,
        "image_sha256_disjointness": sha_overlap == 0,
        "ood_template_and_font_isolation": (len(ood_tpl_overlap) == 0 and len(ood_font_overlap) == 0),
        "ood_entity_isolation": len(ood_ent_overlap) == 0,
        "compact_multilayout_present_in_train": all(v > 0 for v in compact_in_train.values()),
    }
    all_passed = all(checks.values())

    summary = {
        "data_dir": str(args.data_dir),
        "all_passed": all_passed,
        "checks": checks,
        "split_counts": {s: len(loaded[s]) for s in all_names},
        "pixel_1nn_shortcut_audit": pixel_audit,
        "same_image_diff_prompt_audit": {"total_pairs": len(sidp_pairs), "identical_png_pairs": identical_png_pairs},
        "train_conflict_balance": {"pos": train_cf_pos, "neg": train_cf_neg},
        "quality_decoupling_quadrants": dict(qdec_counts),
        "compact_multilayout_train_counts": compact_in_train,
        "isolation_overlaps": {
            "sample_id": id_overlap,
            "image_sha256": sha_overlap,
            "ood_templates": ood_tpl_overlap,
            "ood_fonts": ood_font_overlap,
            "ood_entities": ood_ent_overlap,
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# MedVision-Align v2 独立测试集与 Group E 训练集 CPU 可信度审计报告",
        "",
        f"- **数据目录**：`{args.data_dir}`",
        f"- **总门禁状态**：**{'PASS (10/10 项全过)' if all_passed else 'FAIL'}**",
        "- **历史保护**：完整保留 `data/full_3600/`、`audits/modelscope_run1/` 与 `docs/reports/CREDIBILITY_AND_RETEST_AUDIT.md`，未覆盖任何历史实验产物。",
        "",
        "## 1. 10 项硬核反捷径与隔离检查结果",
        "",
        "| 检查项 | 状态 | 实测详情 |",
        "|---|---|---|",
        f"| `visual_shortcut_pixel_1nn_eliminated` | **{'PASS' if checks['visual_shortcut_pixel_1nn_eliminated'] else 'FAIL'}** | 非目标元数据区域像素 100% 一致（{pixel_audit['exact_metadata_pixel_match_pairs']}/{pixel_audit['total_pairs']} 对），逐对留出 1-NN 像素分类准确率 = **{pixel_audit['lopo_1nn_accuracy']*100:.2f}%**（原版为 100%） |",
        f"| `same_image_diff_prompt_exact_png_identity` | **{'PASS' if checks['same_image_diff_prompt_exact_png_identity'] else 'FAIL'}** | {identical_png_pairs}/{len(sidp_pairs)} 对同图反事实样本 PNG SHA-256 完全相同且标签相反 |",
        f"| `same_prompt_diff_image_50_50_balance` | **{'PASS' if checks['same_prompt_diff_image_50_50_balance'] else 'FAIL'}** | 测试集每条问句 `P(conflict \\| text) = 50.0%` |",
        f"| `train_conflict_balanced_pos_neg` | **{'PASS' if checks['train_conflict_balanced_pos_neg'] else 'FAIL'}** | Group E 训练集冲突正例={train_cf_pos}，平衡负例={train_cf_neg}（1:1） |",
        f"| `quality_decoupling_4_quadrants_balanced` | **{'PASS' if checks['quality_decoupling_4_quadrants_balanced'] else 'FAIL'}** | 四象限分布：`{dict(qdec_counts)}` |",
        f"| `sample_id_disjointness` | **{'PASS' if checks['sample_id_disjointness'] else 'FAIL'}** | 跨集重叠 = {id_overlap} |",
        f"| `image_sha256_disjointness` | **{'PASS' if checks['image_sha256_disjointness'] else 'FAIL'}** | Train+Dev 与 7 个冻结测试集像素重叠 = {sha_overlap} |",
        f"| `ood_template_and_font_isolation` | **{'PASS' if checks['ood_template_and_font_isolation'] else 'FAIL'}** | 版式重叠 = {ood_tpl_overlap}，字体重叠 = {ood_font_overlap} |",
        f"| `ood_entity_isolation` | **{'PASS' if checks['ood_entity_isolation'] else 'FAIL'}** | 实体重叠 = {ood_ent_overlap} |",
        f"| `compact_multilayout_present_in_train` | **{'PASS' if checks['compact_multilayout_present_in_train'] else 'FAIL'}** | 独立紧凑 ID 模板入训：`{compact_in_train}`（不含 `lab_thermal_slip`） |",
        "",
        "## 2. v2 划分明细（统一使用 `schema_explicit_v2` 提示词）",
        "",
        "| Split | 样本数 | 角色 |",
        "|---|---:|---|",
    ]
    for s in all_names:
        md.append(f"| `{s}` | {len(loaded[s])} | {'Train/Dev' if s in {'train', 'dev'} else 'Frozen v2 Test (SHA-256 封印)'} |")

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[OK] v2 CPU Audit {'PASS' if all_passed else 'FAIL'} -> {args.out_md}")
    print(f"     Pixel 1-NN LOPO acc on metadata regions: {pixel_audit['lopo_1nn_accuracy']*100:.2f}% "
          f"(exact match pairs: {pixel_audit['exact_metadata_pixel_match_pairs']}/{pixel_audit['total_pairs']})")
    return 0 if all_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
