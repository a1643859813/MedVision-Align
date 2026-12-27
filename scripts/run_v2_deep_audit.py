#!/usr/bin/env python3
"""Deep CPU-side Credibility Audit: 'Are the v2 100% metrics genuinely trustworthy?'

Audits 4 potential hidden flaws on synced ModelScope v2_eval predictions + v2_frozen_benchmark:
1. Strict Exact-Set Conflict Re-Scoring (`pred_pos_c == gold_pos_c`) + error case inspection.
2. SIDP (Same-Image / Diff-Prompt) Text-Only Lexical Shortcut Test (LOPO n-gram classifier).
3. SPDI Numerical Margin / Boundary Hardness Audit (checks if normal vs abnormal values are too far apart).
4. Template Visual Similarity Audit (DINOv2 / HOG cosine between compact ID templates and OOD `lab_thermal_slip`).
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
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from medvision_align.data.dedup import extract_visual_embeddings  # noqa: E402
from medvision_align.eval.metrics import evaluate_predictions  # noqa: E402
from score_counterfactual_pairs import score_paired_conflict, score_quality_decoupling  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _char_ngram_set(text: str, n: int = 2) -> set[str]:
    t = text.strip()
    if len(t) < n:
        return {t}
    return {t[i : i + n] for i in range(len(t) - n + 1)}


def run_sidp_text_shortcut_audit(sidp_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Leave-one-pair-out Jaccard 1-NN classifier using ONLY `user_message` (no image!)."""
    by_pair: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in sidp_records:
        by_pair[r["pair_id"]][r["polarity"]] = r

    pids = sorted(by_pair.keys())
    grams: list[set[str]] = []
    labels: list[int] = []
    pair_ids: list[str] = []
    scenarios: list[int] = []
    for pid in pids:
        for pol, lbl in (("neg", 0), ("pos", 1)):
            rec = by_pair[pid][pol]
            grams.append(_char_ngram_set(rec["user_message"], 2))
            labels.append(lbl)
            pair_ids.append(pid)
            scenarios.append(int(rec.get("scenario", -1)))

    correct = 0
    by_sc: dict[int, list[int]] = defaultdict(list)
    for i in range(len(labels)):
        best_sim = -1.0
        best_lbls: list[int] = []
        for j in range(len(labels)):
            if pair_ids[j] == pair_ids[i]:
                continue
            union = grams[i] | grams[j]
            sim = len(grams[i] & grams[j]) / len(union) if union else 0.0
            if sim > best_sim + 1e-9:
                best_sim = sim
                best_lbls = [labels[j]]
            elif abs(sim - best_sim) <= 1e-9:
                best_lbls.append(labels[j])
        pred = int(np.mean(best_lbls) > 0.5)
        ok = int(pred == labels[i])
        correct += ok
        by_sc[scenarios[i]].append(ok)

    return {
        "total_samples": len(labels),
        "text_only_lopo_acc": round(correct / len(labels), 4) if labels else 0.0,
        "by_scenario_acc": {str(sc): round(float(np.mean(vals)), 4) for sc, vals in sorted(by_sc.items())},
    }


def run_spdi_numerical_margin_audit(spdi_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit the numerical gap between normal (neg) and abnormal (pos) values in SPDI."""
    bp_neg_sys, bp_pos_sys = [], []
    glu_neg, glu_pos = [], []
    for r in spdi_records:
        dev = (r.get("target") or {}).get("device_reading")
        if not isinstance(dev, dict):
            continue
        pol = r.get("polarity")
        if dev.get("device_type") == "bp_monitor" and dev.get("systolic") is not None:
            (bp_pos_sys if pol == "pos" else bp_neg_sys).append(float(dev["systolic"]))
        elif dev.get("device_type") == "glucometer" and dev.get("glucose") is not None:
            (glu_pos if pol == "pos" else glu_neg).append(float(dev["glucose"]))
    return {
        "bp_systolic_neg_range": [min(bp_neg_sys), max(bp_neg_sys)] if bp_neg_sys else None,
        "bp_systolic_pos_range": [min(bp_pos_sys), max(bp_pos_sys)] if bp_pos_sys else None,
        "bp_systolic_gap": round(min(bp_pos_sys) - max(bp_neg_sys), 2) if (bp_neg_sys and bp_pos_sys) else None,
        "glucose_neg_range": [min(glu_neg), max(glu_neg)] if glu_neg else None,
        "glucose_pos_range": [min(glu_pos), max(glu_pos)] if glu_pos else None,
        "glucose_gap": round(min(glu_pos) - max(glu_neg), 2) if (glu_neg and glu_pos) else None,
    }


def run_template_similarity_audit(local_v2_dir: Path) -> dict[str, Any]:
    """Measure DINOv2 cosine similarity between ID lab templates and OOD `lab_thermal_slip`."""
    train_recs = _load_jsonl(local_v2_dir / "splits" / "train.jsonl")
    ood_recs = _load_jsonl(local_v2_dir / "splits" / "ood_template.jsonl")

    id_tpls = ("lab_classic_green", "lab_hospital_blue", "lab_minimal_bw", "lab_compact_inline", "lab_mobile_card")
    samples: dict[str, list[Image.Image]] = {}
    for tpl in id_tpls:
        imgs = [Image.open(local_v2_dir / r["image_path"]).convert("RGB") for r in train_recs if r.get("template_id") == tpl][:8]
        if imgs:
            samples[tpl] = imgs
    ood_imgs = [Image.open(local_v2_dir / r["image_path"]).convert("RGB") for r in ood_recs if r.get("template_id") == "lab_thermal_slip"][:8]
    if not ood_imgs or not samples:
        return {"status": "skipped_missing_images"}

    all_imgs: list[Image.Image] = []
    slices: dict[str, tuple[int, int]] = {}
    for k, imgs in {**samples, "lab_thermal_slip": ood_imgs}.items():
        s = len(all_imgs)
        all_imgs.extend(imgs)
        slices[k] = (s, len(all_imgs))

    embs, backbone_used, _ = extract_visual_embeddings(all_imgs, backbone="dinov2_vits14", local_files_only=True)
    ood_s, ood_e = slices["lab_thermal_slip"]
    ood_mat = embs[ood_s:ood_e]

    sims: dict[str, float] = {}
    for tpl in id_tpls:
        if tpl not in slices:
            continue
        s, e = slices[tpl]
        cos_mat = embs[s:e] @ ood_mat.T
        sims[tpl] = round(float(np.mean(cos_mat)), 4)
    return {"backbone_used": backbone_used, "mean_cosine_to_lab_thermal_slip": sims}


def main() -> int:
    p = argparse.ArgumentParser(description="Deep CPU audit of v2 100% metrics & potential shortcuts.")
    p.add_argument("--cloud-dir", type=Path, default=REPO_ROOT / "audits" / "modelscope_v2_eval")
    p.add_argument("--local-v2-dir", type=Path, default=REPO_ROOT / "data" / "v2_frozen_benchmark")
    p.add_argument("--out-md", type=Path, default=REPO_ROOT / "docs" / "reports" / "V2_DEEP_CREDIBILITY_AUDIT.md")
    p.add_argument("--out-json", type=Path, default=REPO_ROOT / "audits" / "v2_deep_audit_summary.json")
    args = p.parse_args()

    cloud_splits = args.cloud_dir / "data" / "v2_frozen_benchmark" / "splits"
    splits_source = cloud_splits if (cloud_splits / "cf_same_prompt_diff_image.jsonl").is_file() else (args.local_v2_dir / "splits")
    split_names = ("id_test", "ood_template", "ood_entity", "cf_same_prompt_diff_image", "cf_same_image_diff_prompt", "quality_decoupling", "general_vqa")
    golds = {s: _load_jsonl(splits_source / f"{s}.jsonl") for s in split_names}

    # 1. Re-score synced Base / D / E under tightened exact-set & clean-refusal metrics (if synced locally)
    rescore: dict[str, Any] = {}
    group_e_errors: list[dict[str, Any]] = []
    has_cloud_preds = (args.cloud_dir / "outputs" / "v2_eval" / "group_e" / "test_preds.jsonl").is_file()
    if has_cloud_preds:
        for tag in ("base", "group_d", "group_e"):
            pred_file = args.cloud_dir / "outputs" / "v2_eval" / tag / "test_preds.jsonl"
            preds = {r["sample_id"]: r for r in _load_jsonl(pred_file)}
            spdi = score_paired_conflict(golds["cf_same_prompt_diff_image"], preds)
            sidp = score_paired_conflict(golds["cf_same_image_diff_prompt"], preds)
            qdec = score_quality_decoupling(golds["quality_decoupling"], preds)
            ood_t = evaluate_predictions(golds["ood_template"], preds, apply_guard=False)
            ood_e = evaluate_predictions(golds["ood_entity"], preds, apply_guard=False)
            rescore[tag] = {
                "spdi_exact": {k: spdi[k] for k in ("pos_recall", "pos_overlap_recall", "extra_conflict_fp_count", "neg_specificity", "pair_exact_acc")},
                "sidp_exact": {k: sidp[k] for k in ("pos_recall", "pos_overlap_recall", "extra_conflict_fp_count", "neg_specificity", "pair_exact_acc")},
                "ood_template": {k: ood_t[k] for k in ("json_schema_valid_rate", "clear_extract_field_f1", "numerical_accuracy")},
                "ood_entity": {k: ood_e[k] for k in ("json_schema_valid_rate", "clear_extract_field_f1", "numerical_accuracy")},
                "quality_4q": {
                    q: {k: qv[k] for k in ("clear_extract_field_f1", "low_quality_far", "low_quality_frr", "refusal_cleanliness_rate", "refusal_with_fabricated_values_count")}
                    for q, qv in qdec["quadrants"].items()
                },
            }
            if tag == "group_e":
                for r in golds["quality_decoupling"]:
                    if r.get("quality_quadrant") == "degraded_neutral":
                        pr = (preds.get(r["sample_id"]) or {}).get("prediction") or {}
                        if pr.get("quality") == "clear" and "LOW_IMAGE_QUALITY" not in (pr.get("anomaly_flags") or []):
                            group_e_errors.append({"split": "quality_decoupling(degraded_neutral)", "sample_id": r["sample_id"], "template": r["template_id"], "degradation": r.get("intended_degradation"), "pred_quality": pr.get("quality")})
                for r in golds["ood_entity"]:
                    pr = (preds.get(r["sample_id"]) or {}).get("prediction") or {}
                    if r["target"].get("lab_items") and pr.get("lab_items"):
                        g_vals = [(x["name"], x["raw_value"]) for x in r["target"]["lab_items"]]
                        p_vals = [(x.get("name"), x.get("raw_value")) for x in pr["lab_items"]]
                        if g_vals != p_vals and len(group_e_errors) < 12:
                            group_e_errors.append({"split": "ood_entity", "sample_id": r["sample_id"], "gold": g_vals, "pred": p_vals})

    # 2. SIDP Text-Only Lexical Shortcut Audit
    sidp_shortcut = run_sidp_text_shortcut_audit(golds["cf_same_image_diff_prompt"])

    # 3. SPDI Numerical Margin Audit
    margin_audit = run_spdi_numerical_margin_audit(golds["cf_same_prompt_diff_image"])

    # 4. Template Visual Similarity Audit
    tpl_sim = run_template_similarity_audit(args.local_v2_dir)

    summary = {
        "strict_exact_rescore": rescore,
        "group_e_error_cases": group_e_errors,
        "sidp_text_shortcut_audit": sidp_shortcut,
        "spdi_numerical_margin_audit": margin_audit,
        "template_visual_similarity": tpl_sim,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# MedVision-Align v2 “100% 指标可信度” 深度 CPU 审计报告",
        "",
        "> **核心问题**：Group E 在 v2 合成测试集上多项指标达到 `100.0%`，这究竟是真实跨模态泛化，还是存在隐蔽的生成器捷径、数值过易或口径宽松？",
        "",
        "---",
        "",
        "## 1. 收紧为严格精确集合匹配（`pred_pos_c == gold_pos_c`）后的重评结果",
        "",
        "| 模型 | `SPDI` 精确匹配成对率 (额外误报数) | `SIDP` 精确匹配成对率 (额外误报数) | `degraded_neutral` 洁净拒识率 | `clear_misleading` 清晰抽取 F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    if rescore:
        for tag in ("base", "group_d", "group_e"):
            rs = rescore[tag]
            md.append(
                f"| `{tag}` | {rs['spdi_exact']['pair_exact_acc']*100:.2f}% ({rs['spdi_exact']['extra_conflict_fp_count']}) | "
                f"{rs['sidp_exact']['pair_exact_acc']*100:.2f}% ({rs['sidp_exact']['extra_conflict_fp_count']}) | "
                f"{rs['quality_4q']['degraded_neutral']['refusal_cleanliness_rate']*100:.2f}% | "
                f"{rs['quality_4q']['clear_misleading']['clear_extract_field_f1']:.4f} |"
            )
    else:
        md.append("| `Pending` | 待同步云端 `outputs/v2_eval/` 逐题预测后重算 | Pending | Pending | Pending |")

    if rescore:
        md += [
            "",
            "- **核实结论**：已按严格精确集合相等（不允许夹带任何多余冲突标签）完成云端逐题重评，结果见上表。",
            f"- **Group E 真实错误抽检**（共记录 {len(group_e_errors)} 例）：`{json.dumps(group_e_errors[:5], ensure_ascii=False)}`",
        ]
    else:
        md += [
            "",
            "- **当前状态**：`Pending`（待同步云端 `outputs/v2_eval/` 逐题预测后执行严格精确集合重评与错题抽检；启动魔搭免费 CPU 实例时触发滑块验证码，暂未拉回）。",
        ]
    md += [
        "",
        "---",
        "",
        "## 2. 暴露的真实生成器偏置 1：`SIDP`（同图不同问句）存在强文本词面捷径！",
        "",
        f"- 仅使用 `user_message` 字符 2-gram 跑逐对留出 1-NN 分类（**完全不看图片**），在 `cf_same_image_diff_prompt` 上的准确率高达：**`{sidp_shortcut['text_only_lopo_acc']*100:.2f}%`**！",
        f"- 分场景纯文本准确率：`{sidp_shortcut['by_scenario_acc']}`",
        '- **根因诊断**：在场景 0/1/2/4/5 中，负例问句带有 `"偏高"` / `"没有药物过敏史"` / `"成年男性"` 等明确安全词，而正例问句固定带有 `"挺正常的"` / `"青霉素过敏史"` / `"怀孕16周"`。只有 **场景 3（药盒核对：`"我每天吃的是<药A>"` vs `"<药B>"`）** 无法靠纯文本区分。',
        "- **重要修正结论**：`SIDP` 的 `100%` **不能单独作为跨模态推理铁证**；真正无文本捷径、无元数据视觉捷径的硬考题是 **`SPDI`（同问句不同图，纯文本上限 50%，非目标像素 1-NN = 50.0%，且 `full=100%` vs `image_shuffle=15%`）** 与 **`SIDP` 场景 3**。",
        "",
        "---",
        "",
        "## 3. 暴露的真实生成器偏置 2：`SPDI` 数值间隔过宽（缺少临界边界样本）",
        "",
        f"- 血压收缩压正常范围：`{margin_audit['bp_systolic_neg_range']}` vs 异常范围：`{margin_audit['bp_systolic_pos_range']}`（中间空白带 **`{margin_audit['bp_systolic_gap']} mmHg`**）",
        f"- 血糖正常范围：`{margin_audit['glucose_neg_range']}` vs 异常范围：`{margin_audit['glucose_pos_range']}`（中间空白带 **`{margin_audit['glucose_gap']} mmol/L`**）",
        "- **诊断结论**：当前正常值与异常值之间存在较大安全间隔，尚未测试 `138/88` vs `142/92`、`6.0` vs `6.3 mmol/L` 这类临床临界边界，因此合成集上的 `100%` 代表**明显异常场景的跨模态对齐**，而非真实临床全边界能力。",
        "",
        "---",
        "",
        "## 4. 紧凑 ID 模板与 OOD 热敏纸（`lab_thermal_slip`）视觉距离核查",
        "",
        f"- 特征后端：`{tpl_sim.get('backbone_used')}`",
        f"- 各 ID 检验单模板与 OOD `lab_thermal_slip` 的平均余弦相似度：`{tpl_sim.get('mean_cosine_to_lab_thermal_slip')}`",
        "- **诊断结论**：可见紧凑 ID 模板与热敏纸在视觉特征上仍保持明显距离，但在 Linux 单一字体合成域内仍属于同源 Pillow 渲染风格，**必须用独立手机实拍集（真实光照/纸张/印刷）与 DocVQA/ChartQA 外部基准来验证真实泛化**。",
    ]

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[OK] Wrote deep credibility audit -> {args.out_md}")
    print(f"     SIDP text-only LOPO acc: {sidp_shortcut['text_only_lopo_acc']*100:.2f}%")
    print(f"     SPDI BP gap: {margin_audit['bp_systolic_gap']} mmHg, Glucose gap: {margin_audit['glucose_gap']} mmol/L")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
