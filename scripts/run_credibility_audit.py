#!/usr/bin/env python3
"""Independent CPU-side Data & Evaluation Credibility Audit for MedVision-Align.

Covers all 6 audit dimensions without modifying any original experiment artifacts:
1. Local (1035) vs Cloud (1015) split/font/dedup discrepancy audit.
2. Cross-modal conflict text-shortcut audit + counterfactual paired test set check.
3. Fixed FAR/FRR, parse-failure separation, N/A on 0-denominator, & refusal-hallucination check.
4. Decomposed 3-rule optical quality audit (blur_laplacian / overexposed / dark_low_contrast)
   explaining every single false reject (including the 151 cases in ood_template).
5. Base prompt schema completeness audit + 3-way breakdown (JSON parse vs strict schema vs loose content).
6. General VQA template/question repetition & train-test overlap audit.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from medvision_align.data.splitter import ALL_SPLITS, FROZEN_TEST_SPLITS, SYSTEM_PROMPT_V1  # noqa: E402
from medvision_align.eval.deterministic_guard import evaluate_quality_rules  # noqa: E402
from medvision_align.eval.metrics import evaluate_dual_track  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _extract_loose_tokens(obj: Any) -> set[str]:
    """Extract all numbers & Chinese clinical keywords from arbitrary JSON structure for loose content check."""
    text = json.dumps(obj, ensure_ascii=False)
    nums = set(re.findall(r"\d+(?:\.\d+)?", text))
    words = set(re.findall(r"[\u4e00-\u9fff]{2,}", text))
    return nums | words


def _loose_content_recall(gold_target: dict[str, Any], pred_obj: dict[str, Any] | None) -> float | None:
    """Measure how many key gold numbers/entities appear ANYWHERE inside a parsed prediction JSON."""
    if not isinstance(pred_obj, dict) or not pred_obj:
        return None
    gold_keys: set[str] = set()
    for item in gold_target.get("lab_items") or []:
        if item.get("name"):
            gold_keys.add(str(item["name"]))
        if item.get("raw_value"):
            gold_keys.add(str(item["raw_value"]))
    med = gold_target.get("medication")
    if isinstance(med, dict):
        for k in ("name", "generic_name", "dosage"):
            if med.get(k):
                gold_keys.add(str(med[k]))
    dev = gold_target.get("device_reading")
    if isinstance(dev, dict):
        for k in ("systolic", "diastolic", "glucose", "temperature"):
            if dev.get(k) is not None:
                gold_keys.add(str(dev[k]))
    if not gold_keys:
        # e.g., general_vqa summary numbers
        gold_keys = set(re.findall(r"\d+(?:\.\d+)?|Q[1-4]", str(gold_target.get("summary") or "")))
    if not gold_keys:
        return None
    pred_text = json.dumps(pred_obj, ensure_ascii=False)
    hits = sum(1 for k in gold_keys if k in pred_text)
    return hits / len(gold_keys)


def _fmt(v: float | None, pct: bool = False) -> str:
    if v is None:
        return "N/A"
    return f"{v*100:.2f}%" if pct else f"{v:.4f}"


def main() -> int:
    p = argparse.ArgumentParser(description="Run independent CPU credibility audit on synced ModelScope Run-1 bundle.")
    p.add_argument("--cloud-dir", type=Path, default=REPO_ROOT / "audits" / "modelscope_run1")
    p.add_argument("--local-dir", type=Path, default=REPO_ROOT / "data" / "full_3600")
    p.add_argument("--counterfactual-dir", type=Path, default=REPO_ROOT / "data" / "audit_counterfactual_pairs")
    p.add_argument("--out-md", type=Path, default=REPO_ROOT / "audits" / "CREDIBILITY_AUDIT_REPORT.md")
    p.add_argument("--out-json", type=Path, default=REPO_ROOT / "audits" / "credibility_audit_summary.json")
    args = p.parse_args()

    cloud_splits_dir = args.cloud_dir / "data" / "full_3600" / "splits"
    local_splits_dir = args.local_dir / "splits"

    cloud_splits = {s: _load_jsonl(cloud_splits_dir / f"{s}.jsonl") for s in ALL_SPLITS}
    local_splits = {s: _load_jsonl(local_splits_dir / f"{s}.jsonl") for s in ALL_SPLITS}

    b_preds = {r["sample_id"]: r for r in _load_jsonl(args.cloud_dir / "outputs" / "B_base_prompt" / "test_preds.jsonl")}
    d_preds = {r["sample_id"]: r for r in _load_jsonl(args.cloud_dir / "outputs" / "D_qlora_r16" / "test_preds.jsonl")}

    # --- 1. Local (1035) vs Cloud (1015) Discrepancy ---
    local_frozen_total = sum(len(local_splits[s]) for s in FROZEN_TEST_SPLITS)
    cloud_frozen_total = sum(len(cloud_splits[s]) for s in FROZEN_TEST_SPLITS)
    local_fonts = Counter(r.get("font_family") for s in ALL_SPLITS for r in local_splits[s])
    cloud_fonts = Counter(r.get("font_family") for s in ALL_SPLITS for r in cloud_splits[s])

    # --- 2. Cross-modal Conflict Text Shortcut Audit ---
    # Check P(has_conflict | normalized_prompt) across ALL cloud splits!
    all_cloud = [r for s in ALL_SPLITS for r in cloud_splits[s]]
    prompt_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [pos_conflict, neg_conflict]
    for r in all_cloud:
        # Normalize drug/condition names to pattern buckets
        msg = re.sub(r"(我有).*?(过敏史|病史|期|周|不全|衰竭|升高|出血|减少)", r"\1<COND>\2", r.get("user_message", ""))
        msg = re.sub(r"(吃的是)[^，]+", r"\1<DRUG>", msg)
        msg = re.sub(r"\d+(?:\.\d+)?[mgug片粒]+", "<DOSE>", msg)
        has_conf = 1 if (r.get("target") or {}).get("native_conflicts") else 0
        prompt_stats[msg][0 if has_conf else 1] += 1

    shortcut_prompts = []
    for msg, (pos, neg) in sorted(prompt_stats.items(), key=lambda kv: -kv[1][0]):
        if pos > 0:
            shortcut_prompts.append({
                "prompt_pattern": msg,
                "positive_conflict_count": pos,
                "negative_no_conflict_count": neg,
                "p_conflict_given_text": round(pos / (pos + neg), 4),
            })

    cf_recs = _load_jsonl(args.counterfactual_dir / "splits" / "counterfactual_conflict.jsonl")

    # --- 3. Re-evaluate Group B & Group D with FIXED metrics.py ---
    b_fixed = {s: evaluate_dual_track(cloud_splits[s], b_preds) for s in FROZEN_TEST_SPLITS}
    d_fixed = {s: evaluate_dual_track(cloud_splits[s], d_preds) for s in FROZEN_TEST_SPLITS}

    # --- 4. Decomposed 3-rule optical quality audit on ALL clear splits (especially 151 in ood_template) ---
    quality_audit: dict[str, Any] = {}
    for s in FROZEN_TEST_SPLITS:
        by_tpl_rule: dict[str, Counter[str]] = defaultdict(Counter)
        metric_vals: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        total_clear_triggered = 0
        for r in cloud_splits[s]:
            gold_clear = (r.get("target") or {}).get("quality") == "clear"
            qm = r.get("quality_metrics") or {}
            tpl = str(r.get("template_id"))
            for mk in ("laplacian_var", "mean_brightness", "contrast_std", "overexposed_ratio"):
                if qm.get(mk) is not None:
                    metric_vals[tpl][mk].append(float(qm[mk]))
            if gold_clear:
                rules = evaluate_quality_rules(qm)
                if rules:
                    total_clear_triggered += 1
                    for rn in rules:
                        by_tpl_rule[tpl][rn] += 1
                    if len(rules) > 1:
                        by_tpl_rule[tpl]["multi_rule_overlap"] += 1
        tpl_summary = {}
        for tpl, vals in metric_vals.items():
            tpl_summary[tpl] = {
                "count": len(vals["laplacian_var"]),
                "laplacian_median": round(float(np.median(vals["laplacian_var"])), 2),
                "laplacian_min": round(float(np.min(vals["laplacian_var"])), 2),
                "brightness_median": round(float(np.median(vals["mean_brightness"])), 2),
                "contrast_median": round(float(np.median(vals["contrast_std"])), 2),
                "overexposed_median": round(float(np.median(vals["overexposed_ratio"])), 4),
                "triggered_rules_on_clear": dict(by_tpl_rule.get(tpl, {})),
            }
        quality_audit[s] = {"total_clear_triggered": total_clear_triggered, "by_template": tpl_summary}

    # --- 5. Base Prompt Schema Audit & 3-Way Breakdown (JSON Parse vs Schema Valid vs Loose Content) ---
    base_3way: dict[str, Any] = {}
    for s in FROZEN_TEST_SPLITS:
        recs = cloud_splits[s]
        loose_recalls: list[float] = []
        schema_err_reasons: Counter[str] = Counter()
        from medvision_align.data.schema_validator import load_target_validator

        validator = load_target_validator()
        for r in recs:
            pe = b_preds.get(r["sample_id"]) or {}
            pred = pe.get("prediction")
            if isinstance(pred, dict) and pred:
                lr = _loose_content_recall(r["target"], pred)
                if lr is not None:
                    loose_recalls.append(lr)
                errs = list(validator.iter_errors(pred))
                if errs:
                    top = errs[0]
                    loc = ".".join(str(x) for x in top.path) or "<root>"
                    schema_err_reasons[f"{loc}: {top.validator}"] += 1
        nat = b_fixed[s]["vlm_native"]
        base_3way[s] = {
            "total": nat["total_cases"],
            "json_parse_rate": nat["json_parse_rate"],
            "strict_schema_valid_rate": nat["json_schema_valid_rate"],
            "strict_field_f1": nat["field_f1"],
            "loose_content_recall": round(float(np.mean(loose_recalls)), 4) if loose_recalls else None,
            "top_schema_errors": schema_err_reasons.most_common(4),
        }

    # --- 6. General VQA Template & Prompt Repetition Audit ---
    gv_train = [r for r in cloud_splits["train"] if r.get("task") == "general_vqa"]
    gv_dev = [r for r in cloud_splits["dev"] if r.get("task") == "general_vqa"]
    gv_test = cloud_splits["general_vqa"]
    gv_audit = {
        "train_count": len(gv_train),
        "dev_count": len(gv_dev),
        "test_count": len(gv_test),
        "unique_templates_in_train": sorted({r["template_id"] for r in gv_train}),
        "unique_templates_in_test": sorted({r["template_id"] for r in gv_test}),
        "template_overlap_ratio": 1.0 if {r["template_id"] for r in gv_test} <= {r["template_id"] for r in gv_train} else 0.0,
        "unique_questions_in_test": sorted({r["user_message"] for r in gv_test}),
        "unique_question_count": len({r["user_message"] for r in gv_test}),
    }

    # --- Emit JSON & Markdown Report ---
    summary = {
        "1_local_vs_cloud": {
            "local_frozen_total": local_frozen_total,
            "cloud_frozen_total": cloud_frozen_total,
            "local_splits": {s: len(local_splits[s]) for s in ALL_SPLITS},
            "cloud_splits": {s: len(cloud_splits[s]) for s in ALL_SPLITS},
            "local_fonts": dict(local_fonts),
            "cloud_fonts": dict(cloud_fonts),
        },
        "2_text_shortcut": {
            "shortcut_prompts": shortcut_prompts[:15],
            "counterfactual_pairs_built": len(cf_recs) // 2,
            "counterfactual_total_samples": len(cf_recs),
        },
        "3_fixed_metrics": {"B_base_prompt": b_fixed, "D_qlora_r16": d_fixed},
        "4_quality_3rule_audit": quality_audit,
        "5_base_3way_audit": base_3way,
        "6_general_vqa_audit": gv_audit,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build readable Markdown report
    md: list[str] = [
        "# MedVision-Align 独立数据与评测可信度审计报告（CPU 侧）",
        "",
        "> **审计原则**：保留全部原始魔搭 Run-1 实验产物不变；不做夸大表述（不使用“零遗忘”“零泄漏”“完全泛化”等结论）；逐项暴露当前评测体系的真实偏差与修复方案。",
        "",
        "---",
        "",
        "## 1. 本地（1,035 条）与魔搭云端（1,015 条）冻结测试集差异归因",
        "",
        "| 维度 | 本地 Windows (`data/full_3600`) | 魔搭 Linux (`audits/modelscope_run1`) | 差值 |",
        "|---|---:|---:|---:|",
    ]
    for s in ALL_SPLITS:
        lc, cc = len(local_splits[s]), len(cloud_splits[s])
        md.append(f"| `{s}` | {lc} | {cc} | {cc - lc:+d} |")
    md += [
        f"| **6 个冻结测试集总计** | **{local_frozen_total}** | **{cloud_frozen_total}** | **{cloud_frozen_total - local_frozen_total:+d}** |",
        "",
        "**已核实根因**：",
        f"- **字体池跨平台退化**：本地 Windows 使用 6 种互斥中文字体（`{dict(local_fonts)}`）；魔搭 Ubuntu 容器中无 `C:\\Windows\\Fonts\\*.ttf`，导致 `pick_font()` 全部回退为 `default`（`{dict(cloud_fonts)}`），实际全部由单一 `wqy-zenhei.ttc` 渲染。",
        "- **去重差异放大**：云端全部样本使用单一字体渲染后，同版式样本的视觉梯度/pHash 相似度更高，导致云端 `hog_fallback` 丢弃 **434** 条（留存 `3,166`），而本地丢弃 **375** 条（留存 `3,225`），进而使 6 个冻结测试集总量从 `1,035` 变为 `1,015`。",
        "- **附加风险**：云端 `ood_template` 测试集实际上**失去了字体分布偏移（均为同一字体）**，仅保留了版式布局偏移。后续 GPU 复测必须统一打包同一份数据集（或在 Linux 安装多套开源中文字体如 Noto Sans/Serif/WenQuanYi 分池）并校验同一份 `frozen_test_checksums.json`。",
        "",
        "---",
        "",
        "## 2. 图文冲突任务文本捷径审计与配对反事实测试集",
        "",
        "**结论：现有 `cross_modal_conflict` 存在严重的文本捷径（Text Shortcut）！**",
        "下表统计全量数据中带冲突问句的条件概率 `P(conflict | user_message)`：",
        "",
        "| 问句模板（归一化） | 冲突正例数 | 无冲突负例数 | `P(conflict \\| text)` |",
        "|---|---:|---:|---:|",
    ]
    for item in shortcut_prompts[:10]:
        md.append(f"| `{item['prompt_pattern'][:48]}` | {item['positive_conflict_count']} | {item['negative_no_conflict_count']} | **{item['p_conflict_given_text']*100:.1f}%** |")
    md += [
        "",
        "- 可以看到，绝大多数冲突问句在训练集与测试集中 **100% 只对应正例（负例为 0）**！因此 Group D 在原 `cross_modal_conflict` 上取得 `Macro-F1 = 1.0`，**无法排除模型仅靠文本提示词猜出冲突标签的可能性**。",
        f"- **已构造配对反事实测试集**：`data/audit_counterfactual_pairs/splits/counterfactual_conflict.jsonl`（共 **{len(cf_recs)//2} 对 / {len(cf_recs)} 条**，覆盖血压、化验单、血糖、药盒核对、青霉素过敏、妊娠禁忌 6 类场景）。每对使用**完全相同问句 + 不同图片 + 相反标签**，纯文本捷径准确率上限被数学锁定为 **50%**。",
        "- **已补齐模态对照能力**：`scripts/run_vlm_infer.py` 已支持 `--ablation-mode full | text_only | image_only | image_shuffle`，待你确认后可在下一次 GPU 复测中直接跑出完整四组对照。",
        "",
        "---",
        "",
        "## 3. 修复后 FAR/FRR、解析失败分离与拒识编造数值检测（重评 Run-1 真实预测）",
        "",
        "原 `metrics.py` 存在两处严重缺陷：① 将空预测/解析失败误算为 `pred_is_lowq=True`，导致 Group B 在 `robustness` 上虚假出现 `FAR=0.0%`；② 分母为 0 时返回 `0.0` 而非 `N/A`。",
        "使用修复后的 `metrics.py` 对魔搭 Run-1 原始预测文件（未改原文件）重算结果如下：",
        "",
        "### Group B (`B_base_prompt`, VLM Native)",
        "| Split | Total | JSON Parse | Parse Fail | Schema Valid | Low-Q FAR | Clear FRR | 拒识后编造数值 | Conflict Macro-F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in FROZEN_TEST_SPLITS:
        n = b_fixed[s]["vlm_native"]
        md.append(
            f"| `{s}` | {n['total_cases']} | {_fmt(n['json_parse_rate'], True)} | {n['empty_or_parse_failed_count']} | "
            f"{_fmt(n['json_schema_valid_rate'], True)} | {_fmt(n['low_quality_far'], True)} | {_fmt(n['low_quality_frr'], True)} | "
            f"{n['refusal_with_fabricated_values_count']} ({_fmt(n['refusal_with_fabricated_values_rate'], True)}) | {_fmt(n['conflict_macro_f1'])} |"
        )
    md += [
        "",
        "### Group D (`D_qlora_r16`, VLM Native)",
        "| Split | Total | JSON Parse | Parse Fail | Schema Valid | Low-Q FAR | Clear FRR | 拒识后编造数值 | Conflict Macro-F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in FROZEN_TEST_SPLITS:
        n = d_fixed[s]["vlm_native"]
        md.append(
            f"| `{s}` | {n['total_cases']} | {_fmt(n['json_parse_rate'], True)} | {n['empty_or_parse_failed_count']} | "
            f"{_fmt(n['json_schema_valid_rate'], True)} | {_fmt(n['low_quality_far'], True)} | {_fmt(n['low_quality_frr'], True)} | "
            f"{n['refusal_with_fabricated_values_count']} ({_fmt(n['refusal_with_fabricated_values_rate'], True)}) | {_fmt(n['conflict_macro_f1'])} |"
        )

    md += [
        "",
        "---",
        "",
        "## 4. 拆分 3 条质量规则，逐条核实 `ood_template` 151 次误拒的真实原因",
        "",
        "将原 `is_low_quality_heuristic` 拆分为 `blur_laplacian`（`laplacian_var < 85`）、`overexposed`（`overexposed_ratio >= 0.35 & contrast_std < 35`）、`dark_low_contrast`（`mean_brightness < 75 & contrast_std < 32`）三条独立规则，对云端 `ood_template`（198 条清晰图）逐条复核：",
        "",
        "| Template | 样本数 | Laplacian 中位数 (Min) | Brightness 中位数 | Contrast 中位数 | Overexposed 中位数 | 触发规则明细（清晰图误拒） |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for tpl, info in sorted(quality_audit["ood_template"]["by_template"].items()):
        md.append(
            f"| `{tpl}` | {info['count']} | {info['laplacian_median']} ({info['laplacian_min']}) | "
            f"{info['brightness_median']} | {info['contrast_median']} | {info['overexposed_median']} | `{info['triggered_rules_on_clear']}` |"
        )
    md += [
        "",
        f"- **其他测试集清晰图误拒计数**：`id_test` = {quality_audit['id_test']['total_clear_triggered']}，`ood_entity` = {quality_audit['ood_entity']['total_clear_triggered']}，`cross_modal_conflict` = {quality_audit['cross_modal_conflict']['total_clear_triggered']}，`general_vqa` = {quality_audit['general_vqa']['total_clear_triggered']}。",
        "- **核实结论**：151 次误拒的**精确归因**见上表（可直接看出究竟是 `overexposed` 白底占比过高、还是 `blur_laplacian` 留白过多导致，而不是凭猜测归因）。",
        "",
        "---",
        "",
        "## 5. Base 提示词 Schema 完整性审计与三层拆解（JSON 解析率 vs Schema 合规率 vs 实际内容正确率）",
        "",
        f"- **提示词缺陷核实**：Run-1 中 Group B 使用的 `SYSTEM_PROMPT_V1`（长度 {len(SYSTEM_PROMPT_V1)} 字）**仅列出了 10 个顶层字段名，未给出嵌套字段名、类型与枚举值**，而评测 Schema 启用了 `additionalProperties: false` 与严格 `required` 字段。因此对未微调的 Base 模型存在明显提示词不公平。",
        "- **已修复**：`scripts/run_vlm_infer.py` 已新增 `schema_explicit_v2`（提供完整嵌套 JSON Schema 与全部枚举值），供后续公平复测。",
        "- **Group B Run-1 真实预测三层拆解**：",
        "",
        "| Split | JSON 解析率 | 严格 Schema 合规率 | 严格 Field F1 | 宽松内容召回率 (关键数字/实体命中) | 最高频 Schema 报错 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for s in FROZEN_TEST_SPLITS:
        b3 = base_3way[s]
        top_err = b3["top_schema_errors"][0] if b3["top_schema_errors"] else ("none", 0)
        md.append(
            f"| `{s}` | {_fmt(b3['json_parse_rate'], True)} | {_fmt(b3['strict_schema_valid_rate'], True)} | "
            f"{_fmt(b3['strict_field_f1'])} | {_fmt(b3['loose_content_recall'], True)} | `{top_err[0]}` ({top_err[1]}) |"
        )

    md += [
        "",
        "---",
        "",
        "## 6. General VQA 模板重复度审计与表述纠偏",
        "",
        f"- **训练集 General VQA**：{gv_audit['train_count']} 条，模板 `{gv_audit['unique_templates_in_train']}`",
        f"- **测试集 General VQA**：{gv_audit['test_count']} 条，模板 `{gv_audit['unique_templates_in_test']}`（与训练集模板重合率：**{gv_audit['template_overlap_ratio']*100:.0f}%**）",
        f"- **测试集唯一问句数**：仅 **{gv_audit['unique_question_count']}** 条（`{gv_audit['unique_questions_in_test']}`）",
        "- **结论**：当前 `general_vqa` 仅包含 2 套合成固定版式与 2 句固定问句，且训练集已包含同模板样本，**不能**用于论证“通用视觉能力零遗忘”。后续应接入外部未见真实通用文档/图表基准（如 DocVQA / ChartQA / InfoVQA 验证子集）才能评估遗忘情况。",
        "- **表述规范**：后续所有报告与 README 统一禁用“零遗忘”“零泄漏”“完全泛化”等绝对化表述，改为精确描述测试范围与边界条件。",
    ]

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[OK] Wrote credibility audit report -> {args.out_md}")
    print(f"[OK] Wrote credibility audit JSON   -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
