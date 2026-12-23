#!/usr/bin/env python3
"""Run real DINOv2 ViT-S/14 vs hog_fallback dedup comparison & manual audit on 500-sample pilot."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from medvision_align.data.dedup import run_content_aware_dedup  # noqa: E402
from medvision_align.data.splitter import assign_group_first_splits, materialize_splits  # noqa: E402
from medvision_align.data.synth_templates import generate_pilot_records, render_document  # noqa: E402
from medvision_align.eval.leakage_audit import audit_dataset_splits, format_audit_markdown  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare DINOv2 ViT-S/14 vs hog_fallback dedup and emit manual audit report.")
    p.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "data_pipeline.yaml")
    p.add_argument("--samples", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "pilot_500_dinov2")
    p.add_argument("--allow-hf-download", action="store_true", default=True)
    return p.parse_args()


def _render_manual_audit_md(
    dino_stats: dict[str, Any],
    hog_stats: dict[str, Any],
    dino_secs: float,
    hog_secs: float,
    audit_report: dict[str, Any],
    dino_records: list[dict[str, Any]],
) -> str:
    diag = dino_stats.get("pair_diagnostics") or {}
    dropped = diag.get("dropped_pairs_sample") or []
    borderline = diag.get("borderline_kept_pairs") or []
    same_tpl = diag.get("same_template_diff_content_examples") or []

    # Check if any dropped pair has DIFFERENT summaries (potential false deletion!)
    diff_summary_drops = [p for p in dropped if p["summary_a"] != p["summary_b"]]

    lines = [
        f"# MedVision-Align {dino_stats['total_records']} 样本 DINOv2 ViT-S/14 去重对照与人工抽查报告",
        "",
        "## 1. DINOv2 ViT-S/14 vs `hog_fallback` 去重对照",
        "",
        "| 维度 | DINOv2 ViT-S/14 + FAISS | `hog_fallback` + FAISS |",
        "|---|---:|---:|",
        f"| 实际使用后端 | `{dino_stats['backbone_used']}` | `{hog_stats['backbone_used']}` |",
        f"| 向量维度 | {dino_stats['embedding_dim']} | {hog_stats['embedding_dim']} |",
        f"| 耗时 (s) | {dino_secs:.2f} | {hog_secs:.2f} |",
        f"| 原始样本数 | {dino_stats['total_records']} | {hog_stats['total_records']} |",
        f"| 精确重复丢弃 | {dino_stats['exact_binary_duplicates']} | {hog_stats['exact_binary_duplicates']} |",
        f"| 语义+视觉近重复丢弃 | {dino_stats['true_near_duplicates_dropped']} | {hog_stats['true_near_duplicates_dropped']} |",
        f"| 同版式不同内容保留（条 / 对） | {dino_stats['same_template_diff_content_records']} / {dino_stats['same_template_diff_content_pairs']} | {hog_stats['same_template_diff_content_records']} / {hog_stats['same_template_diff_content_pairs']} |",
        f"| 去重后保留样本数 | **{dino_stats['kept_records']}** | **{hog_stats['kept_records']}** |",
        f"| 零泄漏审计门禁 | **{'PASS (6/6)' if audit_report['passed'] else 'FAIL'}** | — |",
        "",
        "## 2. 误删风险抽查（已丢弃的近重复样本对）",
        "",
        f"- 在抽样的 {len(dropped)} 对已归并重复对中，**摘要存在任何差异的对数**：**{len(diff_summary_drops)}**",
        "",
        "### 2.1 摘要存在差异的已丢弃样本对（重点人工核查是否误删）",
        "",
    ]
    if not diff_summary_drops:
        lines.append("- 无（所有已丢弃重复对的临床摘要均完全一致）。")
    else:
        lines += [
            "| Pair | Template | pHash | Cosine | ContentSim | Summary A | Summary B |",
            "|---|---|---:|---:|---:|---|---|",
        ]
        for p in diff_summary_drops[:15]:
            lines.append(
                f"| `{p['id_a']}` / `{p['id_b']}` | `{p['template_a']}` | {p['phash_dist']} | {p['faiss_cosine']} | {p['content_sim']} | {p['summary_a'][:42]} | {p['summary_b'][:42]} |"
            )

    lines += [
        "",
        "### 2.2 常规已丢弃重复对抽样（前 10 对）",
        "",
        "| Pair | Task | Template | Exact | pHash | Cosine | ContentSim | Summary A |",
        "|---|---|---|---|---:|---:|---:|---|",
    ]
    for p in dropped[:10]:
        lines.append(
            f"| `{p['id_a']}` / `{p['id_b']}` | `{p['task_a']}` | `{p['template_a']}` | {p['exact_binary']} | {p['phash_dist']} | {p['faiss_cosine']} | {p['content_sim']} | {p['summary_a'][:45]} |"
        )

    lines += [
        "",
        "## 3. 漏删风险抽查（高视觉相似度 + 中高内容相似度 `0.55 <= content_sim < 0.85` 保留样本对）",
        "",
        f"- 共检出 **{len(borderline)}** 对边界保留样本（按 `content_sim` 降序排列，展示前 15 对供人工确认是否漏删）：",
        "",
    ]
    if not borderline:
        lines.append("- 无边界样本对（所有视觉相似但保留的样本对内容相似度均低于 0.55）。")
    else:
        lines += [
            "| Pair | Task | Template | pHash | Cosine | ContentSim | Summary A | Summary B |",
            "|---|---|---|---:|---:|---:|---|---|",
        ]
        for p in borderline[:15]:
            lines.append(
                f"| `{p['id_a']}` / `{p['id_b']}` | `{p['task_a']}` | `{p['template_a']}` | {p['phash_dist']} | {p['faiss_cosine']} | {p['content_sim']} | {p['summary_a'][:38]} | {p['summary_b'][:38]} |"
            )

    lines += [
        "",
        "## 4. `same_template_diff_content` 保护抽样（视觉高度相似 `cosine >= 0.96` 但内容不同 -> 安全保留）",
        "",
        "| Pair | Template | pHash | DINOv2 Cosine | ContentSim | Summary A | Summary B |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for p in same_tpl[:10]:
        lines.append(
            f"| `{p['id_a']}` / `{p['id_b']}` | `{p['template_a']}` | {p['phash_dist']} | {p['faiss_cosine']} | {p['content_sim']} | {p['summary_a'][:38]} | {p['summary_b'][:38]} |"
        )

    # Dropped count by task
    by_task: dict[str, dict[str, int]] = {}
    for r in dino_records:
        t = r.get("task", "unknown")
        by_task.setdefault(t, {"total": 0, "kept": 0, "dropped": 0})
        by_task[t]["total"] += 1
        if r.get("dedup_keep"):
            by_task[t]["kept"] += 1
        else:
            by_task[t]["dropped"] += 1

    lines += [
        "",
        "## 5. 按任务分布的去重留存统计（DINOv2）",
        "",
        "| Task | Raw | Kept | Dropped | Drop Rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for t, c in sorted(by_task.items()):
        rate = (c["dropped"] / c["total"] * 100.0) if c["total"] else 0.0
        lines.append(f"| `{t}` | {c['total']} | {c['kept']} | {c['dropped']} | {rate:.1f}% |")

    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    cfg: dict[str, Any] = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    dedup_cfg = cfg.get("dedup", {})

    base_records = generate_pilot_records(total_samples=args.samples, seed=args.seed)
    clean_images = [render_document(r["template_id"], r["render_spec"], font_path=r.get("font_path")) for r in base_records]

    # Run A: real DINOv2 ViT-S/14 + FAISS
    dino_records = copy.deepcopy(base_records)
    t0 = time.perf_counter()
    dino_stats = run_content_aware_dedup(
        dino_records,
        clean_images,
        backbone="dinov2_vits14",
        model_id=str(dedup_cfg.get("model_id", "facebook/dinov2-small")),
        phash_hamming_threshold=int(dedup_cfg.get("phash_hamming_threshold", 6)),
        faiss_cosine_threshold=float(dedup_cfg.get("faiss_cosine_threshold", 0.96)),
        content_similarity_threshold=float(dedup_cfg.get("content_similarity_threshold", 0.85)),
        require_content_match_for_dedup=bool(dedup_cfg.get("require_content_match_for_dedup", True)),
        local_files_only=not args.allow_hf_download,
    )
    dino_secs = time.perf_counter() - t0

    if not dino_stats["backbone_used"].startswith("dinov2_vits14"):
        print(f"[ERROR] DINOv2 failed to load! Fell back to {dino_stats['backbone_used']}: {dino_stats.get('fallback_reason')}", file=sys.stderr)
        return 3

    # Run B: hog_fallback + FAISS for A/B comparison
    hog_records = copy.deepcopy(base_records)
    t1 = time.perf_counter()
    hog_stats = run_content_aware_dedup(
        hog_records,
        clean_images,
        backbone="hog_fallback",
        phash_hamming_threshold=int(dedup_cfg.get("phash_hamming_threshold", 6)),
        faiss_cosine_threshold=float(dedup_cfg.get("faiss_cosine_threshold", 0.96)),
        content_similarity_threshold=float(dedup_cfg.get("content_similarity_threshold", 0.85)),
        require_content_match_for_dedup=bool(dedup_cfg.get("require_content_match_for_dedup", True)),
        local_files_only=True,
    )
    hog_secs = time.perf_counter() - t1

    # Materialize DINOv2 splits & run hard leakage audit
    clean_by_id = {r["sample_id"]: img for r, img in zip(dino_records, clean_images)}
    buckets = assign_group_first_splits(dino_records, seed=args.seed)
    mat_summary = materialize_splits(buckets, clean_by_id, args.out_dir, seed=args.seed, quality_cfg=cfg.get("quality", {}))
    audit_report = audit_dataset_splits(
        args.out_dir,
        phash_hamming_threshold=int(dedup_cfg.get("phash_hamming_threshold", 6)),
        content_similarity_threshold=float(dedup_cfg.get("content_similarity_threshold", 0.85)),
    )

    manifests_dir = args.out_dir / "manifests"
    md_report = _render_manual_audit_md(dino_stats, hog_stats, dino_secs, hog_secs, audit_report, dino_records)
    (manifests_dir / "dedup_manual_audit.md").write_text(md_report, encoding="utf-8")
    (manifests_dir / "leakage_audit_report.md").write_text(format_audit_markdown(audit_report), encoding="utf-8")
    (manifests_dir / "dedup_comparison.json").write_text(
        json.dumps(
            {
                "dinov2": dino_stats,
                "hog_fallback": {k: v for k, v in hog_stats.items() if k != "pair_diagnostics"},
                "dinov2_secs": round(dino_secs, 2),
                "hog_secs": round(hog_secs, 2),
                "splits": mat_summary["split_counts"],
                "leakage_audit_passed": audit_report["passed"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"[OK] Real DINOv2 backbone used: {dino_stats['backbone_used']} ({dino_secs:.2f}s)")
    print(f"     DINOv2 kept={dino_stats['kept_records']}, dropped={dino_stats['exact_binary_duplicates'] + dino_stats['true_near_duplicates_dropped']} "
          f"| HOG kept={hog_stats['kept_records']}, dropped={hog_stats['exact_binary_duplicates'] + hog_stats['true_near_duplicates_dropped']}")
    print(f"     Splits: {mat_summary['split_counts']}")
    print(f"     Leakage Audit Gate: {'PASS' if audit_report['passed'] else 'FAIL'}")
    print(f"     Manual Audit Report: {manifests_dir / 'dedup_manual_audit.md'}")
    return 0 if audit_report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
