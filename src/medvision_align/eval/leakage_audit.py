"""Hard zero-leakage audit gate across Train, Dev, and 6 frozen Test sets.

Verifies 5 non-negotiable isolation invariants:
1. `sample_id` disjointness across Train / Dev / every Frozen Test split.
2. `image_sha256` (both clean & post-augmentation) disjointness across Train+Dev vs Frozen Tests.
3. `dup_cluster_id` disjointness + cross-split true near-duplicate check
   (pHash Hamming <= threshold AND canonical content similarity >= threshold).
4. `ood_template` zero template_id & font_family overlap with Train+Dev.
5. `ood_entity` zero entity_ids overlap with Train+Dev.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from medvision_align.data.dedup import canonical_content_signature, content_similarity, hamming_distance
from medvision_align.data.splitter import ALL_SPLITS, FROZEN_TEST_SPLITS


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def audit_dataset_splits(
    data_dir: Path | str,
    *,
    phash_hamming_threshold: int = 6,
    content_similarity_threshold: float = 0.85,
) -> dict[str, Any]:
    """Run all 5 hard leakage checks on a materialized dataset directory."""
    root = Path(data_dir)
    splits_dir = root / "splits"
    loaded: dict[str, list[dict[str, Any]]] = {s: _load_jsonl(splits_dir / f"{s}.jsonl") for s in ALL_SPLITS}

    train_recs = loaded["train"]
    dev_recs = loaded["dev"]
    train_dev = train_recs + dev_recs
    frozen_all = [r for s in FROZEN_TEST_SPLITS for r in loaded[s]]

    violations: list[dict[str, Any]] = []

    # 1. Sample ID disjointness (pairwise across all splits)
    seen_ids: dict[str, str] = {}
    id_overlaps: list[dict[str, str]] = []
    for s_name, recs in loaded.items():
        for r in recs:
            sid = r["sample_id"]
            if sid in seen_ids:
                id_overlaps.append({"sample_id": sid, "split_a": seen_ids[sid], "split_b": s_name})
            else:
                seen_ids[sid] = s_name
    if id_overlaps:
        violations.append({"check": "sample_id_disjointness", "count": len(id_overlaps), "samples": id_overlaps[:10]})

    # 2. Image SHA-256 disjointness (clean & final) between Train+Dev and Frozen Tests
    td_clean_shas = {r.get("clean_image_sha256") for r in train_dev if r.get("clean_image_sha256")}
    td_final_shas = {r.get("final_image_sha256") for r in train_dev if r.get("final_image_sha256")}
    sha_leaks: list[dict[str, Any]] = []
    for r in frozen_all:
        c_sha = r.get("clean_image_sha256")
        f_sha = r.get("final_image_sha256")
        if (c_sha and c_sha in td_clean_shas) or (f_sha and f_sha in td_final_shas):
            sha_leaks.append({"sample_id": r["sample_id"], "split": r.get("split"), "clean_sha": c_sha})
    if sha_leaks:
        violations.append({"check": "image_sha256_disjointness", "count": len(sha_leaks), "samples": sha_leaks[:10]})

    # 3. dup_cluster_id disjointness + cross-split true near-duplicate check
    td_clusters = {r.get("dup_cluster_id") for r in train_dev if r.get("dup_cluster_id")}
    cluster_leaks = [
        {"sample_id": r["sample_id"], "split": r.get("split"), "dup_cluster_id": r.get("dup_cluster_id")}
        for r in frozen_all
        if r.get("dup_cluster_id") in td_clusters
    ]
    if cluster_leaks:
        violations.append({"check": "dup_cluster_disjointness", "count": len(cluster_leaks), "samples": cluster_leaks[:10]})

    td_sigs = [(r["sample_id"], r.get("clean_phash", ""), canonical_content_signature(r)) for r in train_dev]
    near_dup_leaks: list[dict[str, Any]] = []
    for fr in frozen_all:
        f_phash = fr.get("clean_phash", "")
        if not f_phash:
            continue
        f_sig = canonical_content_signature(fr)
        for td_id, td_phash, td_sig in td_sigs:
            if not td_phash:
                continue
            if hamming_distance(f_phash, td_phash) <= phash_hamming_threshold:
                sim = content_similarity(f_sig, td_sig)
                if sim >= content_similarity_threshold:
                    near_dup_leaks.append({
                        "train_dev_id": td_id,
                        "test_id": fr["sample_id"],
                        "test_split": fr.get("split"),
                        "phash_dist": hamming_distance(f_phash, td_phash),
                        "content_sim": round(sim, 4),
                    })
                    break
    if near_dup_leaks:
        violations.append({"check": "cross_split_true_near_dup", "count": len(near_dup_leaks), "samples": near_dup_leaks[:10]})

    # 4. OOD Template & Font isolation
    td_templates = {r.get("template_id") for r in train_dev}
    td_fonts = {r.get("font_family") for r in train_dev if r.get("font_family") != "default"}
    ood_tpl_recs = loaded["ood_template"]
    tpl_overlap = sorted(td_templates & {r.get("template_id") for r in ood_tpl_recs})
    font_overlap = sorted(td_fonts & {r.get("font_family") for r in ood_tpl_recs if r.get("font_family") != "default"})
    if tpl_overlap or font_overlap:
        violations.append({
            "check": "ood_template_isolation",
            "template_overlap": tpl_overlap,
            "font_overlap": font_overlap,
        })

    # 5. OOD Entity isolation
    td_entities = {e for r in train_dev for e in (r.get("entity_ids") or [])}
    ood_ent_recs = loaded["ood_entity"]
    ent_overlap = sorted(td_entities & {e for r in ood_ent_recs for e in (r.get("entity_ids") or [])})
    if ent_overlap:
        violations.append({"check": "ood_entity_isolation", "entity_overlap": ent_overlap})

    checks = {
        "sample_id_disjointness": len(id_overlaps) == 0,
        "image_sha256_disjointness": len(sha_leaks) == 0,
        "dup_cluster_disjointness": len(cluster_leaks) == 0,
        "cross_split_true_near_dup": len(near_dup_leaks) == 0,
        "ood_template_isolation": (len(tpl_overlap) == 0 and len(font_overlap) == 0),
        "ood_entity_isolation": len(ent_overlap) == 0,
    }
    passed = all(checks.values())

    return {
        "data_dir": str(root),
        "passed": passed,
        "split_counts": {s: len(loaded[s]) for s in ALL_SPLITS},
        "checks": checks,
        "ood_template_details": {
            "train_dev_templates": sorted(t for t in td_templates if t),
            "ood_templates": sorted({r.get("template_id") for r in ood_tpl_recs if r.get("template_id")}),
            "train_dev_fonts": sorted(td_fonts),
            "ood_fonts": sorted({r.get("font_family") for r in ood_tpl_recs if r.get("font_family")}),
        },
        "ood_entity_details": {
            "ood_entities": sorted({e for r in ood_ent_recs for e in (r.get("entity_ids") or [])}),
            "overlap_with_train_dev": ent_overlap,
        },
        "violations": violations,
    }


def format_audit_markdown(report: dict[str, Any]) -> str:
    """Render leakage audit report as Markdown."""
    status = "PASS (0 leaks detected)" if report["passed"] else "FAIL (leakage detected)"
    lines = [
        "# MedVision-Align Data Leakage Audit Report",
        "",
        f"- **Data Directory**: `{report['data_dir']}`",
        f"- **Overall Gate**: **{status}**",
        "",
        "## Split Counts",
        "",
        "| Split | Samples |",
        "|---|---:|",
    ]
    for split, cnt in report["split_counts"].items():
        lines.append(f"| `{split}` | {cnt} |")
    lines += [
        "",
        "## Hard Zero-Leakage Checks",
        "",
        "| Check | Status |",
        "|---|---|",
    ]
    for name, ok in report["checks"].items():
        lines.append(f"| `{name}` | {'PASS' if ok else 'FAIL'} |")
    if report["violations"]:
        lines += ["", "## Violations", "", "```json", json.dumps(report["violations"], ensure_ascii=False, indent=2), "```"]
    return "\n".join(lines) + "\n"
