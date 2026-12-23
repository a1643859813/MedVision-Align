"""Content-aware visual near-duplicate detection (pHash + DINOv2/CLIP + FAISS).

Critical medical document rule:
Medical reports, medication boxes, and device screens frequently share the exact
same hospital template or form layout while containing completely different
patient measurements or drugs. Therefore:
- Visual similarity ALONE (pHash or DINOv2/CLIP FAISS cosine) NEVER deletes a sample.
- A pair is clustered as a ``true_near_duplicate`` ONLY when visually near-duplicate
  AND its structured clinical content matches (``content_similarity >= threshold``).
- Visually similar pairs with DIFFERENT structured content are explicitly tagged
  ``same_template_diff_content`` and preserved in full.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from typing import Any

import cv2
import faiss
import numpy as np
from PIL import Image


def compute_image_sha256(img: Image.Image) -> str:
    """Compute a deterministic SHA-256 hash over canonical PNG bytes."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return hashlib.sha256(buf.getvalue()).hexdigest()


def compute_phash(img: Image.Image, hash_size: int = 8) -> str:
    """Compute a 64-bit DCT perceptual hash (16 hex chars) using OpenCV."""
    highfreq_factor = 4
    img_size = hash_size * highfreq_factor
    gray = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(resized))
    dct_low = dct[:hash_size, :hash_size]
    # Exclude the DC component [0, 0] when computing the median
    flat = dct_low.flatten()
    median = float(np.median(flat[1:]))
    bits = (flat > median).astype(np.uint8)
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return f"{val:0{hash_size * hash_size // 4}x}"


def hamming_distance(h1: str, h2: str) -> int:
    """Bitwise Hamming distance between two equal-length hex perceptual hashes."""
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def canonical_content_signature(record: dict[str, Any]) -> tuple[str, set[str]]:
    """Build a canonical content hash and token set from structured clinical fields."""
    target = record.get("target") or {}
    payload: dict[str, Any] = {
        "task": record.get("task", ""),
        "image_type": target.get("image_type", ""),
        "quality": target.get("quality", ""),
        "intended_degradation": record.get("intended_degradation", "none"),
        "entity_ids": sorted(str(e) for e in (record.get("entity_ids") or [])),
        "user_message": record.get("user_message", ""),
        "lab_items": [
            (
                item.get("name", ""),
                str(item.get("raw_value", item.get("value", ""))),
                item.get("unit", ""),
                item.get("flag", ""),
            )
            for item in (target.get("lab_items") or [])
        ],
        "medication": target.get("medication"),
        "device_reading": target.get("device_reading"),
        "native_conflicts": sorted(target.get("native_conflicts") or []),
        "anomaly_flags": sorted(target.get("anomaly_flags") or []),
        "summary": target.get("summary", ""),
    }
    # For low-quality rejection samples, include the underlying document spec hash so
    # distinct blurred/occluded documents are NOT falsely collapsed into one duplicate,
    # and the signature remains identical after reloading splits/*.jsonl from disk.
    u_hash = record.get("underlying_spec_hash")
    if not u_hash and record.get("task") == "low_quality_reject" and record.get("render_spec"):
        u_hash = hashlib.sha256(
            json.dumps(record["render_spec"], ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()[:12]
    if u_hash:
        payload["underlying_spec_hash"] = u_hash
    canon_str = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    digest = hashlib.sha256(canon_str.encode("utf-8")).hexdigest()[:16]

    tokens: set[str] = set()
    tokens.add(f"task:{payload['task']}")
    tokens.add(f"type:{payload['image_type']}")
    tokens.add(f"q:{payload['quality']}")
    tokens.add(f"deg:{payload['intended_degradation']}")
    for eid in payload["entity_ids"]:
        tokens.add(f"ent:{eid}")
    if "underlying_spec_hash" in payload:
        tokens.add(f"uspec:{payload['underlying_spec_hash']}")
    for name, val, unit, flag in payload["lab_items"]:
        tokens.add(f"lab:{name}={val}{unit}:{flag}")
    med = payload["medication"]
    if isinstance(med, dict):
        tokens.add(f"med:{med.get('name', '')}|{med.get('generic_name', '')}|{med.get('dosage', '')}")
    dev = payload["device_reading"]
    if isinstance(dev, dict):
        tokens.add(
            f"dev:{dev.get('device_type', '')}|{dev.get('systolic')}|{dev.get('diastolic')}|"
            f"{dev.get('heart_rate')}|{dev.get('glucose')}|{dev.get('temperature')}|{dev.get('unit', '')}"
        )
    for c in payload["native_conflicts"]:
        tokens.add(f"conf:{c}")
    for a in payload["anomaly_flags"]:
        tokens.add(f"anom:{a}")
    # Include numbers and short phrases from summary for general_vqa / chart disambiguation
    for tok in re.findall(r"[A-Za-z0-9_.]+|[\u4e00-\u9fff]{2,}", payload["summary"]):
        tokens.add(f"sum:{tok}")
    return digest, tokens


def content_similarity(sig_a: tuple[str, set[str]], sig_b: tuple[str, set[str]]) -> float:
    """Return 1.0 on exact canonical content match, otherwise Jaccard over clinical tokens."""
    hash_a, toks_a = sig_a
    hash_b, toks_b = sig_b
    if hash_a == hash_b:
        return 1.0
    if not toks_a and not toks_b:
        return 1.0
    union = toks_a | toks_b
    if not union:
        return 0.0
    return len(toks_a & toks_b) / len(union)


def _extract_hog_embeddings(images: list[Image.Image]) -> np.ndarray:
    """Fast, deterministic offline visual descriptor (spatial gradient + luminance histogram)."""
    vecs: list[np.ndarray] = []
    for img in images:
        rgb = np.array(img.convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        small = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
        gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
        mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
        # 4x4 spatial grid x 8 orientation bins = 128 dims
        grid_feats: list[np.ndarray] = []
        cell = 32
        for r in range(4):
            for c in range(4):
                m_patch = mag[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell]
                a_patch = ang[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell]
                hist, _ = np.histogram(a_patch, bins=8, range=(0.0, 360.0), weights=m_patch)
                grid_feats.append(hist.astype(np.float32))
        # Append 16-bin global luminance histogram = 144 dims total
        lum_hist, _ = np.histogram(small, bins=16, range=(0.0, 256.0))
        grid_feats.append(lum_hist.astype(np.float32))
        vec = np.concatenate(grid_feats).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        vecs.append(vec)
    return np.vstack(vecs).astype(np.float32)


def extract_visual_embeddings(
    images: list[Image.Image],
    *,
    backbone: str = "dinov2_vits14",
    model_id: str = "facebook/dinov2-small",
    clip_model_id: str = "openai/clip-vit-base-patch32",
    batch_size: int = 32,
    local_files_only: bool = True,
) -> tuple[np.ndarray, str, str | None]:
    """Extract L2-normalized visual embeddings with DINOv2 ViT-S/14 (default), CLIP, or offline fallback.

    Returns ``(embeddings_f32, backbone_used, fallback_reason)``.
    """
    if not images:
        return np.zeros((0, 144), dtype=np.float32), backbone, None

    if backbone == "hog_fallback":
        return _extract_hog_embeddings(images), "hog_fallback", None

    try:
        import torch
        from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if backbone == "dinov2_vits14":
            processor = AutoImageProcessor.from_pretrained(model_id, local_files_only=local_files_only)
            model = AutoModel.from_pretrained(model_id, local_files_only=local_files_only).to(device).eval()
            all_vecs: list[np.ndarray] = []
            with torch.no_grad():
                for start in range(0, len(images), batch_size):
                    batch = [im.convert("RGB") for im in images[start : start + batch_size]]
                    inputs = processor(images=batch, return_tensors="pt").to(device)
                    outputs = model(**inputs)
                    # CLS token embedding
                    feats = outputs.last_hidden_state[:, 0, :].detach().cpu().numpy().astype(np.float32)
                    all_vecs.append(feats)
            embs = np.vstack(all_vecs)
            faiss.normalize_L2(embs)
            return embs, f"dinov2_vits14 ({model_id}, {device})", None

        if backbone == "clip_vitb32":
            processor = CLIPProcessor.from_pretrained(clip_model_id, local_files_only=local_files_only)
            model = CLIPModel.from_pretrained(clip_model_id, local_files_only=local_files_only).to(device).eval()
            all_vecs = []
            with torch.no_grad():
                for start in range(0, len(images), batch_size):
                    batch = [im.convert("RGB") for im in images[start : start + batch_size]]
                    inputs = processor(images=batch, return_tensors="pt").to(device)
                    feats = model.get_image_features(**inputs).detach().cpu().numpy().astype(np.float32)
                    all_vecs.append(feats)
            embs = np.vstack(all_vecs)
            faiss.normalize_L2(embs)
            return embs, f"clip_vitb32 ({clip_model_id}, {device})", None

        raise ValueError(f"Unsupported dedup backbone: {backbone}")
    except Exception as exc:
        reason = f"{type(exc).__name__}: {str(exc)[:180]}"
        return _extract_hog_embeddings(images), "hog_fallback", reason


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def run_content_aware_dedup(
    records: list[dict[str, Any]],
    images: list[Image.Image],
    *,
    backbone: str = "dinov2_vits14",
    model_id: str = "facebook/dinov2-small",
    clip_model_id: str = "openai/clip-vit-base-patch32",
    phash_hamming_threshold: int = 6,
    faiss_cosine_threshold: float = 0.96,
    content_similarity_threshold: float = 0.85,
    require_content_match_for_dedup: bool = True,
    local_files_only: bool = True,
    top_k: int = 8,
) -> dict[str, Any]:
    """Run pHash + FAISS visual near-duplicate clustering with content-aware disambiguation.

    Mutates each record in ``records`` to attach:
    - ``clean_image_sha256``, ``clean_phash``, ``content_hash``
    - ``dup_cluster_id`` (shared ONLY by true duplicates)
    - ``dedup_keep`` (bool), ``dedup_reason`` (``unique`` | ``true_near_duplicate`` | ``exact_binary_duplicate``)
    - ``same_template_diff_content`` (bool)
    """
    n = len(records)
    assert n == len(images), "records and images must have identical length"
    if n == 0:
        return {
            "backbone_requested": backbone,
            "backbone_used": backbone,
            "fallback_reason": None,
            "total_records": 0,
            "kept_records": 0,
            "exact_binary_duplicates": 0,
            "true_near_duplicates_dropped": 0,
            "same_template_diff_content_pairs": 0,
            "same_template_diff_content_records": 0,
            "unique_clusters": 0,
        }

    sha_list = [compute_image_sha256(im) for im in images]
    phash_list = [compute_phash(im) for im in images]
    sigs = [canonical_content_signature(rec) for rec in records]

    embs, backbone_used, fallback_reason = extract_visual_embeddings(
        images,
        backbone=backbone,
        model_id=model_id,
        clip_model_id=clip_model_id,
        local_files_only=local_files_only,
    )

    dim = embs.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embs)
    k = min(top_k, n)
    sims, nbrs = index.search(embs, k)

    # Candidate visually similar pairs from FAISS top-k AND exact SHA/pHash matches
    candidate_pairs: set[tuple[int, int]] = set()
    for i in range(n):
        for rank in range(k):
            j = int(nbrs[i, rank])
            if j <= i or j < 0:
                continue
            if float(sims[i, rank]) >= faiss_cosine_threshold:
                candidate_pairs.add((i, j))

    # Also check exact SHA-256 and pHash <= threshold across records (fast for pilot/medium scale)
    sha_buckets: dict[str, list[int]] = {}
    for i, h in enumerate(sha_list):
        sha_buckets.setdefault(h, []).append(i)
    for idxs in sha_buckets.values():
        if len(idxs) > 1:
            for a_i in range(len(idxs)):
                for b_i in range(a_i + 1, len(idxs)):
                    candidate_pairs.add((idxs[a_i], idxs[b_i]))

    if n <= 6000:
        phash_ints = [int(h, 16) for h in phash_list]
        for i in range(n):
            hi = phash_ints[i]
            for j in range(i + 1, n):
                if (hi ^ phash_ints[j]).bit_count() <= phash_hamming_threshold:
                    candidate_pairs.add((i, j))

    uf = _UnionFind(n)
    same_tpl_diff_content_pairs = 0
    same_tpl_diff_content_flags = [False] * n
    exact_dup_pairs: set[tuple[int, int]] = set()
    pair_cos_map: dict[tuple[int, int], float] = {}
    for i in range(n):
        for rank in range(k):
            j = int(nbrs[i, rank])
            if j > i and j >= 0:
                pair_cos_map[(i, j)] = float(sims[i, rank])
            elif 0 <= j < i:
                pair_cos_map.setdefault((j, i), float(sims[i, rank]))

    phash_ints_all = [int(h, 16) for h in phash_list]
    dropped_pair_details: list[dict[str, Any]] = []
    same_tpl_examples: list[dict[str, Any]] = []
    borderline_kept_pairs: list[dict[str, Any]] = []

    for i, j in sorted(candidate_pairs):
        is_exact_bin = sha_list[i] == sha_list[j]
        c_sim = content_similarity(sigs[i], sigs[j])
        p_dist = (phash_ints_all[i] ^ phash_ints_all[j]).bit_count()
        cos_val = pair_cos_map.get((i, j), float(np.dot(embs[i], embs[j])))
        if is_exact_bin or (not require_content_match_for_dedup) or (c_sim >= content_similarity_threshold):
            uf.union(i, j)
            if is_exact_bin:
                exact_dup_pairs.add((i, j))
            if len(dropped_pair_details) < 120:
                dropped_pair_details.append({
                    "id_a": records[i]["sample_id"],
                    "id_b": records[j]["sample_id"],
                    "task_a": records[i].get("task"),
                    "task_b": records[j].get("task"),
                    "template_a": records[i].get("template_id"),
                    "template_b": records[j].get("template_id"),
                    "exact_binary": is_exact_bin,
                    "phash_dist": p_dist,
                    "faiss_cosine": round(cos_val, 4),
                    "content_sim": round(c_sim, 4),
                    "summary_a": (records[i].get("target") or {}).get("summary", ""),
                    "summary_b": (records[j].get("target") or {}).get("summary", ""),
                })
        else:
            # Medical template collision: visually near-identical layout, DIFFERENT clinical content -> PRESERVE!
            same_tpl_diff_content_pairs += 1
            same_tpl_diff_content_flags[i] = True
            same_tpl_diff_content_flags[j] = True
            if c_sim >= 0.55 and len(borderline_kept_pairs) < 80:
                borderline_kept_pairs.append({
                    "id_a": records[i]["sample_id"],
                    "id_b": records[j]["sample_id"],
                    "task_a": records[i].get("task"),
                    "template_a": records[i].get("template_id"),
                    "phash_dist": p_dist,
                    "faiss_cosine": round(cos_val, 4),
                    "content_sim": round(c_sim, 4),
                    "summary_a": (records[i].get("target") or {}).get("summary", ""),
                    "summary_b": (records[j].get("target") or {}).get("summary", ""),
                })
            elif len(same_tpl_examples) < 40 and cos_val >= faiss_cosine_threshold:
                same_tpl_examples.append({
                    "id_a": records[i]["sample_id"],
                    "id_b": records[j]["sample_id"],
                    "template_a": records[i].get("template_id"),
                    "phash_dist": p_dist,
                    "faiss_cosine": round(cos_val, 4),
                    "content_sim": round(c_sim, 4),
                    "summary_a": (records[i].get("target") or {}).get("summary", ""),
                    "summary_b": (records[j].get("target") or {}).get("summary", ""),
                })

    cluster_members: dict[int, list[int]] = {}
    for i in range(n):
        root = uf.find(i)
        cluster_members.setdefault(root, []).append(i)

    exact_binary_dropped = 0
    near_dup_dropped = 0
    for root, members in cluster_members.items():
        cluster_id = f"clu_{root:05d}"
        rep = members[0]
        for idx in members:
            rec = records[idx]
            rec["clean_image_sha256"] = sha_list[idx]
            rec["clean_phash"] = phash_list[idx]
            rec["content_hash"] = sigs[idx][0]
            if rec.get("task") == "low_quality_reject" and rec.get("render_spec"):
                rec["underlying_spec_hash"] = hashlib.sha256(
                    json.dumps(rec["render_spec"], ensure_ascii=False, sort_keys=True).encode("utf-8")
                ).hexdigest()[:12]
            rec["dup_cluster_id"] = cluster_id
            rec["same_template_diff_content"] = same_tpl_diff_content_flags[idx]
            if idx == rep:
                rec["dedup_keep"] = True
                rec["dedup_reason"] = "unique"
            else:
                rec["dedup_keep"] = False
                if sha_list[idx] == sha_list[rep]:
                    rec["dedup_reason"] = "exact_binary_duplicate"
                    exact_binary_dropped += 1
                else:
                    rec["dedup_reason"] = "true_near_duplicate"
                    near_dup_dropped += 1

    kept_records = sum(1 for r in records if r["dedup_keep"])
    return {
        "backbone_requested": backbone,
        "backbone_used": backbone_used,
        "fallback_reason": fallback_reason,
        "phash_hamming_threshold": phash_hamming_threshold,
        "faiss_cosine_threshold": faiss_cosine_threshold,
        "content_similarity_threshold": content_similarity_threshold,
        "require_content_match_for_dedup": require_content_match_for_dedup,
        "total_records": n,
        "kept_records": kept_records,
        "exact_binary_duplicates": exact_binary_dropped,
        "true_near_duplicates_dropped": near_dup_dropped,
        "same_template_diff_content_pairs": same_tpl_diff_content_pairs,
        "same_template_diff_content_records": sum(1 for f in same_tpl_diff_content_flags if f),
        "unique_clusters": len(cluster_members),
        "embedding_dim": int(dim),
        "pair_diagnostics": {
            "dropped_pairs_sample": dropped_pair_details,
            "borderline_kept_pairs": sorted(borderline_kept_pairs, key=lambda x: (-x["content_sim"], -x["faiss_cosine"])),
            "same_template_diff_content_examples": same_tpl_examples[:20],
        },
    }
