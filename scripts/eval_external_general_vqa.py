#!/usr/bin/env python3
"""External General VQA Regression Evaluator (DocVQA ANLS + ChartQA Relaxed Acc + JSON Contamination).

Purpose:
Evaluates whether medical QLoRA fine-tuning (Group D / Group E) causes catastrophic
forgetting or 'medical JSON format compulsion' on external, unseen general document &
chart benchmarks (DocVQA val + ChartQA test), using a unified neutral VQA prompt.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib import request

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from medvision_align.eval.metrics import compute_anls  # noqa: E402

NEUTRAL_GENERAL_VQA_PROMPT = (
    "Answer the question concisely based on the image. "
    "Output ONLY the exact short answer (a word, phrase, or number). "
    "Do NOT output JSON, markdown code fences, or extra explanation."
)

MEDICAL_JSON_CONTAMINATION_PATTERNS = (
    '"image_type"',
    '"lab_items"',
    '"native_conflicts"',
    '"anomaly_flags"',
    '"device_reading"',
    '"medication"',
)


def detect_medical_json_contamination(raw_text: str) -> bool:
    """Return True if a model wrongly emits medical JSON schema keys on a general VQA task."""
    if not raw_text:
        return False
    return any(tok in raw_text for tok in MEDICAL_JSON_CONTAMINATION_PATTERNS)


def _try_parse_number(text: str) -> float | None:
    cleaned = text.strip().replace(",", "").replace("$", "").replace("¥", "")
    is_pct = cleaned.endswith("%")
    if is_pct:
        cleaned = cleaned[:-1].strip()
    m = re.fullmatch(r"[-+]?\d+(?:\.\d+)?", cleaned)
    if not m:
        return None
    val = float(cleaned)
    return val / 100.0 if is_pct else val


def compute_chartqa_relaxed_acc(gold_answers: list[str], pred: str, tol: float = 0.05) -> float:
    """Official ChartQA Relaxed Accuracy (exact string match OR within +-5% numerical tolerance)."""
    p = pred.strip().lower()
    if not p:
        return 0.0
    p_num = _try_parse_number(p)
    for g in gold_answers:
        g_clean = str(g).strip().lower()
        if p == g_clean:
            return 1.0
        g_num = _try_parse_number(g_clean)
        if p_num is not None and g_num is not None:
            if g_num == 0.0:
                if abs(p_num) <= 1e-6:
                    return 1.0
            elif abs(p_num - g_num) / abs(g_num) <= tol:
                return 1.0
    return 0.0


def compute_docvqa_anls(gold_answers: list[str], pred: str) -> float:
    """Official DocVQA ANLS (max normalized Levenshtein similarity across reference answers)."""
    if not gold_answers:
        return 0.0
    return max(compute_anls(str(g), pred) for g in gold_answers)


def evaluate_external_predictions(
    gold_records: list[dict[str, Any]],
    pred_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Score DocVQA and ChartQA predictions and measure medical JSON contamination."""
    by_bench: dict[str, list[dict[str, Any]]] = {"docvqa": [], "chartqa": []}
    for r in gold_records:
        b = str(r.get("benchmark", "")).lower()
        if b in by_bench:
            by_bench[b].append(r)

    report: dict[str, Any] = {}
    for bench, recs in by_bench.items():
        if not recs:
            continue
        scores: list[float] = []
        contaminated = 0
        empty_preds = 0
        latencies: list[float] = []
        for r in recs:
            pe = pred_by_id.get(r["sample_id"]) or {}
            raw = str(pe.get("raw_text") or "").strip()
            if pe.get("latency_ms") is not None:
                latencies.append(float(pe["latency_ms"]))
            if not raw:
                empty_preds += 1
            if detect_medical_json_contamination(raw):
                contaminated += 1
            ans_list = r.get("answers") or []
            if bench == "docvqa":
                scores.append(compute_docvqa_anls(ans_list, raw))
            else:
                scores.append(compute_chartqa_relaxed_acc(ans_list, raw))
        report[bench] = {
            "total": len(recs),
            "metric_name": "ANLS" if bench == "docvqa" else "Relaxed_Acc_5pct",
            "score": round(float(np.mean(scores)), 4),
            "medical_json_contamination_count": contaminated,
            "medical_json_contamination_rate": round(contaminated / len(recs), 4),
            "empty_count": empty_preds,
            "latency_p50_ms": round(float(np.percentile(latencies, 50)), 2) if latencies else 0.0,
        }
    return report


def _infer_one(
    rec: dict[str, Any],
    *,
    data_dir: Path,
    base_url: str,
    api_key: str,
    model: str,
    max_tokens: int,
    timeout: float,
    max_image_side: int = 1280,
) -> dict[str, Any]:
    import io
    from PIL import Image

    img_path = data_dir / rec["image_path"]
    im = Image.open(img_path).convert("RGB")
    if max(im.size) > max_image_side:
        im.thumbnail((max_image_side, max_image_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": NEUTRAL_GENERAL_VQA_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": rec["question"]},
                ],
            },
        ],
    }
    req = request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return {
            "sample_id": rec["sample_id"],
            "benchmark": rec["benchmark"],
            "raw_text": body["choices"][0]["message"]["content"],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error": None,
        }
    except Exception as exc:
        return {
            "sample_id": rec["sample_id"],
            "benchmark": rec["benchmark"],
            "raw_text": "",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "error": f"{type(exc).__name__}: {exc}",
        }


def main() -> int:
    p = argparse.ArgumentParser(description="Infer and/or evaluate external DocVQA + ChartQA regression.")
    p.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "external_general_vqa")
    p.add_argument("--gold-jsonl", type=Path, default=None)
    p.add_argument("--pred-jsonl", type=Path, required=True)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--infer", action="store_true", help="Run OpenAI-compatible vLLM inference before scoring.")
    p.add_argument("--base-url", type=str, default=os.environ.get("VLM_BASE_URL", "http://127.0.0.1:8000/v1"))
    p.add_argument("--api-key", type=str, default=os.environ.get("VLM_API_KEY", "EMPTY"))
    p.add_argument("--model", type=str, default="qwen25-vl-base")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=128)
    args = p.parse_args()

    gold_path = args.gold_jsonl or (args.data_dir / "splits" / "external_general_vqa.jsonl")
    gold_recs = [json.loads(l) for l in gold_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    if args.infer:
        existing = set()
        if args.pred_jsonl.is_file():
            for l in args.pred_jsonl.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    existing.add(json.loads(l)["sample_id"])
        todo = [r for r in gold_recs if r["sample_id"] not in existing]
        args.pred_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.pred_jsonl.open("a", encoding="utf-8") as fh:
            with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
                futs = [
                    pool.submit(
                        _infer_one,
                        r,
                        data_dir=args.data_dir,
                        base_url=args.base_url,
                        api_key=args.api_key,
                        model=args.model,
                        max_tokens=args.max_tokens,
                        timeout=60.0,
                    )
                    for r in todo
                ]
                done = 0
                for fut in as_completed(futs):
                    fh.write(json.dumps(fut.result(), ensure_ascii=False) + "\n")
                    fh.flush()
                    done += 1
                    if done % 50 == 0 or done == len(todo):
                        print(f"  external_vqa progress: {done}/{len(todo)}")

    preds = {json.loads(l)["sample_id"]: json.loads(l) for l in args.pred_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()}
    report = evaluate_external_predictions(gold_recs, preds)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
