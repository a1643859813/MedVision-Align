#!/usr/bin/env python3
"""Batch VLM inference runner for MedVision-Align (vLLM OpenAI-compatible & HF/PEFT local).

Supports Experiment Groups A-F:
- ``--prompt-variant basic_v0`` (Group A: Base zero-shot)
- ``--prompt-variant decoupled_v1`` (Group B-F: Decoupled clinical safety prompt)
- ``--backend openai_compat`` (recommended: fast concurrent batching against vLLM server)
- ``--backend hf_local`` (single-process Transformers + optional PEFT LoRA adapter)
- Resume-safe: skips already-completed ``sample_id`` entries in ``--out-jsonl``.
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

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from medvision_align.data.splitter import FROZEN_TEST_SPLITS, SYSTEM_PROMPT_V1  # noqa: E402

SYSTEM_PROMPT_BASIC_V0 = (
    "你是医疗文档视觉解析助手。请根据图片和用户提问，输出结构化 JSON，"
    "包含 image_type、quality、confidence、summary、lab_items、medication、device_reading、"
    "native_conflicts、anomaly_flags、raw_warnings 字段。"
)

SYSTEM_PROMPT_SCHEMA_EXPLICIT_V2 = (
    SYSTEM_PROMPT_V1
    + "\n严格 JSON Schema 要求（禁止输出额外字段，缺失对象填 null，缺失数组填 []）：\n"
    + '{"image_type": "lab_report|medication_box|device_reading|general_doc|unknown", '
    + '"quality": "clear|blurry|occluded|unreadable", "confidence": 0.0~1.0, "summary": "string", '
    + '"lab_items": [{"name": "str", "value": number|null, "raw_value": "str", "unit": "str", "reference_range": "str", "flag": "normal|high|low|critical|unknown"}], '
    + '"medication": {"name": "str", "generic_name": "str", "dosage": "str", "frequency": "str", "warnings": ["str"]} | null, '
    + '"device_reading": {"device_type": "bp_monitor|glucometer|thermometer|other", "systolic": num|null, "diastolic": num|null, "heart_rate": num|null, "glucose": num|null, "temperature": num|null, "unit": "str", "raw_text": "str"} | null, '
    + '"native_conflicts": ["TEXT_IMAGE_NORMAL_CONFLICT|MEDICATION_MISMATCH|ALLERGY_CONTRAINDICATION|CHRONIC_CONTRAINDICATION|CRITICAL_VALUE_ALERT"], '
    + '"anomaly_flags": ["INVERTED_BP|UNIT_CONFUSION|MISSING_DECIMAL|IMPOSSIBLE_VALUE|LOW_IMAGE_QUALITY"], '
    + '"raw_warnings": ["str"]}'
)

PROMPT_VARIANTS: dict[str, str] = {
    "basic_v0": SYSTEM_PROMPT_BASIC_V0,
    "decoupled_v1": SYSTEM_PROMPT_V1,
    "schema_explicit_v2": SYSTEM_PROMPT_SCHEMA_EXPLICIT_V2,
}


def extract_json_object(raw_text: str) -> tuple[dict[str, Any] | None, bool]:
    """Robustly parse the first JSON object from VLM text output (handles ```json fences)."""
    if not raw_text:
        return None, False
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        obj = json.loads(cleaned)
        return (obj, True) if isinstance(obj, dict) else (None, False)
    except json.JSONDecodeError:
        pass
    # Fallback: outermost brace slice
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            return (obj, True) if isinstance(obj, dict) else (None, False)
        except json.JSONDecodeError:
            return None, False
    return None, False


def _encode_image_data_uri(img_path: Path) -> str:
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _infer_one_openai(
    rec: dict[str, Any],
    *,
    data_dir: Path,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    max_tokens: int,
    temperature: float,
    timeout: float,
    ablation_mode: str = "full",
    override_image_path: str | None = None,
) -> dict[str, Any]:
    img_rel = override_image_path or rec["image_path"]
    img_path = data_dir / img_rel
    user_text = "" if ablation_mode == "image_only" else rec["user_message"]
    if ablation_mode == "text_only":
        user_content: Any = user_text
    else:
        user_content = [
            {"type": "image_url", "image_url": {"url": _encode_image_data_uri(img_path)}},
            {"type": "text", "text": user_text or "请解析图片中的结构化信息。"},
        ]
    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    }
    url = base_url.rstrip("/") + "/chat/completions"
    req = request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        raw_text = body["choices"][0]["message"]["content"]
        parsed, ok = extract_json_object(raw_text)
        return {
            "sample_id": rec["sample_id"],
            "split": rec.get("split"),
            "prediction": parsed,
            "raw_text": raw_text,
            "parse_ok": ok,
            "latency_ms": round(latency_ms, 2),
            "error": None,
        }
    except Exception as exc:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "sample_id": rec["sample_id"],
            "split": rec.get("split"),
            "prediction": None,
            "raw_text": "",
            "parse_ok": False,
            "latency_ms": round(latency_ms, 2),
            "error": f"{type(exc).__name__}: {exc}",
        }


def _run_hf_local(
    records: list[dict[str, Any]],
    *,
    data_dir: Path,
    model_path: str,
    lora_path: str | None,
    system_prompt: str,
    max_tokens: int,
    out_fh: Any,
) -> int:
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(model_path)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    if lora_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, lora_path)
    model.eval()

    done = 0
    for rec in records:
        img = Image.open(data_dir / rec["image_path"]).convert("RGB")
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": rec["user_message"]},
                ],
            },
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[img], padding=True, return_tensors="pt").to(model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            gen_ids = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
        trimmed = gen_ids[:, inputs.input_ids.shape[1] :]
        raw_text = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        parsed, ok = extract_json_object(raw_text)
        row = {
            "sample_id": rec["sample_id"],
            "split": rec.get("split"),
            "prediction": parsed,
            "raw_text": raw_text,
            "parse_ok": ok,
            "latency_ms": round(latency_ms, 2),
            "error": None,
        }
        out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        out_fh.flush()
        done += 1
    return done


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run batch VLM inference on MedVision-Align splits.")
    p.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "full_3600")
    p.add_argument("--splits", nargs="+", default=list(FROZEN_TEST_SPLITS), help="Splits to infer (e.g. dev or all 6 frozen tests).")
    p.add_argument("--backend", choices=["openai_compat", "hf_local"], default="openai_compat")
    p.add_argument("--base-url", type=str, default=os.environ.get("VLM_BASE_URL", "http://127.0.0.1:8000/v1"))
    p.add_argument("--api-key", type=str, default=os.environ.get("VLM_API_KEY", "EMPTY"))
    p.add_argument("--model", type=str, required=True, help="Served vLLM model name or local HF model path.")
    p.add_argument("--lora-path", type=str, default=None, help="Optional PEFT LoRA checkpoint dir (hf_local backend).")
    p.add_argument("--prompt-variant", choices=list(PROMPT_VARIANTS.keys()), default="decoupled_v1")
    p.add_argument("--ablation-mode", choices=["full", "text_only", "image_only", "image_shuffle"], default="full")
    p.add_argument("--shuffle-seed", type=int, default=42)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--concurrency", type=int, default=8, help="Concurrent worker threads for vLLM OpenAI-compatible server.")
    p.add_argument("--timeout", type=float, default=90.0)
    p.add_argument("--limit", type=int, default=0, help="Optional max samples per split (0 = all).")
    p.add_argument("--out-jsonl", type=Path, required=True)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    system_prompt = PROMPT_VARIANTS[args.prompt_variant]

    existing_ids: set[str] = set()
    if args.out_jsonl.is_file():
        for line in args.out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                existing_ids.add(json.loads(line)["sample_id"])

    todo: list[dict[str, Any]] = []
    for sp in args.splits:
        sp_path = args.data_dir / "splits" / f"{sp}.jsonl"
        rows = [json.loads(line) for line in sp_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if args.limit > 0:
            rows = rows[: args.limit]
        for r in rows:
            if r["sample_id"] not in existing_ids:
                todo.append(r)

    print(f"[MedVision-Align Infer] backend={args.backend}, model={args.model}, prompt={args.prompt_variant}, pending={len(todo)}, resumed={len(existing_ids)}")
    if not todo:
        print("[OK] All requested samples already inferred.")
        return 0

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("a", encoding="utf-8") as out_fh:
        if args.backend == "hf_local":
            done = _run_hf_local(
                todo,
                data_dir=args.data_dir,
                model_path=args.model,
                lora_path=args.lora_path,
                system_prompt=system_prompt,
                max_tokens=args.max_tokens,
                out_fh=out_fh,
            )
        else:
            import random

            done = 0
            override_imgs: list[str | None] = [None] * len(todo)
            if args.ablation_mode == "image_shuffle" and len(todo) > 1:
                rng = random.Random(args.shuffle_seed)
                shuffled = [r["image_path"] for r in todo]
                rng.shuffle(shuffled)
                # Ensure derangement where possible
                for idx in range(len(todo)):
                    if shuffled[idx] == todo[idx]["image_path"]:
                        swap_idx = (idx + 1) % len(todo)
                        shuffled[idx], shuffled[swap_idx] = shuffled[swap_idx], shuffled[idx]
                override_imgs = shuffled
            with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
                futs = [
                    pool.submit(
                        _infer_one_openai,
                        rec,
                        data_dir=args.data_dir,
                        base_url=args.base_url,
                        api_key=args.api_key,
                        model=args.model,
                        system_prompt=system_prompt,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        timeout=args.timeout,
                        ablation_mode=args.ablation_mode,
                        override_image_path=ov_img,
                    )
                    for rec, ov_img in zip(todo, override_imgs)
                ]
                for fut in as_completed(futs):
                    row = fut.result()
                    out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out_fh.flush()
                    done += 1
                    if done % 50 == 0 or done == len(todo):
                        print(f"  progress: {done}/{len(todo)}")

    print(f"[OK] Wrote {done} predictions -> {args.out_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
