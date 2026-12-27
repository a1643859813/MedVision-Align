#!/usr/bin/env python3
"""Fetch open-licensed (CC0 / CC-BY / CC-BY-SA / PD) real-world medical device & medication photos
from the official Wikimedia Commons API for Sim-to-Real evaluation (`real_cc_photo_test`).

Strict provenance & license compliance:
- Only accepts explicit open licenses (CC0, CC-BY, CC-BY-SA, Public domain).
- Records exact Wikimedia title, source URL, author, license, SHA-256, and quality metrics.
- Raw images are stored under gitignored `data/real_cc_photo_test/images/`.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any
from urllib import parse, request

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from medvision_align.data.quality_metrics import compute_quality_metrics  # noqa: E402

API_URL = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "MedVision-Align-Academic-Eval/1.0 (https://github.com/a1643859813/MedVision-Align)"

ALLOWED_LICENSE_PATTERNS = (
    r"^cc0",
    r"^cc[- ]by",
    r"public domain",
    r"^pd[- ]",
)

SEARCH_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("bp_monitor", "Category:Digital_sphygmomanometers"),
    ("bp_monitor", "Category:Sphygmomanometers"),
    ("glucometer", "Category:Glucose_meters"),
    ("thermometer", "Category:Digital_thermometers"),
    ("medication_box", "Category:Ibuprofen_packaging"),
    ("medication_box", "Category:Paracetamol_packaging"),
    ("medication_box", "Category:Aspirin_packaging"),
    ("medication_box", "Category:Antibiotic_packaging"),
    ("medication_box", "Category:Pharmaceutical_packaging"),
)


def _strip_html(val: str) -> str:
    return re.sub(r"<[^>]+>", "", val or "").strip()


def _license_ok(lic: str) -> bool:
    low = lic.strip().lower()
    return any(re.search(pat, low) for pat in ALLOWED_LICENSE_PATTERNS)


def _http_get_bytes(url: str, *, timeout: float = 25.0) -> bytes:
    import shutil
    import subprocess

    curl_bin = shutil.which("curl.exe") or shutil.which("curl")
    if curl_bin:
        cmd = [curl_bin, "-sSL", "--max-time", str(int(timeout)), "-A", USER_AGENT]
        proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY")
        if proxy:
            cmd += ["--proxy", proxy]
        cmd.append(url)
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout
        raise RuntimeError(f"curl failed ({proc.returncode}): {proc.stderr.decode('utf-8', errors='ignore')[:160]}")
    req = request.Request(url, headers={"User-Agent": USER_AGENT})
    with request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _list_category_files(cat_title: str, *, limit: int = 20) -> list[dict[str, Any]]:
    params = {
        "action": "query",
        "format": "json",
        "generator": "categorymembers",
        "gcmtitle": cat_title,
        "gcmtype": "file",
        "gcmlimit": str(limit),
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": "1024",
    }
    url = API_URL + "?" + parse.urlencode(params)
    data = json.loads(_http_get_bytes(url).decode("utf-8"))
    pages = (data.get("query") or {}).get("pages") or {}
    return list(pages.values())


def main() -> int:
    p = argparse.ArgumentParser(description="Fetch CC-licensed real medical photos from Wikimedia Commons.")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "real_cc_photo_test")
    p.add_argument("--max-per-category", type=int, default=6)
    p.add_argument("--max-total", type=int, default=24)
    args = p.parse_args()

    img_dir = args.out_dir / "images"
    manifests_dir = args.out_dir / "manifests"
    img_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    collected: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    cat_counts: dict[str, int] = {}

    for category, cat_title in SEARCH_CATEGORIES:
        if len(collected) >= args.max_total:
            break
        if cat_counts.get(category, 0) >= args.max_per_category:
            continue
        try:
            pages = _list_category_files(cat_title, limit=20)
        except Exception as exc:
            print(f"[WARN] Category fetch failed for '{cat_title}': {exc}", file=sys.stderr)
            continue

        for page in pages:
            if len(collected) >= args.max_total or cat_counts.get(category, 0) >= args.max_per_category:
                break
            title = str(page.get("title") or "")
            if not title or title in seen_titles:
                continue
            ii_list = page.get("imageinfo") or []
            if not ii_list:
                continue
            ii = ii_list[0]
            mime = str(ii.get("mime") or "")
            if mime not in {"image/jpeg", "image/png"}:
                continue
            w, h = int(ii.get("width") or 0), int(ii.get("height") or 0)
            if min(w, h) < 320:
                continue

            meta = ii.get("extmetadata") or {}
            lic = _strip_html((meta.get("LicenseShortName") or {}).get("value", ""))
            if not _license_ok(lic):
                continue

            dl_url = ii.get("thumburl") or ii.get("url")
            desc_url = ii.get("descriptionurl") or ""
            author = _strip_html((meta.get("Artist") or {}).get("value", "Unknown"))
            if not dl_url:
                continue

            try:
                raw = _http_get_bytes(dl_url)
                im = Image.open(io.BytesIO(raw)).convert("RGB")
            except Exception as exc:
                print(f"[WARN] Download failed for {title}: {exc}", file=sys.stderr)
                continue

            idx = len(collected) + 1
            sid = f"real_cc_{category}_{idx:03d}"
            rel_path = f"images/{sid}.png"
            im.save(args.out_dir / rel_path, format="PNG")
            sha = hashlib.sha256((args.out_dir / rel_path).read_bytes()).hexdigest()
            qm = compute_quality_metrics(im)

            seen_titles.add(title)
            cat_counts[category] = cat_counts.get(category, 0) + 1
            collected.append({
                "sample_id": sid,
                "category": category,
                "wikimedia_title": title,
                "source_page_url": desc_url,
                "download_url": dl_url,
                "author": author[:120],
                "license": lic,
                "contains_pii": False,
                "image_path": rel_path,
                "sha256": sha,
                "quality_metrics": qm,
            })
            print(f"  [{idx:02d}] {sid} | {lic} | {title}")
            time.sleep(0.25)

    prov_path = manifests_dir / "provenance.json"
    prov_path.write_text(json.dumps({"total": len(collected), "category_counts": cat_counts, "items": collected}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Downloaded {len(collected)} CC-licensed real photos -> {args.out_dir}")
    print(f"     Provenance manifest -> {prov_path}")
    return 0 if collected else 1


if __name__ == "__main__":
    raise SystemExit(main())
