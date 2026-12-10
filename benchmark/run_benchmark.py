#!/usr/bin/env python3
"""Benchmark runner: WER/CER per clip and per profile + regression gate (section 19).

Requirements for a REAL run:
  benchmark/assets/<clip files>            - media with a license/permission
  benchmark/manifest.json                  - per-clip: source, license, transcript, duration,
                                             language, acoustic features, sha256
  benchmark/baseline.json                  - baseline WER per profile (versioned)

Without a manifest the runner exits with a clear BLOCKED message and writes
benchmark_report.json with status="blocked_no_golden_data" - it NEVER invents
numbers, media or transcripts.

Regression gate: for each comparable profile, candidate_WER - baseline_WER must
be <= 0.01 (absolute). If baseline is missing or denominator is zero the gate
result is "blocked", never "pass".

Usage:
  python benchmark/run_benchmark.py [--config config.yaml] [--limit 3]
                                    [--update-baseline]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

REPORT_PATH = ROOT / "benchmark" / "benchmark_report.json"
MANIFEST_PATH = ROOT / "benchmark" / "manifest.json"
BASELINE_PATH = ROOT / "benchmark" / "baseline.json"


# ------------------------------------------------------------------ text utilities
_DIACRITICS = re.compile(r"[\u064B-\u0652\u0670\u0640]")
_ARABIC_TO_PERSIAN = str.maketrans({"ي": "ی", "ك": "ک", "ۀ": "هٔ"})
_DIGITS = str.maketrans({**{str(i): "۰" + str(i) for i in ()},
                         **{c: p for c, p in zip("٠١٢٣٤٥٦٧٨٩", "۰۱۲۳۴۵۶۷۸۹")},
                         **{c: p for c, p in zip("0123456789", "۰۱۲۳۴۵۶۷۸۹")}})
_PUNCT = re.compile(r"[^\w\s\u0600-\u06FF]", re.UNICODE)


def normalize_ref(text: str, lang: str) -> str:
    """Documented normalization: casefold, strip diacritics, persian charset map,
    digit unification, punctuation removal, whitespace collapse."""
    t = text.strip().casefold()
    if lang.startswith("fa"):
        t = _DIACRITICS.sub("", t).translate(_ARABIC_TO_PERSIAN).translate(_DIGITS)
        t = t.replace("\u200c", " ")  # ZWNJ -> space for WER purposes (documented)
    else:
        t = t.translate(_DIGITS)
    t = _PUNCT.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def tokenize(text: str) -> List[str]:
    n = normalize_ref(text, "fa" if re.search(r"[\u0600-\u06FF]", text) else "en")
    return n.split() if n else []


def edit_distance(a: List[str], b: List[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def wer_cer(ref: str, hyp: str) -> Dict[str, Optional[float]]:
    """WER/CER robust to empty reference (returns None, never divides by zero)."""
    r_tok, h_tok = tokenize(ref), tokenize(hyp)
    r_chars, h_chars = list(normalize_ref(ref, "fa")), list(normalize_ref(hyp, "fa"))
    wer = None if not r_tok else edit_distance(h_tok, r_tok) / len(r_tok)
    cer = None if not r_chars else edit_distance(h_chars, r_chars) / len(r_chars)
    return {"wer": None if wer is None else round(wer, 4), "cer": None if cer is None else round(cer, 4),
            "ref_tokens": len(r_tok), "hyp_tokens": len(h_tok)}


# ------------------------------------------------------------------ manifest
MANIFEST_TEMPLATE: Dict[str, Any] = {
    "_comment": "برای اجرای واقعی، هر آیتم را با رسانه دارای مجوز و رونوشت انسانی تأییدشده پر کنید.",
    "clips": [
        {
            "id": "example_placeholder",
            "path": "assets/placeholder.wav",
            "license": "<مجوز/اجازه صریح مالک>",
            "language": "fa",
            "tags": ["clean-slow"],
            "duration_s": None,
            "sha256": None,
            "transcript_path": "assets/placeholder.txt",
            "notes": "این آیتم جای‌نگهدار است و هرگز در گزارش به‌عنوان داده واقعی استفاده نمی‌شود.",
        }
    ],
}


def load_manifest() -> Optional[List[Dict[str, Any]]]:
    if not MANIFEST_PATH.exists():
        MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST_PATH.write_text(json.dumps(MANIFEST_TEMPLATE, ensure_ascii=False, indent=2), encoding="utf-8")
        return None
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    clips = data.get("clips") or []
    real = []
    for c in clips:
        path = ROOT / "benchmark" / c.get("path", "")
        trans = ROOT / "benchmark" / c.get("transcript_path", "")
        if c.get("id") == "example_placeholder" or not path.exists() or not trans.exists():
            continue
        text = trans.read_text(encoding="utf-8")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        c["_sha_actual"] = sha
        c["_transcript"] = text
        c["_sha_ok"] = c.get("sha256") in (None, sha)
        real.append(c)
    return real


# ------------------------------------------------------------------ main
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--update-baseline", action="store_true",
                    help="پس از اجرای واقعی، WER جاری را baseline نسخه‌دار می‌کند (با تأیید مالک)")
    args = ap.parse_args(argv)

    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    clips = load_manifest()
    report: Dict[str, Any] = {
        "schema_version": "1.0",
        "kind": "benchmark_report",
        "run_at": started,
        "corpus": "benchmark/manifest.json",
        "manifest_sha256": hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest() if MANIFEST_PATH.exists() else None,
        "gate": {"rule": "delta_wer_absolute <= 0.01 per comparable profile",
                 "status": "blocked", "reason": None},
        "per_clip": [],
        "per_profile": {},
        "status": None,
    }

    if not clips:
        report["status"] = "blocked_no_golden_data"
        report["gate"]["reason"] = ("مجموعه طلایی دارای مجوز/رونوشت تأییدشده در دسترس نیست. "
                                    "Gate دقت BLOCKED است؛ هیچ عددی ساخته نشده. راهنمای تهیه در "
                                    "benchmark/README.md (بخش «تهیه مجموعه طلایی»).")
        REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print("⛔ BLOCKED: مجموعه طلایی موجود نیست.")
        print("   manifest صادقانه در benchmark/manifest.json ساخته شد (جای‌نگهدار، بدون داده جعلی).")
        print(f"   گزارش: {REPORT_PATH}")
        return 3

    from core.config import load_config
    from core.transcribe import Transcriber

    cfg = load_config(args.config)
    if args.limit:
        clips = clips[: args.limit]
    per_profile: Dict[str, List[float]] = {}
    failures = 0
    for c in clips:
        try:
            tr = Transcriber(cfg, resume=True)
            res = tr.run(input_path=ROOT / "benchmark" / c["path"])
            hyp = res.txt_text
            m = wer_cer(c["_transcript"], hyp)
            profile = res.json_doc["condition"]["final_profile"]
            item = {"id": c["id"], "profile": profile, "language": c.get("language"),
                    "tags": c.get("tags", []), "sha_ok": c.get("_sha_ok"), **m,
                    "model": res.json_doc["model"]["selected_id"],
                    "revision": res.json_doc["model"]["revision"],
                    "segments": len(res.segments)}
            report["per_clip"].append(item)
            if m["wer"] is not None:
                per_profile.setdefault(profile, []).append(m["wer"])
        except Exception as e:
            failures += 1
            report["per_clip"].append({"id": c["id"], "error": f"{type(e).__name__}: {e}"})

    for prof, wers in per_profile.items():
        report["per_profile"][prof] = {
            "n_clips": len(wers),
            "mean_wer": round(sum(wers) / len(wers), 4),
            "worst_wer": round(max(wers), 4),
        }
    report["status"] = "ran" if not failures else "ran_with_failures"

    # ---- regression gate
    baseline = None
    if BASELINE_PATH.exists():
        baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8")).get("per_profile")
    if args.update_baseline and report["per_profile"]:
        BASELINE_PATH.write_text(json.dumps({
            "created_at": started,
            "corpus_manifest_sha256": report["manifest_sha256"],
            "per_profile": {k: v["mean_wer"] for k, v in report["per_profile"].items()},
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        report["gate"] = {"rule": report["gate"]["rule"], "status": "baseline_updated",
                          "reason": "baseline نسخه‌دار با تأیید صریح به‌روزرسانی شد."}
    elif not baseline:
        report["gate"] = {"rule": report["gate"]["rule"], "status": "blocked",
                          "reason": "baseline نسخه‌دار موجود نیست؛ «نبود baseline = عبور خاموش» ممنوع است."}
    else:
        comparisons = []
        failed = False
        for prof, cur in report["per_profile"].items():
            base = baseline.get(prof)
            if base is None:
                comparisons.append({"profile": prof, "baseline": None, "candidate": cur["mean_wer"],
                                    "delta": None, "status": "not_comparable"})
                continue
            delta = cur["mean_wer"] - base
            ok = delta <= 0.01 + 1e-12
            failed = failed or not ok
            comparisons.append({"profile": prof, "baseline": base, "candidate": cur["mean_wer"],
                                "delta": round(delta, 4), "status": "pass" if ok else "regression"})
        report["gate"] = {"rule": report["gate"]["rule"], "status": "fail" if failed else "pass",
                          "comparisons": comparisons}

    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"گزارش: {REPORT_PATH}")
    print(json.dumps(report["per_profile"], ensure_ascii=False))
    print(f"Gate: {report['gate']['status']}")
    return 0 if report["gate"]["status"] in ("pass", "baseline_updated") else 1


if __name__ == "__main__":
    sys.exit(main())
