#!/usr/bin/env python3
"""CLI: single file or folder batch transcription (section 18, items 18.x).

Exit codes:
  0  all inputs succeeded
  1  at least one input failed
  2  configuration/usage error (nothing was processed)

--dry-run validates everything that is validatable without inference and prints
the redacted resolved config; it writes NO outputs and NO checkpoints.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.audio import human_duration  # noqa: E402
from core.config import Config, ConfigError, load_config, resolved_snapshot  # noqa: E402,F401
from core.errors import CoreError  # noqa: E402
from core.logging_setup import log_exception, setup_logging  # noqa: E402
from core.output import SCHEMA_VERSION, utc_now, write_json  # noqa: E402
from core.transcribe import Transcriber  # noqa: E402

# ویندوز: کنسول پیش‌فرض cp1256/cp437 است و چاپ فارسی UnicodeEncodeError می‌دهد.
# این کار همهٔ خروجی‌ها را UTF-8 می‌کند (روی همهٔ سکوها بی‌خطر است).
try:  # pragma: no cover - platform guard
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

DISCOVERY_ORDER_NOTE = "ترتیب قطعی: مسیر کامل به‌صورت casefold مرتب می‌شود (پایدار و مستند)."


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cli.py",
        description="رونویسی محلی فایل/پوشه صوتی و تصویری (فارسی/انگلیسی) با هسته Whisper",
    )
    p.add_argument("input", help="مسیر فایل یا پوشه ورودی")
    p.add_argument("--output", default="outputs", help="پوشه خروجی (پیش‌فرض: outputs)")
    p.add_argument("--config", default=None, help="مسیر config.yaml (پیش‌فرض: config.yaml پروژه)")
    p.add_argument("--resume", action="store_true", help="در صورت امکان از چک‌پوینت معتبر ادامه بده")
    p.add_argument("--dry-run", action="store_true", help="اعتبارسنجی و نمایش پیکربندی بدون رونویسی/نوشتن خروجی")
    p.add_argument("--language", choices=["auto", "fa", "en"], default=None, help="قفل زبان")
    p.add_argument("--profile", choices=["clean_slow", "clean_fast", "noisy", "unknown"], default=None,
                   help="پروفایل پردازش (override آگاهانه)")
    p.add_argument("--model", choices=["persian_candidate", "safety_candidate"], default=None,
                   help="مدل (override آگاهانه پایلوت)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override پیکربندی، مثال: --set limits.max_upload_mb=800")
    return p


def discover_inputs(root: Path, allowed: List[str]) -> List[Path]:
    if root.is_file():
        return [root]
    if not root.exists():
        raise CoreError("input_missing", f"مسیر ورودی پیدا نشد: {root}")
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower().lstrip(".") in allowed]
    files.sort(key=lambda p: str(p).casefold())
    return files


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config, overrides=args.set)
    except ConfigError as e:
        print(f"خطای پیکربندی: {e.message_fa}", file=sys.stderr)
        return 2

    setup_logging(cfg)
    input_root = Path(args.input)

    try:
        files = discover_inputs(input_root, [e.lower() for e in cfg.limits["allowed_extensions"]])
    except CoreError as e:
        print(e.message_fa, file=sys.stderr)
        return 2
    if not files:
        print("هیچ فایلی با پسوند مجاز در مسیر ورودی پیدا نشد.", file=sys.stderr)
        return 2

    if args.dry_run:
        snap = resolved_snapshot(cfg)
        print("=== DRY RUN: پیکربندی resolved (رازها پاک‌شده) ===")
        print(json.dumps(snap, ensure_ascii=False, indent=2))
        print("\n=== فایل‌های کشف‌شده ===")
        print(f"تعداد: {len(files)} — {DISCOVERY_ORDER_NOTE}")
        for f in files[:50]:
            print(f"  - {f}")
        print("\nاعتبارسنجی شد: ساختار/نوع/بازه/سازگاری پیکربندی، پسوندها، مسیر ورودی.")
        print("بدون استنتاج مدل قابل اعتبارسنجی نیست: دسترس‌پذیری وزن مدل، کیفیت رونویسی، زمان اجرا، حافظه اوج.")
        print("هیچ خروجی/چک‌پوینتی نوشته نشد (dry-run).")
        return 0

    overrides_tree: Dict[str, Any] = {}
    if args.language:
        overrides_tree["language"] = {"mode": args.language}
    if args.profile:
        overrides_tree["_force_profile"] = args.profile

    out_dir = Path(args.output)
    results: List[Dict[str, Any]] = []
    any_failed = False
    for idx, f in enumerate(files, start=1):
        print(f"[{idx}/{len(files)}] {f.name}")
        overrides: Dict[str, Any] = {}
        if args.language:
            overrides["language"] = args.language
        if args.profile:
            overrides["profile"] = args.profile
        t0 = time.time()
        try:
            cfg_run = load_config(args.config, overrides=args.set)
            transcriber = Transcriber(cfg_run, resume=args.resume,
                                      progress=_cli_progress if idx == 1 or True else None)
            res = transcriber.run(input_path=f, force_model_alias=args.model, overrides=overrides)
            # move outputs under --output/<hash>/
            item_dir = out_dir / res.json_doc["source"]["sha256"][:16]
            item_dir.mkdir(parents=True, exist_ok=True)
            from core.output import write_json as _wj, write_srt as _ws, write_txt as _wt

            _wt(res.segments, cfg_run, item_dir / "transcript.txt")
            _ws(res.segments, item_dir / "transcript.srt")
            _wj(res.json_doc, item_dir / "transcript.json")
            results.append({
                "input": str(f),
                "status": "ok",
                "sha256": res.json_doc["source"]["sha256"],
                "duration_s": res.json_doc["source"]["duration_s"],
                "segments": len(res.segments),
                "confidence_proxy": res.json_doc["quality"]["confidence_proxy"]["value"],
                "profile": res.json_doc["condition"]["final_profile"],
                "model": res.json_doc["model"]["selected_id"],
                "artifacts": {
                    "txt": str(item_dir / "transcript.txt"),
                    "srt": str(item_dir / "transcript.srt"),
                    "json": str(item_dir / "transcript.json"),
                },
                "elapsed_s": round(time.time() - t0, 1),
                "failure_reason": None,
            })
            print(f"    ✅ مدت {human_duration(res.json_doc['source']['duration_s'])} — "
                  f"{len(res.segments)} قطعه — پروفایل {res.json_doc['condition']['final_profile']}")
        except CoreError as e:
            any_failed = True
            log_exception(load_config(args.config, overrides=args.set), "cli_fail", e, error_code=e.code)
            results.append({
                "input": str(f), "status": "failed", "sha256": None, "duration_s": None,
                "segments": 0, "confidence_proxy": None, "profile": None, "model": None,
                "artifacts": {}, "elapsed_s": round(time.time() - t0, 1),
                "failure_reason": {"code": e.code, "message_fa": e.message_fa, "key": e.key},
            })
            print(f"    ❌ {e.message_fa}", file=sys.stderr)
        except Exception as e:  # never let one file kill the batch
            any_failed = True
            log_exception(load_config(args.config, overrides=args.set), "cli_fail", e)
            results.append({
                "input": str(f), "status": "failed", "sha256": None, "duration_s": None,
                "segments": 0, "confidence_proxy": None, "profile": None, "model": None,
                "artifacts": {}, "elapsed_s": round(time.time() - t0, 1),
                "failure_reason": {"code": "unexpected", "message_fa": f"خطای غیرمنتظره: {type(e).__name__}"},
            })
            print(f"    ❌ خطای غیرمنتظره {type(e).__name__}: {e}", file=sys.stderr)

    summary = {
        "schema_version": SCHEMA_VERSION,
        "kind": "batch_summary",
        "generated_at": utc_now(),
        "discovery_order": DISCOVERY_ORDER_NOTE,
        "resume_requested": args.resume,
        "dry_run": False,
        "items": results,
        "totals": {
            "files": len(results),
            "ok": sum(1 for r in results if r["status"] == "ok"),
            "failed": sum(1 for r in results if r["status"] != "ok"),
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(summary, out_dir / "_batch_summary.json")

    print("\n=== جدول پایانی ===")
    print(f"{'فایل':<40} {'مدت':>10} {'قطعه':>6} {'اطمینان':>8}  وضعیت")
    for r in results:
        dur = f"{r['duration_s']:.0f}s" if r["duration_s"] is not None else "-"
        conf = f"{r['confidence_proxy']:.3f}" if r["confidence_proxy"] is not None else "-"
        st = "موفق" if r["status"] == "ok" else "ناموفق"
        print(f"{Path(r['input']).name[:40]:<40} {dur:>10} {r['segments']:>6} {conf:>8}  {st}")
    print(f"\nخلاصه ماشین‌خوان: {out_dir / '_batch_summary.json'}")
    return 0 if not any_failed else 1


def _cli_progress(stage: str, data: Dict[str, Any]) -> None:
    if stage == "transcribe" and "index" in data:
        eta = data.get("eta_s")
        print(f"    ⏳ چانک {data['index'] + 1}/{data['total']} — گذشته {data.get('elapsed_s')}s"
              + (f" — برآورد باقی‌مانده ~{eta}s (از throughput اندازه‌گیری‌شده؛ نامطمئن)" if eta else ""))
    elif stage in ("probe", "extract", "scan", "language", "pilot", "denoise", "transcribe_finished"):
        print(f"    · {data.get('message', stage)}")


if __name__ == "__main__":
    sys.exit(main())
