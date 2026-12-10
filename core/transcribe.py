"""End-to-end transcription orchestrator (sections 4-15).

Transcriber.run() executes, in order:
  probe -> limits -> disk estimate -> extract -> scan -> classify (provisional)
  -> language samples -> pilot (model choice) -> final classification
  -> chunk plan -> (per chunk: decode, convert, checkpoint) -> merge
  -> guards -> diarization -> alignment hook -> persian normalization
  -> postprocess -> (optionally) export.

Every step records audit data in the JSON document; failures raise CoreError
with Persian messages and are logged with tracebacks.
"""

from __future__ import annotations

import hashlib
import math
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from .align import drift_proxy, maybe_align
from .audio import (AudioScan, ChunkPlan, LimitDecision, MediaInfo, Workspace, assert_disk_space,
                    check_limits, estimate_resources, extract_audio, human_duration, plan_chunks,
                    probe_media, scan_audio, sha256_stream_copy)
from .backends import DecodeResult, DecodeSegment, get_backend
from .checkpoint import (CheckpointKey, CheckpointLock, load_checkpoint, write_checkpoint,
                          delete_checkpoint, checkpoint_paths)
from .codeswitch import review_reasons, segment_language_probes
from .condition import ConditionResult, classify_provisional, refine_with_pilot
from .config import Config, config_hash, resolved_snapshot
from .denoise import DenoiseInfo, prepare_denoised
from .diarize import DiarizationStatus, run_diarization
from .errors import MESSAGES_FA, CoreError, InputRejected
from .guard import GuardReport, run_guards
from .language import LanguageDecision, code_switch_ratio, decide, plan_samples
from .logging_setup import get_logger, log_event, log_exception
from .output import (SCHEMA_VERSION, build_json, hardware_info, library_versions,
                     utc_now, write_json, write_srt, write_txt)
from .pilot import select_pilot, run_pilot, set_pilot_language, PilotDecision
from .postprocess import (Segment, Word, apply_persian_normalization, build_paragraphs,
                           has_final_punctuation, merge_chunk_segments, merge_segments_by_gap,
                           paragraphs_text, validate_timeline)
from .vad import validate_profile_vad

ProgressCB = Callable[[str, Dict[str, Any]], None]


@dataclass
class TranscriptionResult:
    json_doc: Dict[str, Any]
    txt_text: str
    srt_text: str
    segments: List[Segment]
    outputs: Dict[str, Path] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return True


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Transcriber:
    def __init__(self, cfg: Config, *, progress: Optional[ProgressCB] = None,
                 resume: bool = True, write_outputs: bool = True,
                 backend_provider: Optional[Callable[[Config, Dict[str, Any]], Any]] = None) -> None:
        self.cfg = cfg
        self.progress = progress or (lambda stage, data: None)
        self.resume = resume
        self.write_outputs = write_outputs
        self.backend_provider = backend_provider or (lambda c, m: get_backend(c, m))
        self.logger = get_logger()

    # ------------------------------------------------------------------ helpers
    def _emit(self, stage: str, **data: Any) -> None:
        self.progress(stage, data)

    def _log(self, stage: str, **fields: Any) -> None:
        log_event(self.cfg, stage, **fields)

    # ------------------------------------------------------------------ pipeline
    def run(self, input_path: str | Path | None = None, *, fileobj=None,
            file_name: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None,
            force_model_alias: Optional[str] = None) -> TranscriptionResult:
        started = time.time()
        cfg = self.cfg
        if overrides:
            from .config import load_config

            # UI overrides are *run-level* selectors (profile/model/language), not
            # config-tree replacements: translate them into a nested tree before merge.
            tree: Dict[str, Any] = {}
            # language is a real config node; profile/model stay run-level selectors
            # consumed by _profile_override()/force_model_alias and never injected into
            # the validated config tree.
            if overrides.get("language") in ("fa", "en", "auto"):
                tree["language"] = {"mode": str(overrides["language"])}
            cfg = load_config(cfg.path, override_tree=tree) if tree else load_config(cfg.path)
            self.cfg = cfg
        t0 = _now()
        errors: List[str] = []

        # ---- 0. input acquisition (streaming copy if a file object is given)
        ws_holder: Dict[str, Any] = {}
        probe_ws: Optional[Workspace] = None
        media: Optional[MediaInfo] = None
        try:
            if input_path is not None:
                src = Path(input_path)
                if not src.exists():
                    raise InputRejected("probe_bad_file", MESSAGES_FA["probe_bad_file"].format(detail="فایل ورودی پیدا نشد"))
                h = hashlib.sha256()
                with open(src, "rb") as f:
                    for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
                        h.update(block)
                input_hash = h.hexdigest()
                size = src.stat().st_size
                display_name = file_name or src.name
                ext = src.suffix.lower().lstrip(".")
                hard_size_checked = True
            else:
                if fileobj is None:
                    raise InputRejected("empty_file", MESSAGES_FA["empty_file"])
                ext = (Path(file_name or "input").suffix.lower().lstrip("."))
                tmp_holder = Workspace(cfg, "upload-" + hashlib.sha1((file_name or "x").encode()).hexdigest()[:8])
                ws_holder["upload_ws"] = tmp_holder
                dst = tmp_holder.path("source." + (ext or "bin"))
                input_hash, size = sha256_stream_copy(
                    fileobj, dst, max_bytes=int(cfg.limits["max_upload_mb"]) * int(cfg.limits["mb_bytes"]),
                    chunk_bytes=int(cfg["audio"]["copy_chunk_bytes"]),
                )
                input_path = dst
                display_name = file_name or "upload"
                hard_size_checked = True

            if ext not in [e.lower() for e in cfg.limits["allowed_extensions"]]:
                raise InputRejected(
                    "limit_ext",
                    MESSAGES_FA["limit_ext"].format(ext=ext, allowed=", ".join(cfg.limits["allowed_extensions"])),
                    "limits.allowed_extensions",
                )

            # ---- 1. probe (independent of Streamlit/TOML)
            self._emit("probe", message="در حال بررسی فایل")
            media = probe_media(input_path, timeout_s=float(cfg["audio"]["probe_timeout_s"]))
            decision: LimitDecision = check_limits(size, media.duration_s, cfg)
            if decision.hard_reject:
                raise InputRejected(decision.codes[0], decision.messages_fa[0], decision.keys[0])

            key_base = CheckpointKey(
                input_sha256=input_hash, config_hash=config_hash(cfg),
                model_name="", model_revision="", backend="", profile="",
                preprocessing=str(cfg["audio"]["extract_format"]),
                language_policy=str(cfg["language"]["mode"]),
            )
            ckpt_path = checkpoint_paths(cfg, key_base)
            lock = CheckpointLock(ckpt_path.with_suffix(".lock"))
            with lock:
                return self._run_locked(input_hash, cfg, media, display_name, decision,
                                        started, t0, errors, ckpt_path, key_base, overrides,
                                        force_model_alias)
        except CoreError:
            raise
        except Exception as e:  # unexpected: log with traceback, re-raise as CoreError
            log_exception(cfg, "fatal", e, error_code="fatal")
            raise CoreError("fatal", f"خطای غیرمنتظره: {type(e).__name__}: {e}") from e
        finally:
            for w in ws_holder.values():
                try:
                    w.cleanup()
                except Exception:
                    pass

    # ------------------------------------------------------------------ main path
    def _run_locked(self, input_hash: str, cfg: Config, media: MediaInfo, display_name: str,
                    limit_decision: LimitDecision, started: float, t0: str,
                    errors: List[str], ckpt_path: Path, key_base: CheckpointKey,
                    overrides: Optional[Dict[str, Any]],
                    force_model_alias: Optional[str] = None) -> TranscriptionResult:
        warnings: List[str] = list(limit_decision.messages_fa)
        est = estimate_resources(media.duration_s, media.size_bytes, cfg, models_present=False)
        assert_disk_space(est["known_total_bytes"] + media.size_bytes, cfg.temp_dir())

        with Workspace(cfg, input_hash) as ws:
            # ---- 2. extraction
            self._emit("extract", message="استخراج صدا")
            extracted = extract_audio(media, ws.path("audio." + str(cfg["audio"]["extract_format"])), cfg)

            # ---- 3. scan (single pass, energy percentiles + speech flags)
            self._emit("scan", message="تحلیل سیگنال")
            scan = scan_audio(extracted, cfg)
            self._log("scan", input_hash=input_hash[:16], duration_s=round(media.duration_s, 1))

            # ---- 4. provisional classification
            cond_prov: ConditionResult = classify_provisional(scan, cfg, duration_s=media.duration_s,
                                                              diarization_available=bool(cfg["diarization"].get("enabled")))
            profile_name = _profile_override(overrides) or cond_prov.profile

            # ---- 5. language sample labels (needs a backend; use safety candidate for labels)
            lang_plan = plan_samples(media.duration_s, cfg)
            self._emit("language", message="تشخیص زبان")
            labels = self._sample_language_labels(extracted, cfg, lang_plan, profile_name, warnings)
            lang_decision = decide(
                labels, cfg,
                forced=_language_override(overrides),
                segmentation_mode="auto",
                segmentation_reason="انتخاب بر پایه مرز سکوت؛ در صورت نبود سکوت به timestamp برمی‌گردد",
            )

            # ---- 6. pilot
            self._emit("pilot", message="پایلوت ۶۰ ثانیه‌ای برای انتخاب مدل")
            set_pilot_language(_language_override(overrides) or (None if cfg["language"]["mode"] == "auto" else cfg["language"]["mode"]))
            clip = select_pilot(scan, cfg, media.duration_s)
            pilot_decision: Optional[PilotDecision] = None
            try:
                pilot_aliases = [force_model_alias] if force_model_alias else None
                pilot_decision = run_pilot(extracted, cfg, profile_name, clip,
                                           model_aliases=pilot_aliases,
                                           backend_provider=self.backend_provider)
            except Exception as e:
                warnings.append(f"پایلوت انجام نشد: {type(e).__name__}; انتخاب مدل بر پایه ترجیح پروفایل.")
                log_exception(cfg, "pilot", e)

            # ---- 7. final classification with speech rate
            speech_rate = None
            if pilot_decision:
                chosen = next((c for c in pilot_decision.candidates if c.alias == pilot_decision.selected_alias and c.ok), None)
                if chosen and clip.end_s > clip.start_s:
                    speech_rate = chosen.word_count / (clip.end_s - clip.start_s)
            cond_final = refine_with_pilot(cond_prov, cfg, speech_rate_wps=speech_rate)
            final_profile_name = _profile_override(overrides) or cond_final.profile
            profile = cfg.profile(final_profile_name)

            # ---- 8. denoise (profile-driven)
            denoise_info = DenoiseInfo(enabled=False, method=None, version=None, output_path=None)
            decode_source = extracted
            if profile.get("denoise", {}).get("enabled", False) and cfg["denoise"].get("method") == "spectral_gate":
                self._emit("denoise", message="حذف نویز سبک (قابل بازبینی)")
                try:
                    den = prepare_denoised(extracted, ws.root, cfg)
                    if den:
                        decode_source = den
                        denoise_info = DenoiseInfo(enabled=True, method=str(cfg["denoise"]["method"]),
                                                   version=str(cfg["denoise"].get("version")), output_path=str(den))
                except Exception as e:
                    warnings.append(f"حذف نویز اجرا نشد: {type(e).__name__}; روی صدای اصلی ادامه یافت.")
                    log_exception(cfg, "denoise", e)

            # ---- 9. chunk plan
            plan: ChunkPlan = plan_chunks(scan, cfg, media.duration_s)
            warnings.extend(plan.warnings)
            for c in plan.chunks:
                if c.duration_s > float(cfg["chunking"]["hard_cut_limit_s"]) + 0.5:
                    warnings.append("چانکی از سقف fallback بلندتر است؛ بررسی پیکربندی لازم است.")

            # ---- 10. decode chunks with checkpointing
            selected_alias = force_model_alias or (pilot_decision.selected_alias if pilot_decision else (
                "persian_candidate" if profile.get("model_preference") == "persian_first" else "safety_candidate"))
            model_cfg = dict(cfg.model(selected_alias))
            model_cfg["_alias"] = selected_alias
            processing_tag = f"{denoise_info.method}:{denoise_info.enabled};vad:{profile['vad']['enabled']}"
            key = CheckpointKey(
                input_sha256=input_hash, config_hash=config_hash(cfg),
                model_name=str(model_cfg["name"]), model_revision=str(model_cfg.get("revision") or ""),
                backend=str(model_cfg["backend"]), profile=final_profile_name,
                preprocessing=processing_tag, language_policy=str(lang_decision.locked),
            )
            completed: List[int] = []
            chunk_results: Dict[str, Any] = {}
            resume_info: Dict[str, Any] = {"requested": self.resume, "used": False, "reason": None}
            if self.resume:
                try:
                    cp = load_checkpoint(ckpt_path, key)
                    if cp:
                        completed = [i for i in cp.completed if 0 <= i < len(plan.chunks)]
                        chunk_results = {k2: v for k2, v in cp.chunk_results.items() if int(k2) in completed}
                        resume_info.update(used=bool(completed), reason=f"ادامه از {len(completed)} چانک معتبر")
                        self._log("resume", input_hash=input_hash[:16], chunks=len(completed))
                except CoreError as e:
                    resume_info["reason"] = e.message_fa
                    warnings.append(e.message_fa)

            backend = self.backend_provider(cfg, model_cfg)
            vad_resolved = validate_profile_vad(final_profile_name, profile, str(model_cfg["backend"])).to_json()
            decode_started = time.time()
            decoded_seconds = 0.0
            chunk_timings: List[float] = []
            segments_all: List[Segment] = []
            for ci, chunk in enumerate(plan.chunks):
                if ci in completed:
                    segments_all.extend(_segments_from_json(chunk_results[str(ci)]))
                    continue
                c0 = time.time()
                self._emit("transcribe", index=ci, total=len(plan.chunks),
                           elapsed_s=round(time.time() - started, 1),
                           eta_s=_eta(chunk_timings, len(plan.chunks) - ci - 1, media.duration_s, plan))
                res: DecodeResult = backend.transcribe(
                    decode_source, model_cfg=model_cfg, profile=profile, vad_resolved=vad_resolved,
                    language=lang_decision.locked,
                    start_s=chunk.start_s,
                    duration_s=max(0.1, chunk.end_s - chunk.start_s),
                )
                segs = _convert_segments(res.segments, offset=chunk.start_s)
                chunk_results[str(ci)] = [s.to_json() for s in segs]
                completed.append(ci)
                decoded_seconds += max(0.0, chunk.end_s - chunk.start_s)
                chunk_timings.append(time.time() - c0)
                self._emit("transcribe_done", index=ci, total=len(plan.chunks))
                write_checkpoint(ckpt_path, key, completed=completed, chunk_results=chunk_results,
                                 progress={"elapsed_s": round(time.time() - started, 1)},
                                 plan=plan.to_json())
                self._log("chunk", input_hash=input_hash[:16], chunks=len(completed),
                          elapsed_s=round(time.time() - c0, 1), model=str(model_cfg["name"]),
                          revision=str(model_cfg.get("revision")))
            self._emit("transcribe_finished", total=len(plan.chunks))

            # ---- 11. merge overlap-aware
            per_chunk: List[List[Segment]] = []
            for ci in range(len(plan.chunks)):
                per_chunk.append(_segments_from_json(chunk_results[str(ci)]))
            merged, merge_stats = merge_chunk_segments(per_chunk, plan, cfg)

            # ---- 12. guards
            kept, guard_report = run_guards(merged, scan, cfg)

            # ---- 13. diarization (optional)
            diar_status: DiarizationStatus = run_diarization(kept, str(extracted), cfg)

            # ---- 14. alignment hook (default off)
            align_status = maybe_align(kept, extracted, cfg, str(lang_decision.locked))

            # ---- 15. persian normalization (word-safe)
            if lang_decision.locked == "fa":
                kept, norm_ops = apply_persian_normalization(kept, cfg)
            else:
                norm_ops = {}

            # ---- 16. postprocess: merge by profile gap + minimal punctuation
            kept = merge_segments_by_gap(kept, float(profile["merge"]["max_gap_s"]))
            _ensure_ascending(kept)

            # ---- 17. per-segment language review flags
            probes = segment_language_probes([s.__dict__ for s in kept], str(lang_decision.locked), cfg)
            extra_review = review_reasons(probes)
            for idx, reasons in extra_review.items():
                if idx < len(kept):
                    kept[idx].review = {"flag": True,
                                        "reasons": sorted(set(kept[idx].review.get("reasons", []) + reasons))}

            # ---- 18. timeline validation
            timeline = validate_timeline(kept, media.duration_s, cfg)
            warnings.extend(timeline.get("issues", []))

            # ---- 19. language ratio & finalize
            all_words = [{"text": w.text, "raw": w.raw} for s in kept for w in s.words]
            ratio = code_switch_ratio(all_words)
            lang_decision.code_switch_ratio = ratio["ratio"] if ratio else None
            seg_mode = plan.mode
            lang_decision.segmentation_mode = seg_mode
            if seg_mode == "timestamp":
                lang_decision.warnings.append("مرزهای چانک به‌صورت timestamp (fallback) انتخاب شدند.")

            # ---- 20. quality & confidence proxy
            conf_proxy = _confidence_proxy(kept, guard_report)
            quality = {
                "confidence_proxy": conf_proxy,
                "flagged_segments": guard_report.flagged_segments,
                "removed_hallucinations": {
                    "count": guard_report.suppressed_segments,
                    "reasons": guard_report.reasons_count,
                    "items": guard_report.to_json()["suppressed_items"],
                },
                "timeline": timeline,
                "merge": merge_stats,
                "persian_normalization_ops": norm_ops,
                "warnings": warnings,
            }

            # ---- 21. compose JSON
            versions = library_versions()
            runtime = {
                "started_at": t0,
                "finished_at": _now(),
                "elapsed_s": round(time.time() - started, 1),
                "hardware": hardware_info(),
                "backend": str(model_cfg["backend"]),
                "device": backend.device,
                "compute_type": backend.compute_type,
                "decode_wall_s": round(time.time() - decode_started, 1),
                "decoded_audio_s": round(decoded_seconds, 1),
                "chunk_timings_s": [round(t, 2) for t in chunk_timings],
                "resume": resume_info,
                "denoise": denoise_info.to_json(),
                "diarization": diar_status.to_json(),
                "alignment": align_status.to_json(),
                "errors": errors,
            }
            model_json = {
                "selected_id": str(model_cfg["name"]),
                "revision": str(model_cfg.get("revision") or ""),
                "digest": None,
                "backend": str(model_cfg["backend"]),
                "versions": versions,
                "pilot": pilot_decision.to_json() if pilot_decision else None,
                "fallback_used": bool(pilot_decision.fallback_used) if pilot_decision else None,
                "failure_reason": None,
            }
            condition_json = {
                "provisional_profile": cond_prov.profile,
                "final_profile": final_profile_name,
                "confidence": cond_final.confidence,
                "signals": cond_final.signals,
                "missing": cond_final.missing,
                "method": cond_final.method,
                "rationale": cond_final.rationale,
                "warnings": cond_final.warnings + cond_prov.warnings,
                "audit": {"provisional": cond_prov.to_json(), "final": cond_final.to_json()},
                "override": _profile_override(overrides),
            }
            source_json = media.to_json()
            source_json["path_name"] = display_name
            source_json["sha256"] = input_hash
            doc = build_json(
                source=source_json,
                config_snapshot=resolved_snapshot(cfg),
                versions=versions,
                condition=condition_json,
                model=model_json,
                language=lang_decision.to_json(),
                segments=kept,
                quality=quality,
                runtime=runtime,
                extra={
                    "chunk_plan": plan.to_json(),
                    "resource_estimate": est,
                    "limit_decision": limit_decision.to_json(),
                },
            )

            # ---- 22. exports
            txt_text = paragraphs_text(build_paragraphs(kept, cfg))
            from .output import _srt_time  # reuse exact formatter

            srt_lines: List[str] = []
            last_end = 0.0
            for i, s in enumerate(kept, start=1):
                st = max(0.0, s.start)
                en = max(st + 0.001, s.end)
                if st < last_end:
                    st = last_end
                    en = max(st + 0.001, s.end)
                last_end = en
                srt_lines += [str(i), f"{_srt_time(st)} --> {_srt_time(en)}", s.text.strip(), ""]
            srt_text = "\n".join(srt_lines) + ("\n" if srt_lines else "")

            outputs: Dict[str, Path] = {}
            if self.write_outputs:
                out_dir = cfg.outputs_dir() / input_hash[:16]
                out_dir.mkdir(parents=True, exist_ok=True)
                outputs["txt"] = write_txt(kept, cfg, out_dir / "transcript.txt")
                outputs["srt"] = write_srt(kept, out_dir / "transcript.srt")
                outputs["json"] = write_json(doc, out_dir / "transcript.json")
                # checkpoint retention policy
                if str(cfg.storage.get("checkpoint_retention")) == "delete_on_success":
                    delete_checkpoint(ckpt_path)
                self._log("done", input_hash=input_hash[:16], duration_s=round(media.duration_s, 1),
                          chunks=len(plan.chunks), elapsed_s=round(time.time() - started, 1),
                          model=str(model_cfg["name"]), profile=final_profile_name,
                          confidence_proxy=conf_proxy.get("value"))
            return TranscriptionResult(json_doc=doc, txt_text=txt_text, srt_text=srt_text,
                                       segments=kept, outputs=outputs)

    # ------------------------------------------------------------------ language sampling
    def _sample_language_labels(self, audio_path, cfg: Config, lang_plan, profile_name: str,
                                warnings: List[str]):
        profile = cfg.profile(profile_name)
        alias = "safety_candidate" if len(cfg.model("safety_candidate")) else "persian_candidate"
        model_cfg = dict(cfg.model(alias))
        try:
            backend = self.backend_provider(cfg, model_cfg)
        except Exception as e:
            warnings.append(f"تشخیص زبان ممکن نشد (بارگذاری بک‌اند): {type(e).__name__}")
            return lang_plan.samples
        for sample in lang_plan.samples:
            try:
                got = backend.detect_language(audio_path, sample.offset_s, sample.duration_s, model_cfg)
                if got:
                    sample.label, sample.score = got
            except Exception as e:
                warnings.append(f"برچسب زبان برای نمونه {sample.offset_s:.0f}s ناموفق: {type(e).__name__}")
        return lang_plan.samples


# --------------------------------------------------------------------------- helpers
def _profile_override(overrides: Optional[Dict[str, Any]]) -> Optional[str]:
    if not overrides:
        return None
    v = overrides.get("profile")
    return str(v) if v else None


def _language_override(overrides: Optional[Dict[str, Any]]) -> Optional[str]:
    if not overrides:
        return None
    v = overrides.get("language")
    return str(v) if v in ("fa", "en") else None


def _eta(timings: List[float], remaining_chunks: int, media_duration: float, plan: ChunkPlan) -> Optional[float]:
    """ETA from measured throughput only; WIDE uncertainty is documented in UI."""
    if len(timings) < 1 or remaining_chunks <= 0:
        return None
    avg = sum(timings) / len(timings)
    return round(avg * remaining_chunks, 1)


def _convert_segments(decode_segments: Sequence[DecodeSegment], offset: float) -> List[Segment]:
    out: List[Segment] = []
    for ds in decode_segments:
        words = [Word(text=w.text, raw=w.text, start=offset + w.start, end=offset + w.end,
                      probability=w.probability) for w in ds.words]
        out.append(Segment(
            start=offset + ds.start, end=offset + ds.end,
            text=ds.text.strip(), text_raw=ds.text.strip(),
            avg_logprob=ds.avg_logprob, no_speech_prob=ds.no_speech_prob,
            words=words,
        ))
    return out


def _segments_from_json(items: Sequence[Dict[str, Any]]) -> List[Segment]:
    out: List[Segment] = []
    for it in items:
        words = [Word(text=w["text"], raw=w.get("raw", w["text"]), start=float(w["start"]),
                      end=float(w["end"]), probability=w.get("probability")) for w in it.get("words", [])]
        seg = Segment(
            start=float(it["start"]), end=float(it["end"]), text=str(it["text"]),
            text_raw=str(it.get("text_raw") or it["text"]),
            avg_logprob=it.get("avg_logprob"), no_speech_prob=it.get("no_speech_prob"),
            words=words, review=it.get("review") or {"flag": False, "reasons": []},
            speaker=it.get("speaker"), alignment=it.get("alignment") or {"mode": "unverified", "source": "checkpoint"},
        )
        out.append(seg)
    return out


def _ensure_ascending(segments: List[Segment]) -> None:
    prev = 0.0
    for s in segments:
        if s.start < prev:
            shift = prev - s.start
            s.start += shift
            s.end = max(s.start + 0.001, s.end + shift)
            for w in s.words:
                w.start += shift
                w.end = max(w.start + 0.001, w.end + shift)
        prev = s.end


def _confidence_proxy(segments: Sequence[Segment], report: GuardReport) -> Dict[str, Any]:
    lps = [s.avg_logprob for s in segments if s.avg_logprob is not None]
    if not lps:
        return {
            "name": "mean_avg_logprob",
            "value": None,
            "formula": "میانگین وزنی avg_logprob سیگمنت‌ها (وزن = مدت)",
            "calibration_caveat": "avg_logprob به احتمال کلمه‌ی صحیح کالیبره نیست؛ فقط پراکسی نسبی است. "
                                  "برای بک‌اند transformers این مقدار null است.",
        }
    weights = [max(1e-6, s.end - s.start) for s in segments if s.avg_logprob is not None]
    import numpy as np

    value = float(np.average(lps, weights=weights))
    penalty = min(0.2, report.suppressed_segments * 0.01)
    return {
        "name": "mean_avg_logprob_minus_guard_penalty",
        "value": round(value - penalty, 4),
        "formula": "میانگین وزنی avg_logprob منهای جریمه 0.01 به‌ازای هر سیگمنت سرکوب‌شده (سقف 0.2)",
        "calibration_caveat": "کالیبره‌نشده؛ برای مقایسه نسبی همین فایل/مدل است، نه تضمین دقت.",
    }
