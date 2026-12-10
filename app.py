"""Streamlit UI - thin wrapper only. All logic lives in core/ (no business logic here).

Persian UI, RTL layout, Estedad font with system fallback, uploader with the
configured extensions, preview that can never block processing, warning/hard
confirmation flow per section 3.4, sidebar overrides with atomic "save as default",
and three tabs: متن / تاریخچه / کیفیت.
"""

from __future__ import annotations

import base64
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

ROOT = Path(__file__).resolve().parent
import sys

sys.path.insert(0, str(ROOT))

from core.audio import (check_limits, ensure_dirs, estimate_resources, human_bytes, human_duration,
                        probe_media, sha256_stream_copy)
from core.config import (Config, ConfigError, config_hash, load_config, project_path,
                          resolved_snapshot, save_config_atomic)
from core.errors import CoreError
from core.logging_setup import log_exception, setup_logging
from core.transcribe import Transcriber
from core.output import utc_now
from core.schema_check import check_document

st.set_page_config(page_title="تبدیل ویدئو/ویس فارسی و انگلیسی به متن با دقت بالا",
                   layout="wide", initial_sidebar_state="expanded")


# --------------------------------------------------------------------------- style
def _font_css() -> str:
    font_path = project_path(str(load_config().get("ui", {}).get("font_file", "assets/fonts/Estedad-Regular.woff2")),
                             allow_outside=False)
    fallback = "'Tahoma', 'Iranian Sans', 'Segoe UI', sans-serif"
    if font_path.exists():
        b64 = base64.b64encode(font_path.read_bytes()).decode("ascii")
        return f"""
        @font-face {{
            font-family: 'Estedad';
            src: url(data:font/woff2;base64,{b64}) format('woff2');
            font-weight: 400;
            font-display: swap;
        }}
        html, body, [class*="css"], .stMarkdown, .stButton button, .stTextInput input,
        .stSelectbox, .stTextArea textarea, .stTabs [data-baseweb="tab"] {{
            font-family: 'Estedad', {fallback} !important;
        }}
        """
    return f"html, body, [class*='css'] {{ font-family: {fallback} !important; }}"


st.markdown(
    f"""<style>
    {_font_css()}
    .stApp {{ direction: rtl; text-align: right; }}
    section[data-testid="stSidebar"] {{ direction: rtl; }}
    div[data-testid="stMarkdownContainer"] p, li {{ line-height: 1.9; font-size: 1.02rem; }}
    .notice {{ background: #fff7e6; border-right: 4px solid #d48806; padding: .6rem .9rem; border-radius: 6px; }}
    .danger {{ background: #fff1f0; border-right: 4px solid #cf1322; padding: .6rem .9rem; border-radius: 6px; }}
    .okbox {{ background: #f6ffed; border-right: 4px solid #389e0d; padding: .6rem .9rem; border-radius: 6px; }}
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def _cfg(path: str) -> Config:
    return load_config(path or None)


@st.cache_resource(show_spinner=False)
def _shared_backend(_cfg_obj: Config, model_name: str, revision: str, device: str, compute: str):
    """کش مدل در سطح *فرایند*.

    Streamlit با هر تعامل/آپلود، اسکریپت را از صفر اجرا می‌کند؛ بدون این کش
    مدل چند صد مگابایتی هر بار دوباره از دیسک بارگذاری می‌شد. Transcriber عادی
    هر بار get_backend تازه می‌سازد؛ اینجا یک نمونهٔ مشترک می‌دهیم.
    """
    from core.backends import get_backend

    model_cfg = {"name": model_name, "revision": revision, "backend": "faster-whisper"}
    return get_backend(_cfg_obj, model_cfg)


def _backend_for(cfg_obj: Config, model_cfg: dict):
    alias = str(model_cfg.get("name"))
    rev = str(model_cfg.get("revision") or "")
    dev = str(cfg_obj["models"].get("device", "auto"))
    comp = str(cfg_obj["models"].get("compute_type_cpu" if dev != "cuda" else "compute_type_gpu", "int8"))
    return _shared_backend(cfg_obj, alias, rev, dev, comp)


def _reload_cfg() -> Config:
    _cfg.clear()  # type: ignore[attr-defined]
    return load_config()


try:
    cfg = _reload_cfg()
except ConfigError as e:
    st.error(f"خطای پیکربندی: {e.message_fa}")
    st.stop()
ensure_dirs(cfg)
setup_logging(cfg)

TITLE = str(cfg["ui"]["title"])
st.title(TITLE)
st.caption("همه پردازش‌ها محلی انجام می‌شود؛ هیچ صدایی به سرویس بیرونی ارسال نمی‌شود. "
           "این ابزار تک‌کاربره طراحی شده است.")


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("پیکربندی")
    st.markdown("**پروفایل و زبان (فقط برای این اجرا):**")
    profile_override = st.selectbox("پروفایل پردازش", ["خودکار (طبقه‌بند)"] + ["clean_slow", "clean_fast", "noisy", "unknown"], index=0)
    lang_override = st.selectbox("زبان", ["خودکار", "fa", "en"], index=0)
    model_override = st.selectbox("مدل", ["پایلوت (خودکار)", "persian_candidate", "safety_candidate"], index=0)
    resume_opt = st.checkbox("در صورت امکان ادامه بده", value=True,
                             help="فقط چانک‌های اعتبارسنجی‌شده در چک‌پوینت رد می‌شوند.")
    show_snapshot = st.checkbox("نمایش پیکربندی resolved", value=False)
    if show_snapshot:
        st.json(resolved_snapshot(cfg))

    st.divider()
    st.markdown("**ذخیره پیکربندی:**")
    st.caption("تنظیمات این بخش در اجرا اعمال می‌شود؛ برای دائمی‌شدن، «ذخیره به عنوان پیش‌فرض» را بزنید "
               "(فایل config.yaml با اعتبارسنجی کامل و نوشتن اتمی). در استقرار، config پایدار نیازمند "
               "storage mount نوشتنی است.")
    if st.button("ذخیره به عنوان پیش‌فرض", help="پروفایل/زبان/مدل/ادامه را در config.yaml می‌نویسد"):
        try:
            new = load_config()
            tree = new.to_dict()
            tree["language"]["mode"] = {"خودکار": "auto", "fa": "fa", "en": "en"}[lang_override]
            path = save_config_atomic(Config(tree, new.path))
            st.success(f"در config.yaml ذخیره شد: {path}")
            st.rerun()
        except ConfigError as e:
            st.error(f"ذخیره نشد: {e.message_fa}")
    st.divider()
    st.markdown("**محدودیت‌های آپلود:**")
    st.caption(f"حداکثر حجم: {cfg.limits['max_upload_mb']} MB · حداکثر مدت: {cfg.limits['max_duration_hours']} ساعت · "
               f"هشدار از: {cfg.limits['warn_upload_mb']} MB / {cfg.limits['warn_duration_hours']} ساعت")
    st.caption("⚠️ برای تغییر محدودیت: limits.* را در config.yaml تغییر دهید، سپس `make install` و در نهایت "
               "ری‌استارت سرور Streamlit. محدودیت `.streamlit/config.toml` در زمان بالا آمدن خوانده می‌شود.")
    st.caption("محدودیت‌های بالادست (پراکسی/کانتینر/بدنه HTTP) ممکن است آپلود را قبل از رسیدن به برنامه رد "
               "کنند؛ در آن حالت برنامه پیامی دریافت نمی‌کند.")

# --------------------------------------------------------------------------- upload
allowed = [str(e) for e in cfg.limits["allowed_extensions"]]
uploaded_list = st.file_uploader(
    f"یک یا چند فایل صوتی/تصویری را اینجا رها کنید (هر فایل حداکثر {cfg.limits['max_upload_mb']} MB) — "
    f"فرمت‌ها: {', '.join(allowed)}",
    type=allowed,
    accept_multiple_files=True,
    help="می‌توانید چند فایل را با هم انتخاب کنید. فایل‌ها یکی‌یکی پردازش می‌شوند.",
)
# سازگاری با تک‌فایل: همیشه یک لیست داشته باش
uploaded_list = list(uploaded_list or [])
uploaded = uploaded_list[0] if uploaded_list else None

# نوبت فایل‌های چندگانه (وقتی بیش از یکی انتخاب شده باشد)
if len(uploaded_list) > 1:
    names = "، ".join(f.name for f in uploaded_list[:6]) + (" …" if len(uploaded_list) > 6 else "")
    st.markdown(
        f"<div class='okbox'>📚 <b>{len(uploaded_list)} فایل</b> انتخاب شده: {names}<br>"
        f"با زدن «شروع تبدیل همه» یکی‌یکی پردازش می‌شوند.</div>",
        unsafe_allow_html=True,
    )
    if st.button(f"شروع تبدیل همه ({len(uploaded_list)} فایل)", type="primary", key="batch-start"):
        st.session_state["batch_queue"] = [f.name for f in uploaded_list]
        st.session_state["batch_done"] = []
        st.session_state["batch_running"] = True

    if st.session_state.get("batch_running"):
        queue_files = [f for f in uploaded_list if f.name in st.session_state.get("batch_queue", [])]
        total_n = len(queue_files)
        done_n = len(st.session_state.get("batch_done", []))
        bbar = st.progress(done_n / max(1, total_n))
        bstatus = st.empty()
        for idx, uf in enumerate(queue_files, start=1):
            if uf.name in st.session_state.get("batch_done", []):
                continue
            bstatus.markdown(f"⏳ **{idx}/{total_n} — {uf.name}**")
            try:
                tmpb = Path(tempfile.mkdtemp(prefix="ui-batch-", dir=str(cfg.temp_dir())))
                srcb = tmpb / f"source.{Path(uf.name).suffix.lstrip('.') or 'bin'}"
                sha_b, _ = sha256_stream_copy(
                    uf, srcb,
                    max_bytes=int(cfg.limits["max_upload_mb"]) * int(cfg.limits["mb_bytes"]),
                    chunk_bytes=int(cfg["audio"]["copy_chunk_bytes"]),
                )
                bob = {}
                if lang_override != "خودکار":
                    bob["language"] = lang_override
                if profile_override != "خودکار (طبقه‌بند)":
                    bob["profile"] = profile_override
                tr_b = Transcriber(cfg, resume=resume_opt,
                                   backend_provider=lambda c, m: _backend_for(c, m))
                res_b = tr_b.run(input_path=srcb, force_model_alias=model_alias, overrides=bob or None)
                out_b = cfg.outputs_dir() / res_b.json_doc["source"]["sha256"][:16]
                out_b.mkdir(parents=True, exist_ok=True)
                (out_b / "transcript.txt").write_text(res_b.txt_text, encoding="utf-8")
                (out_b / "transcript.srt").write_text(res_b.srt_text, encoding="utf-8")
                (out_b / "transcript.json").write_text(
                    json.dumps(res_b.json_doc, ensure_ascii=False, indent=2), encoding="utf-8")
                st.session_state.setdefault("batch_results", []).append(
                    {"name": uf.name, "dir": str(out_b), "chars": len(res_b.txt_text or ""),
                     "segments": len(res_b.segments)})
                st.session_state.setdefault("batch_done", []).append(uf.name)
            except CoreError as e:
                st.session_state.setdefault("batch_errors", []).append(f"{uf.name}: {e.message_fa}")
                st.session_state.setdefault("batch_done", []).append(uf.name)
            except Exception as e:  # noqa: BLE001
                log_exception(cfg, "ui_batch", e)
                st.session_state.setdefault("batch_errors", []).append(f"{uf.name}: {type(e).__name__}")
                st.session_state.setdefault("batch_done", []).append(uf.name)
            bbar.progress(min(1.0, len(st.session_state.get("batch_done", [])) / max(1, total_n)))
        bstatus.markdown("✅ **پایان دسته**")
        st.session_state["batch_running"] = False
        if st.session_state.get("batch_results"):
            st.markdown("<div class='okbox'><b>خلاصه دسته</b></div>", unsafe_allow_html=True)
            st.dataframe(
                [{"فایل": r["name"], "قطعه": r["segments"], "کاراکتر": r["chars"], "پوشه": r["dir"]}
                 for r in st.session_state["batch_results"]],
                use_container_width=True)
        if st.session_state.get("batch_errors"):
            st.markdown("<div class='danger'><b>خطاها</b><br>" +
                        "<br>".join(st.session_state["batch_errors"]) + "</div>",
                        unsafe_allow_html=True)
        if st.button("پاک کردن وضعیت دسته"):
            for k in ("batch_queue", "batch_done", "batch_results", "batch_errors", "batch_running"):
                st.session_state.pop(k, None)
            st.rerun()
    st.divider()

if uploaded is not None:
    size_bytes = int(getattr(uploaded, "size", 0) or 0)
    size_mb = size_bytes / int(cfg.limits["mb_bytes"])

    # ---- stage: bounded copy + probe (before anything expensive)
    if st.session_state.get("last_hash") != (uploaded.name, size_bytes):
        with st.spinner("بررسی فایل (کپی محدود + ffprobe)"):
            try:
                tmpdir = Path(tempfile.mkdtemp(prefix="ui-probe-", dir=str(cfg.temp_dir())))
                src_path = tmpdir / f"source.{Path(uploaded.name).suffix.lstrip('.') or 'bin'}"
                sha, copied = sha256_stream_copy(
                    uploaded, src_path,
                    max_bytes=int(cfg.limits["max_upload_mb"]) * int(cfg.limits["mb_bytes"]),
                    chunk_bytes=int(cfg["audio"]["copy_chunk_bytes"]),
                )
                media = probe_media(src_path, timeout_s=float(cfg["audio"]["probe_timeout_s"]))
                decision = check_limits(size_bytes, media.duration_s, cfg)
                st.session_state["probe"] = {
                    "name": uploaded.name, "sha": sha, "size": copied,
                    "duration_s": media.duration_s, "codec": media.codec,
                    "container": media.container, "status": decision.status,
                    "messages": decision.messages_fa, "codes": decision.codes,
                    "tmp_path": str(src_path),
                }
                st.session_state["last_hash"] = (uploaded.name, size_bytes)
            except CoreError as e:
                st.session_state["last_hash"] = (uploaded.name, size_bytes)
                st.session_state["probe"] = {"error": e.message_fa}
                log_exception(cfg, "ui_probe", e, error_code=e.code)
            except Exception as e:
                st.session_state["last_hash"] = (uploaded.name, size_bytes)
                st.session_state["probe"] = {"error": f"خطای غیرمنتظره در بررسی فایل: {type(e).__name__}"}
                log_exception(cfg, "ui_probe", e)

    probe = st.session_state.get("probe", {})
    if probe.get("error"):
        st.markdown(f"<div class='danger'>{probe['error']}</div>", unsafe_allow_html=True)
        st.stop()

    if probe:
        col1, col2, col3 = st.columns(3)
        col1.metric("مدت", human_duration(probe["duration_s"]))
        col2.metric("حجم", f"{size_mb:.1f} MB")
        col3.metric("کدک", probe["codec"] or "نامشخص")

        # preview: never blocks processing on failure
        preview_path = probe.get("tmp_path")
        if preview_path and Path(preview_path).exists():
            try:
                suffix = Path(preview_path).suffix.lower()
                if suffix in (".mp4", ".mov", ".mkv", ".webm", ".avi"):
                    st.video(preview_path)
                else:
                    st.audio(preview_path)
            except Exception:
                st.caption("پیش‌نمایش در این مرورگر ممکن نیست؛ پردازش ادامه می‌یابد.")

        est = estimate_resources(probe["duration_s"], probe["size"], cfg, models_present=any(cfg.models_dir().glob("*")) if cfg.models_dir().exists() else False)
        st.info(
            f"برآوردها — زمان اجرا: {est['runtime']} · اوج حافظه: {est['peak_memory']} · "
            f"دیسک موقت (استخراج+خروجی، با ضریب {est['safety_factor']}): {human_bytes(est['known_total_bytes'])} · "
            f"دانلود مدل: {est['model_download'] or 'مدل‌ها از قبل موجودند'}"
        )

        needs_confirm = probe["status"] == "warn"
        confirmed = True
        if needs_confirm:
            st.markdown(
                "<div class='notice'>" + "<br>".join(probe["messages"]) +
                f"<br>برآورد: زمان نامشخص تا اولین چانک، حافظه {est['peak_memory']}، "
                f"دیسک موقت {human_bytes(est['known_total_bytes'])}.</div>",
                unsafe_allow_html=True,
            )
            key = f"confirm-{probe['sha']}"
            confirmed = st.session_state.get(key, False)
            if st.button("ادامه می‌دهم", key=key, type="primary"):
                st.session_state[key] = True
                confirmed = True
        start = st.button("شروع تبدیل", type="primary", disabled=not confirmed)
        if start:
            overrides: Dict[str, Any] = {}
            if profile_override != "خودکار (طبقه‌بند)":
                overrides["profile"] = profile_override
            if lang_override != "خودکار":
                overrides["language"] = lang_override
            model_alias = None if model_override == "پایلوت (خودکار)" else model_override

            stage_box = st.empty()
            progress_bar = st.progress(0.0)
            status_col1, status_col2 = st.columns(2)

            def _ui_progress(stage: str, data: Dict[str, Any]) -> None:
                names = {
                    "probe": "بررسی فایل", "extract": "استخراج صدا", "scan": "تحلیل سیگنال",
                    "language": "تشخیص زبان", "pilot": "پایلوت و انتخاب مدل",
                    "denoise": "حذف نویز", "transcribe": "رونویسی", "transcribe_finished": "پایان رونویسی",
                }
                if stage == "transcribe" and "index" in data:
                    total = max(1, int(data["total"]))
                    progress_bar.progress(min(0.95, (int(data["index"])) / total))
                    eta = data.get("eta_s")
                    status_col1.metric("چانک", f"{int(data['index']) + 1} / {total}")
                    status_col2.metric("برآورد باقی‌مانده", f"~{eta:.0f} ثانیه" if eta else "نامشخص تا اولین چانک")
                else:
                    stage_box.markdown(f"⏳ مرحله: **{names.get(stage, stage)}**")

            try:
                t0 = time.time()
                transcriber = Transcriber(
                    cfg, progress=_ui_progress, resume=resume_opt,
                    backend_provider=lambda c, m: _backend_for(c, m),
                )
                probe_file = probe.get("tmp_path")
                with open(probe_file, "rb") as fh:
                    result = transcriber.run(fileobj=fh, file_name=uploaded.name,
                                             overrides=overrides, force_model_alias=model_alias)
                progress_bar.progress(1.0)
                stage_box.markdown("✅ **پایان پردازش**")
                st.session_state["result"] = result
                st.session_state["result_elapsed"] = round(time.time() - t0, 1)
                st.session_state["last_done"] = {
                    "name": uploaded.name,
                    "dir": str(cfg.outputs_dir() / result.json_doc["source"]["sha256"][:16]),
                    "segments": len(result.segments),
                    "chars": len(result.txt_text or ""),
                }

                out_dir = cfg.outputs_dir() / result.json_doc["source"]["sha256"][:16]
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "transcript.txt").write_text(result.txt_text, encoding="utf-8")
                (out_dir / "transcript.srt").write_text(result.srt_text, encoding="utf-8")
                (out_dir / "transcript.json").write_text(json.dumps(result.json_doc, ensure_ascii=False, indent=2),
                                                         encoding="utf-8")
                (out_dir / "meta.json").write_text(json.dumps({
                    "created_at": utc_now(), "file_name": uploaded.name,
                    "sha256": result.json_doc["source"]["sha256"],
                    "duration_s": result.json_doc["source"]["duration_s"],
                    "model": result.json_doc["model"]["selected_id"],
                    "revision": result.json_doc["model"]["revision"],
                    "profile": result.json_doc["condition"]["final_profile"],
                    "confidence_proxy": result.json_doc["quality"]["confidence_proxy"]["value"],
                    "language": result.json_doc["language"]["locked"],
                    "status": "ok",
                }, ensure_ascii=False, indent=2), encoding="utf-8")
            except CoreError as e:
                log_exception(cfg, "ui_run", e, error_code=e.code)
                st.markdown(f"<div class='danger'>{e.message_fa}</div>", unsafe_allow_html=True)
            except Exception as e:
                log_exception(cfg, "ui_run", e)
                st.markdown(f"<div class='danger'>خطای غیرمنتظره: {type(e).__name__}. جزئیات فنی در logs/app.log ثبت شد.</div>",
                            unsafe_allow_html=True)

# --------------------------------------------------------------------------- recent runs
# «هر چند ساعت یک فایل»: بعد از هر موفقیت، یک کارت کوتاه از همان اجرا می‌ماند تا
# بتوانید متن را ببینید/دانلود کنید، حتی اگر ورودی بعدی را آپلود کرده باشید.
_last = st.session_state.get("last_done")
if _last:
    st.markdown(
        f"<div class='okbox'>✅ آخرین فایل: <b>{_last['name']}</b> — "
        f"{_last['segments']} قطعه — {_last['chars']} کاراکتر — "
        f"<code>{_last['dir']}</code></div>",
        unsafe_allow_html=True,
    )
    _d = Path(_last["dir"])
    _c1, _c2, _c3 = st.columns(3)
    if (_d / "transcript.txt").exists():
        _c1.download_button("دانلود متن آخرین فایل", (_d / "transcript.txt").read_bytes(),
                            file_name=f"{_last['name']}.txt", mime="text/plain", key="last-txt")
    if (_d / "transcript.srt").exists():
        _c2.download_button("دانلود زیرنویس", (_d / "transcript.srt").read_bytes(),
                            file_name=f"{_last['name']}.srt", mime="text/srt", key="last-srt")
    if st.button("شروع فایل جدید (پاک کردن نمایش)", key="clear-last"):
        st.session_state.pop("last_done", None)
        st.session_state.pop("result", None)
        st.rerun()

# --------------------------------------------------------------------------- tabs
tab_text, tab_history, tab_quality = st.tabs(["متن", "تاریخچه", "کیفیت"])

with tab_text:
    result = st.session_state.get("result")
    if not result:
        st.caption("پس از پایان پردازش، متن و فایل‌های دانلود اینجا نمایش داده می‌شوند.")
    else:
        doc = result.json_doc
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("مدت", human_duration(doc["source"]["duration_s"]))
        c2.metric("قطعه‌ها", len(result.segments))
        c3.metric("پروفایل", doc["condition"]["final_profile"])
        c4.metric("زبان", doc["language"]["locked"] or "—")
        st.markdown(
            f"<div class='okbox'>پراکسی اطمینان: {doc['quality']['confidence_proxy']['value']} "
            f"({doc['quality']['confidence_proxy']['name']}) — {doc['quality']['confidence_proxy']['calibration_caveat']}<br>"
            f"قطعات علامت‌دار برای بازبینی: {doc['quality']['flagged_segments']} · "
            f"سرکوب‌شده (توهم در سکوت): {doc['quality']['removed_hallucinations']['count']}</div>",
            unsafe_allow_html=True,
        )
        if doc["quality"]["flagged_segments"]:
            flagged = [(i, s) for i, s in enumerate(result.segments) if s.review.get("flag")]
            with st.expander("قطعات علامت‌دار برای بازبینی"):
                for i, s in flagged[:30]:
                    st.markdown(f"- [{s.start:.1f}s–{s.end:.1f}s] {s.text} — دلایل: {'، '.join(s.review.get('reasons', []))}")
        st.text_area("متن کامل", result.txt_text, height=420)

        sha = doc["source"]["sha256"][:16]
        out_dir = cfg.outputs_dir() / sha
        d1, d2, d3 = st.columns(3)
        d1.download_button("دانلود TXT", result.txt_text, file_name=f"{sha}.txt", mime="text/plain")
        d2.download_button("دانلود SRT", result.srt_text, file_name=f"{sha}.srt", mime="text/srt")
        d3.download_button("دانلود JSON", json.dumps(doc, ensure_ascii=False, indent=2),
                           file_name=f"{sha}.json", mime="application/json")
        schema_issues = check_document(doc)
        if schema_issues:
            st.warning("هشدار سازگاری اسکیما: " + "؛ ".join(schema_issues[:4]))

with tab_history:
    out_root = cfg.outputs_dir()
    items = []
    if out_root.exists():
        for d in sorted(out_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            meta = d / "meta.json"
            if d.is_dir() and meta.exists():
                try:
                    items.append((d, json.loads(meta.read_text(encoding="utf-8"))))
                except Exception:
                    items.append((d, {"file_name": d.name, "status": "خراب/ناخوانا"}))
    if not items:
        st.caption("تاریخچه‌ای موجود نیست.")
    for d, meta in items[: int(cfg["ui"]["max_history_items"])]:
        created = str(meta.get("created_at", ""))[:19].replace("T", " ")
        title = f"{created} — {meta.get('file_name', d.name)} — {meta.get('profile', '—')} — {meta.get('model', '—')}"
        with st.expander(title):
            st.markdown(
                f"مدت: {human_duration(float(meta.get('duration_s') or 0))} · "
                f"زبان: {meta.get('language', '—')} · "
                f"پراکسی اطمینان: {meta.get('confidence_proxy', '—')} · "
                f"وضعیت: {meta.get('status', '—')}"
            )
            for fname, label, mime in (("transcript.txt", "TXT", "text/plain"), ("transcript.srt", "SRT", "text/srt"),
                                        ("transcript.json", "JSON", "application/json")):
                fp = d / fname
                if fp.exists():
                    st.download_button(f"دانلود {label}", fp.read_bytes(), file_name=f"{d.name}.{fname.split('.')[-1]}",
                                       mime=mime, key=f"dl-{d.name}-{fname}")
                else:
                    st.caption(f"⚠️ artifact «{fname}» موجود نیست یا خراب است.")

with tab_quality:
    st.subheader("بنچمارک کیفیت")
    report_path = ROOT / "benchmark" / "benchmark_report.json"
    rep = None
    if report_path.exists():
        try:
            rep = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            rep = None
    real_benchmark = bool(rep) and str(rep.get("status", "")).startswith("ran") and bool(rep.get("per_profile"))
    if real_benchmark:
        st.markdown(f"تاریخ اجرای بنچمارک: {rep.get('run_at', '—')} · زیرمجموعه: {rep.get('corpus', '—')}")
        st.json(rep.get("per_profile", {}))
        st.caption(f"Gate رگرسیون: {rep.get('gate', {}).get('status', '—')}")
    else:
        st.markdown("<div class='notice'>بنچمارک اجرا نشده است. تا اجرای واقعی روی مجموعه دارای مجوز و "
                    "رونوشت انسانی، هیچ عدد دقتی ارائه نمی‌شود.</div>", unsafe_allow_html=True)
    st.divider()
    st.caption(" این ابزار ادعای دقت اندازه‌گیری‌نشده ندارد؛ تنها عنوان رابط توسط مالک تعیین شده است.")
