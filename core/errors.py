"""Central catalogue of user-facing Persian messages.

Every user-facing error/warning text lives here so that the UI, CLI and core
raise exactly the same wording. Keys are English, values are Persian.
"""


class CoreError(Exception):
    """Base error carrying an English code, Persian message and the config key."""

    def __init__(self, code: str, message_fa: str, key: str = "") -> None:
        self.code = code
        self.message_fa = message_fa
        self.key = key
        super().__init__(f"[{code}] {message_fa} (key={key})" if key else f"[{code}] {message_fa}")


class ConfigInvalid(CoreError):
    pass


class InputRejected(CoreError):
    pass


class InputWarning(CoreError):
    """Raised as a decision object instead of an exception in limiting; kept for clarity."""


class AudioError(CoreError):
    pass


class BackendError(CoreError):
    pass


MESSAGES_FA = {
    # limits
    "limit_size_hard": (
        "حجم فایل شما {size_mb:.1f} مگابایت است و از سقف مجاز "
        "({max_mb} مگابایت، کلید limits.max_upload_mb) بیشتر است. "
        "پردازش متوقف شد. برای فایل بزرگ‌تر، مقدار limits.max_upload_mb را در config.yaml بالا ببرید، "
        "make install را اجرا کنید و سرور Streamlit را دوباره راه‌اندازی کنید."
    ),
    "limit_duration_hard": (
        "مدت فایل {duration_h:.2f} ساعت است و از سقف مجاز "
        "({max_h} ساعت، کلید limits.max_duration_hours) بیشتر است. پردازش متوقف شد."
    ),
    "limit_size_warn": (
        "حجم فایل {size_mb:.1f} مگابایت است و به مرز هشدار "
        "({warn_mb} مگابایت، کلید limits.warn_upload_mb) رسیده است."
    ),
    "limit_duration_warn": (
        "مدت فایل {duration_h:.2f} ساعت است و به مرز هشدار "
        "({warn_h} ساعت، کلید limits.warn_duration_hours) رسیده است."
    ),
    "limit_ext": (
        "پسوند فایل «{ext}» پشتیبانی نمی‌شود. پسوندهای مجاز (limits.allowed_extensions): {allowed}"
    ),
    # probe / audio
    "probe_no_stream": "فایل صوتی قابل استفاده ندارد (هیچ استریم صوتی پیدا نشد).",
    "probe_bad_file": "فایل قابل خواندن نیست یا خراب است: {detail}",
    "probe_unknown_duration": (
        "مدت فایل قابل تعیین نیست ({detail}). برای اثبات رعایت سقف زمانی، پردازش متوقف شد. "
        "اگر مطمئن هستید مدت مجاز است، فایل را با ffmpeg بازمحاط‌بندی/تبدیل کنید."
    ),
    "probe_codec": "ترکیب کدک/محفظه پشتیبانی نمی‌شود: {detail}",
    "extract_failed": "استخراج صدا با ffmpeg شکست خورد: {detail}",
    "extract_timeout": "استخراج صدا بیش از حد طول کشید و متوقف شد (کلید audio.extract_timeout_s).",
    "disk_insufficient": (
        "فضای دیسک کافی نیست: برآورد نیاز {need_gb:.2f} گیگابایت و فضای آزاد {free_gb:.2f} گیگابایت است "
        "(با ضریب امن storage.disk_safety_factor). برای جلوگیری از شکست وسط کار متوقف شد."
    ),
    "empty_file": "فایل خالی است.",
    # config
    "config_missing": "فایل پیکربندی پیدا نشد: {path}",
    "config_yaml": "فایل پیکربندی YAML معتبر نیست: {detail} (فایل: {path})",
    "config_key": "مقدار کلید «{key}» نامعتبر است: {detail}",
    "config_unknown_key": "کلید ناشناخته در پیکربندی: «{key}». {policy}",
    "config_warn_ge_max": (
        "آستانه هشدار باید کمتر از سقف باشد: «{warn_key}» ({warn}) باید کوچک‌تر از «{max_key}» ({max}) باشد."
    ),
    "config_profile_unknown": "پروفایل «{name}» معتبر نیست. پروفایل‌های مجاز: {allowed}",
    "config_ext": "پسوند نامعتبر در limits.allowed_extensions: «{ext}»",
    "config_backend": "بک‌اند ناشناخته «{backend}» برای مدل {name} (کلید models.*.backend)",
    # model / backend
    "model_download_failed": (
        "دریافت/بارگذاری مدل {name}@{revision} ممکن نشد: {detail}. "
        "اگر آفلاین هستید، scripts/download_model.py را با شبکه اجرا کنید."
    ),
    "model_incompatible": "مدل {name} با بک‌اند {backend} سازگار نیست: {detail}",
    "vad_param_unsupported": (
        "پارامتر VAD «{param}» در بک‌اند «{backend}» پشتیبانی نمی‌شود. "
        "یا پیکربندی را اصلاح کنید یا نگاشت صریح را در owner/VAD_MATRIX.md ببینید."
    ),
    "hw_insufficient": (
        "حافظه کافی برای بارگذاری مدل وجود ندارد (RAM آزاد: {avail_gb:.2f} گیگابایت). "
        "مدل کوچک‌تر/بک‌اند سبک‌تر را پیکربندی کنید."
    ),
    # checkpoint
    "checkpoint_corrupt": "چک‌پوینت خراب یا ناقص بود و نادیده گرفته شد (بازسازی از صفر/چانک‌های معتبر).",
    "checkpoint_incompatible": (
        "چک‌پوینت با پیکربندی فعلی ناسازگار است (تفاوت: {detail})؛ از قطعات آن استفاده نشد."
    ),
    "checkpoint_locked": "یک پردازش دیگر روی همین فایل در حال اجراست (قفل: {path}).",
    # guards / output
    "guard_suppressed": "قطعه مشکوک به توهم در سکوت تأییدشده سرکوب شد (شمارش در JSON).",
    "output_failed": "نوشتن خروجی شکست خورد: {detail}",
    "schema_mismatch": "خروجی با اسکیمای نسخه {version} سازگار نیست: {detail}",
    # UI-only strings are defined in app.py with the same tone.
}
