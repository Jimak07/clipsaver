"""Configuration loader for the Telegram Video Downloader Bot."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_FREE_DAILY_LIMIT = 5
DEFAULT_MAX_FILE_SIZE_MB = 49
DEFAULT_MAX_TOTAL_DOWNLOAD_MB = 150
DEFAULT_MAX_MEDIA_ITEMS = 35
DEFAULT_PRO_PRICE_STARS = 100
DEFAULT_PRO_DURATION_DAYS = 30
DEFAULT_REFERRAL_BONUS_DOWNLOADS = 3
DEFAULT_AUDIO_PRO_ONLY = False
DEFAULT_ADSGRAM_BLOCK_ID = ""
DEFAULT_ADSGRAM_TOKEN = ""
DEFAULT_AD_REWARD_DOWNLOADS = 3
DEFAULT_AD_MAX_CLAIMS_PER_DAY = 3
DEFAULT_AD_EVERY_N_DOWNLOADS = 1
DEFAULT_DATABASE_PATH = "bot_data.db"
DEFAULT_LOG_LEVEL = "INFO"


@dataclass(frozen=True, slots=True)
class Settings:
    """Validated runtime settings loaded from environment variables."""

    bot_token: str
    free_daily_limit: int = DEFAULT_FREE_DAILY_LIMIT
    max_file_size_mb: int = DEFAULT_MAX_FILE_SIZE_MB
    max_total_download_mb: int = DEFAULT_MAX_TOTAL_DOWNLOAD_MB
    max_media_items: int = DEFAULT_MAX_MEDIA_ITEMS
    pro_price_stars: int = DEFAULT_PRO_PRICE_STARS
    pro_duration_days: int = DEFAULT_PRO_DURATION_DAYS
    referral_bonus_downloads: int = DEFAULT_REFERRAL_BONUS_DOWNLOADS
    audio_pro_only: bool = DEFAULT_AUDIO_PRO_ONLY
    adsgram_block_id: str = DEFAULT_ADSGRAM_BLOCK_ID
    adsgram_token: str = DEFAULT_ADSGRAM_TOKEN
    ad_reward_downloads: int = DEFAULT_AD_REWARD_DOWNLOADS
    ad_max_claims_per_day: int = DEFAULT_AD_MAX_CLAIMS_PER_DAY
    ad_every_n_downloads: int = DEFAULT_AD_EVERY_N_DOWNLOADS
    database_path: str = DEFAULT_DATABASE_PATH
    log_level: str = DEFAULT_LOG_LEVEL
    admin_ids: frozenset[int] = field(default_factory=frozenset)

    @property
    def max_file_size_bytes(self) -> int:
        """Maximum allowed upload size in bytes."""
        return self.max_file_size_mb * 1024 * 1024

    @property
    def adsgram_enabled(self) -> bool:
        """Return True when both AdsGram block ID and token are configured."""
        return bool(self.adsgram_block_id and self.adsgram_token)


def _parse_positive_int(
    name: str,
    default: int,
    *,
    max_value: int | None = None,
) -> int:
    """Read and validate a positive integer environment variable."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default

    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}.") from exc

    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}.")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}.")
    return value


def _parse_non_negative_int(name: str, default: int) -> int:
    """Read and validate an integer environment variable >= 0."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default

    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}.") from exc

    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}.")
    return value


def _parse_bool(name: str, default: bool) -> bool:
    """Read and validate a boolean environment variable."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default

    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean (true/false), got {raw!r}.")


def _parse_adsgram_block_id(name: str = "ADSGRAM_BLOCK_ID") -> str:
    """Parse numeric AdsGram block ID, automatically stripping any leading 'bot-' prefix."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return ""

    cleaned = raw.strip()
    if cleaned.lower().startswith("bot-"):
        cleaned = cleaned[4:].strip()

    if not cleaned or not cleaned.isdigit():
        raise ValueError(
            f"{name} must be a numeric block ID (optionally prefixed with 'bot-'), got {raw!r}."
        )
    return cleaned


def _parse_admin_ids(name: str = "ADMIN_IDS") -> frozenset[int]:
    """Read and validate a comma-separated list of positive integer user IDs."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return frozenset()

    ids: set[int] = set()
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        try:
            user_id = int(token)
        except ValueError as exc:
            raise ValueError(f"{name} must contain comma-separated integers, got {token!r}.") from exc
        if user_id < 1:
            raise ValueError(f"{name} entries must be positive integers, got {user_id}.")
        ids.add(user_id)
    return frozenset(ids)


def load_settings(
    dotenv_path: str | Path | None = None,
    *,
    require_token: bool = True,
) -> Settings:
    """Load and validate bot settings from `.env` and process environment."""
    load_dotenv(dotenv_path=dotenv_path)

    bot_token = os.getenv("BOT_TOKEN", "").strip()
    if require_token and not bot_token:
        raise ValueError(
            "BOT_TOKEN is not set. Create a .env file from .env.example and set BOT_TOKEN."
        )

    free_daily_limit = _parse_positive_int("FREE_DAILY_LIMIT", DEFAULT_FREE_DAILY_LIMIT)
    max_file_size_mb = _parse_positive_int(
        "MAX_FILE_SIZE_MB",
        DEFAULT_MAX_FILE_SIZE_MB,
        max_value=50,
    )
    max_total_download_mb = _parse_positive_int(
        "MAX_TOTAL_DOWNLOAD_MB",
        DEFAULT_MAX_TOTAL_DOWNLOAD_MB,
    )
    max_media_items = _parse_positive_int("MAX_MEDIA_ITEMS", DEFAULT_MAX_MEDIA_ITEMS)
    pro_price_stars = _parse_positive_int("PRO_PRICE_STARS", DEFAULT_PRO_PRICE_STARS)
    pro_duration_days = _parse_positive_int("PRO_DURATION_DAYS", DEFAULT_PRO_DURATION_DAYS)
    referral_bonus_downloads = _parse_positive_int(
        "REFERRAL_BONUS_DOWNLOADS",
        DEFAULT_REFERRAL_BONUS_DOWNLOADS,
    )
    audio_pro_only = _parse_bool("AUDIO_PRO_ONLY", DEFAULT_AUDIO_PRO_ONLY)
    adsgram_block_id = _parse_adsgram_block_id("ADSGRAM_BLOCK_ID")
    adsgram_token = os.getenv("ADSGRAM_TOKEN", DEFAULT_ADSGRAM_TOKEN).strip()
    ad_reward_downloads = _parse_positive_int(
        "AD_REWARD_DOWNLOADS",
        DEFAULT_AD_REWARD_DOWNLOADS,
    )
    ad_max_claims_per_day = _parse_positive_int(
        "AD_MAX_CLAIMS_PER_DAY",
        DEFAULT_AD_MAX_CLAIMS_PER_DAY,
    )
    ad_every_n_downloads = _parse_non_negative_int(
        "AD_EVERY_N_DOWNLOADS",
        DEFAULT_AD_EVERY_N_DOWNLOADS,
    )
    database_path = os.getenv("DATABASE_PATH", DEFAULT_DATABASE_PATH).strip() or DEFAULT_DATABASE_PATH
    log_level = os.getenv("LOG_LEVEL", DEFAULT_LOG_LEVEL).strip().upper() or DEFAULT_LOG_LEVEL
    admin_ids = _parse_admin_ids("ADMIN_IDS")

    return Settings(
        bot_token=bot_token,
        free_daily_limit=free_daily_limit,
        max_file_size_mb=max_file_size_mb,
        max_total_download_mb=max_total_download_mb,
        max_media_items=max_media_items,
        pro_price_stars=pro_price_stars,
        pro_duration_days=pro_duration_days,
        referral_bonus_downloads=referral_bonus_downloads,
        audio_pro_only=audio_pro_only,
        adsgram_block_id=adsgram_block_id,
        adsgram_token=adsgram_token,
        ad_reward_downloads=ad_reward_downloads,
        ad_max_claims_per_day=ad_max_claims_per_day,
        ad_every_n_downloads=ad_every_n_downloads,
        database_path=database_path,
        log_level=log_level,
        admin_ids=admin_ids,
    )
