"""Unit tests for URL validation, config loading, and SQLite quota reset logic."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from bot import format_quota_line, is_admin
from config import load_settings
from database import Database, QuotaStatus, UserRecord
from downloader import (
    UnsupportedURLError,
    build_format_selector,
    extract_supported_url,
    validate_url,
)


class FakeClock:
    """Mutable UTC clock for deterministic quota rollover and Pro expiry tests."""

    def __init__(self, initial: datetime) -> None:
        self.current = initial

    def __call__(self) -> datetime:
        return self.current

    def advance(self, **kwargs: int) -> None:
        self.current += timedelta(**kwargs)


@pytest.mark.parametrize(
    ("url", "expected_platform"),
    [
        ("https://www.tiktok.com/@creator/video/7123456789012345678", "tiktok"),
        ("https://vm.tiktok.com/ZM8abc123/", "tiktok"),
        ("https://vt.tiktok.com/ZS8xyz987/", "tiktok"),
        ("https://www.instagram.com/reel/CxYz12345/", "instagram"),
        ("https://instagram.com/p/AbCdEf12345/", "instagram"),
        ("https://instagr.am/p/AbCdEf12345/", "instagram"),
        ("https://x.com/user/status/1800000000000000000", "x"),
        ("https://twitter.com/user/status/1800000000000000000", "x"),
        ("https://mobile.twitter.com/user/status/1800000000000000000", "x"),
        ("https://www.pinterest.com/pin/123456789012345678/", "pinterest"),
        ("https://pin.it/3AbCdEf", "pinterest"),
        ("https://www.pinterest.co.uk/pin/123456789012345678/", "pinterest"),
        ("https://www.youtube.com/shorts/dQw4w9WgXcQ", "youtube"),
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "youtube"),
        ("https://youtu.be/dQw4w9WgXcQ", "youtube"),
        ("https://m.youtube.com/watch?v=dQw4w9WgXcQ", "youtube"),
    ],
)
def test_validate_url_accepts_supported_platforms(url: str, expected_platform: str) -> None:
    result = validate_url(url)
    assert result.platform == expected_platform
    assert result.url == url


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "not a url",
        "ftp://tiktok.com/@user/video/123",
        "javascript:alert(1)",
        "file:///etc/passwd",
        "https://example.com/video.mp4",
        "https://vimeo.com/123456789",
        "https://evil-tiktok.com/@user/video/123",
        "https://tiktok.com.evil.com/@user/video/123",
        "https://tiktok.com@evil.com/@user/video/123",
        "https://www.youtube.com/",
        "https://x.com",
    ],
)
def test_validate_url_rejects_invalid_or_unsupported_links(bad_url: str) -> None:
    with pytest.raises(UnsupportedURLError):
        validate_url(bad_url)


def test_extract_supported_url_from_message_text() -> None:
    text = "Look at this clip: https://example.com/ignore and https://youtu.be/dQw4w9WgXcQ!"
    extracted = extract_supported_url(text)
    assert extracted is not None
    assert extracted.platform == "youtube"
    assert extracted.url == "https://youtu.be/dQw4w9WgXcQ"


def test_extract_supported_url_returns_none_when_no_supported_links() -> None:
    assert extract_supported_url("Visit https://example.com/docs for details.") is None
    assert extract_supported_url("Plain text message without links") is None


def test_build_format_selector_default_49mb() -> None:
    assert (
        build_format_selector(49)
        == "best[ext=mp4][filesize<49M]/bestvideo[ext=mp4][filesize<40M]+bestaudio[ext=m4a]/best"
    )


def test_load_settings_defaults_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in (
        "BOT_TOKEN",
        "FREE_DAILY_LIMIT",
        "MAX_FILE_SIZE_MB",
        "PRO_PRICE_STARS",
        "PRO_DURATION_DAYS",
        "DATABASE_PATH",
        "LOG_LEVEL",
        "ADMIN_IDS",
    ):
        monkeypatch.delenv(var, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text("BOT_TOKEN=123456:TEST_TOKEN\n", encoding="utf-8")

    settings = load_settings(dotenv_path=env_file)
    assert settings.bot_token == "123456:TEST_TOKEN"
    assert settings.free_daily_limit == 5
    assert settings.max_file_size_mb == 49
    assert settings.pro_price_stars == 100
    assert settings.admin_ids == frozenset()

    monkeypatch.delenv("BOT_TOKEN", raising=False)
    empty_env = tmp_path / ".empty.env"
    empty_env.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="BOT_TOKEN"):
        load_settings(dotenv_path=empty_env)


def test_admin_ids_parsing_and_permanent_pro_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ADMIN_IDS", raising=False)
    monkeypatch.setenv("BOT_TOKEN", "123456:TEST_TOKEN")

    empty_env = tmp_path / ".empty.env"
    empty_env.write_text("", encoding="utf-8")

    # Empty / unset defaults to empty set
    assert load_settings(dotenv_path=empty_env).admin_ids == frozenset()

    # Whitespace-only defaults to empty set
    monkeypatch.setenv("ADMIN_IDS", "   ")
    assert load_settings(dotenv_path=empty_env).admin_ids == frozenset()

    # Comma-separated IDs with spaces, duplicates, and trailing comma
    monkeypatch.setenv("ADMIN_IDS", " 111111, 222222 , 111111, ")
    settings = load_settings(dotenv_path=empty_env)
    assert settings.admin_ids == frozenset({111111, 222222})
    assert is_admin(111111, settings) is True
    assert is_admin(999999, settings) is False

    # Admin formatting shows permanent Pro (Admin) access
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    dummy_quota = QuotaStatus(
        user=UserRecord(
            user_id=111111,
            username="admin",
            is_pro=False,
            pro_until=None,
            downloads_today=10,
            last_reset_date="2026-06-01",
            created_at=now,
        ),
        free_daily_limit=5,
        remaining_today=0,
        can_download=False,
    )
    assert "Pro (Admin)" in format_quota_line(dummy_quota, is_admin_user=True)

    # Invalid values raise ValueError
    monkeypatch.setenv("ADMIN_IDS", "111111,not_an_int")
    with pytest.raises(ValueError, match="ADMIN_IDS"):
        load_settings(dotenv_path=empty_env)

    monkeypatch.setenv("ADMIN_IDS", "0")
    with pytest.raises(ValueError, match="ADMIN_IDS"):
        load_settings(dotenv_path=empty_env)


@pytest.mark.asyncio
async def test_sqlite_daily_quota_and_utc_midnight_reset(tmp_path: Path) -> None:
    clock = FakeClock(datetime(2026, 6, 1, 23, 50, 0, tzinfo=timezone.utc))
    db_path = tmp_path / "quota_test.db"

    async with Database(db_path, now_fn=clock) as db:
        status = await db.get_quota_status(user_id=101, free_daily_limit=3, username="alice")
        assert status.can_download is True
        assert status.remaining_today == 3
        assert status.user.downloads_today == 0
        assert status.user.last_reset_date == "2026-06-01"

        for expected_count in (1, 2, 3):
            updated = await db.increment_downloads(user_id=101, username="alice")
            assert updated.downloads_today == expected_count

        exhausted = await db.get_quota_status(user_id=101, free_daily_limit=3, username="alice")
        assert exhausted.can_download is False
        assert exhausted.remaining_today == 0
        assert exhausted.user.downloads_today == 3

        # Advance past 00:00 UTC on the next day
        clock.advance(minutes=15)
        reset_status = await db.get_quota_status(user_id=101, free_daily_limit=3, username="alice")
        assert reset_status.can_download is True
        assert reset_status.remaining_today == 3
        assert reset_status.user.downloads_today == 0
        assert reset_status.user.last_reset_date == "2026-06-02"


@pytest.mark.asyncio
async def test_increment_after_utc_rollover_starts_from_one(tmp_path: Path) -> None:
    clock = FakeClock(datetime(2026, 6, 1, 22, 0, 0, tzinfo=timezone.utc))
    db_path = tmp_path / "rollover_increment.db"

    async with Database(db_path, now_fn=clock) as db:
        await db.increment_downloads(user_id=202, username="bob")
        await db.increment_downloads(user_id=202, username="bob")

        # Jump to the next UTC day without calling get_quota_status first
        clock.advance(hours=3)
        after_rollover = await db.increment_downloads(user_id=202, username="bob")
        assert after_rollover.last_reset_date == "2026-06-02"
        assert after_rollover.downloads_today == 1


@pytest.mark.asyncio
async def test_pro_activation_bypasses_limit_and_expires_cleanly(tmp_path: Path) -> None:
    clock = FakeClock(datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc))
    db_path = tmp_path / "pro_test.db"

    async with Database(db_path, now_fn=clock) as db:
        # Exhaust free quota
        for _ in range(2):
            await db.increment_downloads(user_id=303, username="carol")

        before_pro = await db.get_quota_status(user_id=303, free_daily_limit=2, username="carol")
        assert before_pro.can_download is False

        # Activate 30 days of Pro
        pro_user = await db.activate_pro(user_id=303, duration_days=30, username="carol")
        assert pro_user.is_pro is True
        assert pro_user.pro_until == datetime(2026, 7, 1, 12, 0, 0, tzinfo=timezone.utc)

        pro_status = await db.get_quota_status(user_id=303, free_daily_limit=2, username="carol")
        assert pro_status.can_download is True
        assert pro_status.remaining_today is None

        # Extending Pro stacks on top of existing pro_until
        extended_user = await db.activate_pro(user_id=303, duration_days=10, username="carol")
        assert extended_user.pro_until == datetime(2026, 7, 11, 12, 0, 0, tzinfo=timezone.utc)

        # Advance past Pro expiration
        clock.advance(days=41)
        expired_status = await db.get_quota_status(user_id=303, free_daily_limit=2, username="carol")
        assert expired_status.user.is_pro is False
        assert expired_status.user.pro_until is None
        assert expired_status.can_download is True
        assert expired_status.remaining_today == 2
