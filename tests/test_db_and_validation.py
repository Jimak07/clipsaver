"""Unit tests for URL validation, config loading, and SQLite quota reset logic."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiosqlite
import pytest
from aiogram.enums import ParseMode
from aiogram.types import InputMediaPhoto, InputMediaVideo

import downloader
from adsgram import AdsGramAd, fetch_adsgram_ad, parse_adsgram_response
from bot import (
    CALLBACK_INVITE_FRIENDS,
    CALLBACK_UPGRADE_PRO_PAY,
    CALLBACK_WATCH_AD,
    build_adsgram_keyboard,
    build_caption_keyboard,
    build_invite_content,
    build_limit_reached_keyboard,
    build_post_action_keyboard,
    chunk_media_items,
    deliver_ad_reward,
    deliver_audio_callback,
    deliver_caption_callback,
    deliver_invite_callback,
    deliver_upgrade_callback,
    deliver_watch_ad_callback,
    format_limit_reached_message,
    format_quota_line,
    is_admin,
    maybe_send_post_download_ad,
    parse_referral_payload,
    send_download_result,
    should_show_post_download_ad,
    split_telegram_text,
)
from config import Settings, load_settings
from database import Database, QuotaStatus, UserRecord
from downloader import (
    DEFAULT_MAX_TOTAL_DOWNLOAD_MB,
    MAX_MEDIA_ITEMS,
    MAX_TELEGRAM_PHOTO_BYTES,
    TELEGRAM_MEDIA_GROUP_LIMIT,
    TELEGRAM_MEDIA_GROUP_MAX_BYTES,
    DownloadedAudio,
    DownloadResult,
    FileTooLargeError,
    MediaDownloadError,
    MediaItem,
    UnsupportedURLError,
    build_audio_format_selector,
    build_format_selector,
    collect_media_items,
    download_audio,
    download_media,
    extract_caption_from_gallery_metadata,
    extract_caption_from_ytdlp_info,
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
        "MAX_TOTAL_DOWNLOAD_MB",
        "MAX_MEDIA_ITEMS",
        "PRO_PRICE_STARS",
        "PRO_DURATION_DAYS",
        "REFERRAL_BONUS_DOWNLOADS",
        "AUDIO_PRO_ONLY",
        "ADSGRAM_BLOCK_ID",
        "ADSGRAM_TOKEN",
        "AD_REWARD_DOWNLOADS",
        "AD_MAX_CLAIMS_PER_DAY",
        "AD_EVERY_N_DOWNLOADS",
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
    assert settings.max_total_download_mb == 150
    assert settings.max_media_items == 35
    assert settings.audio_pro_only is False
    assert settings.adsgram_block_id == ""
    assert settings.adsgram_token == ""
    assert settings.ad_reward_downloads == 2
    assert settings.ad_max_claims_per_day == 3
    assert settings.ad_every_n_downloads == 1
    assert settings.adsgram_enabled is False
    assert settings.pro_price_stars == 100
    assert settings.referral_bonus_downloads == 3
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


def test_referral_payload_parsing_and_invite_helpers() -> None:
    assert parse_referral_payload("ref_12345") == 12345
    assert parse_referral_payload("  ref_99  ") == 99
    assert parse_referral_payload("ref_0") is None
    assert parse_referral_payload("ref_-5") is None
    assert parse_referral_payload("ref_abc") is None
    assert parse_referral_payload("other_123") is None
    assert parse_referral_payload(None) is None

    text, keyboard = build_invite_content(
        user_id=42,
        bot_username="my_video_bot",
        referrals_count=2,
        bonus_downloads=6,
        referral_bonus=3,
    )
    assert "https://t.me/my_video_bot?start=ref_42" in text
    assert "Friends invited: <b>2</b>" in text
    assert "Available bonus downloads: <b>6</b>" in text
    assert keyboard is not None
    share_button = keyboard.inline_keyboard[0][0]
    assert share_button.url is not None
    assert share_button.url.startswith("https://t.me/share/url?")

    limit_kb = build_limit_reached_keyboard(referral_bonus=3, ad_reward=2)
    buttons = [row[0] for row in limit_kb.inline_keyboard]
    assert [b.text for b in buttons] == [
        "👥 Invite a Friend (+3 Downloads)",
        "📺 View Quick Ad (+2 Downloads)",
        "💎 Go Pro / Upgrade (Unlimited)",
    ]
    assert [b.callback_data for b in buttons] == [
        CALLBACK_INVITE_FRIENDS,
        CALLBACK_WATCH_AD,
        CALLBACK_UPGRADE_PRO_PAY,
    ]


@pytest.mark.asyncio
async def test_safe_schema_migration_preserves_legacy_users_table(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    created_iso = datetime(2026, 5, 1, 10, 0, 0, tzinfo=timezone.utc).isoformat()

    # Simulate an older schema without referral/bonus/total columns or payments table
    async with aiosqlite.connect(db_path) as conn:
        await conn.execute(
            """
            CREATE TABLE users (
                user_id INTEGER PRIMARY KEY,
                username TEXT,
                is_pro INTEGER NOT NULL DEFAULT 0,
                pro_until TEXT,
                downloads_today INTEGER NOT NULL DEFAULT 0,
                last_reset_date TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        await conn.execute(
            """
            INSERT INTO users (
                user_id, username, is_pro, pro_until, downloads_today, last_reset_date, created_at
            )
            VALUES (777, 'legacy_user', 0, NULL, 2, '2026-06-01', ?)
            """,
            (created_iso,),
        )
        await conn.commit()

    clock = FakeClock(datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc))
    async with Database(db_path, now_fn=clock) as db:
        # Running init() a second time should be safely idempotent
        await db.init()

        user = await db.get_or_create_user(user_id=777)
        assert user.username == "legacy_user"
        assert user.downloads_today == 2
        assert user.bonus_downloads == 0
        assert user.total_downloads == 0
        assert user.referred_by is None
        assert user.referrals_count == 0

        # Verify payments table exists and accepts inserts
        payment_id = await db.record_payment(user_id=777, stars_amount=100)
        assert payment_id >= 1


@pytest.mark.asyncio
async def test_referral_crediting_self_block_and_duplicate_prevention(tmp_path: Path) -> None:
    clock = FakeClock(datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc))
    db_path = tmp_path / "referrals.db"

    async with Database(db_path, now_fn=clock) as db:
        # Existing referrer joins first
        referrer_reg = await db.register_user_with_referral(user_id=1000, username="referrer")
        assert referrer_reg.is_new_user is True
        assert referrer_reg.credited is False

        # Brand-new user joins via valid referral link
        referred_reg = await db.register_user_with_referral(
            user_id=2000,
            username="friend",
            referrer_id=1000,
            bonus_downloads=3,
        )
        assert referred_reg.is_new_user is True
        assert referred_reg.credited is True
        assert referred_reg.referrer_id == 1000
        assert referred_reg.bonus_awarded == 3
        assert referred_reg.user.referred_by == 1000

        referrer = await db.get_or_create_user(user_id=1000)
        assert referrer.referrals_count == 1
        assert referrer.bonus_downloads == 3

        # Duplicate referral by already-existing user must not credit again
        duplicate_reg = await db.register_user_with_referral(
            user_id=2000,
            username="friend",
            referrer_id=1000,
            bonus_downloads=3,
        )
        assert duplicate_reg.is_new_user is False
        assert duplicate_reg.credited is False
        assert duplicate_reg.bonus_awarded == 0

        # Self-referral by brand-new user must be blocked
        self_ref = await db.register_user_with_referral(
            user_id=3000,
            username="self_ref",
            referrer_id=3000,
            bonus_downloads=3,
        )
        assert self_ref.is_new_user is True
        assert self_ref.credited is False
        assert self_ref.user.referred_by is None
        assert self_ref.user.bonus_downloads == 0

        # Non-existent referrer ID must be ignored
        ghost_ref = await db.register_user_with_referral(
            user_id=4000,
            username="ghost_ref",
            referrer_id=999999,
            bonus_downloads=3,
        )
        assert ghost_ref.is_new_user is True
        assert ghost_ref.credited is False
        assert ghost_ref.user.referred_by is None

        # Referrer count and bonus remain unchanged after invalid attempts
        referrer_after = await db.get_or_create_user(user_id=1000)
        assert referrer_after.referrals_count == 1
        assert referrer_after.bonus_downloads == 3


@pytest.mark.asyncio
async def test_bonus_downloads_consumed_after_daily_limit_and_persist_across_midnight(
    tmp_path: Path,
) -> None:
    clock = FakeClock(datetime(2026, 6, 1, 23, 30, 0, tzinfo=timezone.utc))
    db_path = tmp_path / "bonus_downloads.db"

    async with Database(db_path, now_fn=clock) as db:
        await db.register_user_with_referral(user_id=10, username="inviter")
        await db.register_user_with_referral(
            user_id=11, username="invitee", referrer_id=10, bonus_downloads=3
        )

        # Free limit = 2, bonus_downloads = 3
        # First 2 downloads consume daily free allowance; bonus stays at 3
        u1 = await db.increment_downloads(user_id=10, free_daily_limit=2)
        assert (u1.downloads_today, u1.bonus_downloads, u1.total_downloads) == (1, 3, 1)

        u2 = await db.increment_downloads(user_id=10, free_daily_limit=2)
        assert (u2.downloads_today, u2.bonus_downloads, u2.total_downloads) == (2, 3, 2)

        # Daily quota is 0, but bonus downloads allow continuing
        quota_mid = await db.get_quota_status(user_id=10, free_daily_limit=2)
        assert quota_mid.remaining_today == 0
        assert quota_mid.user.bonus_downloads == 3
        assert quota_mid.can_download is True

        # Next 2 downloads consume bonus_downloads (3 -> 2 -> 1)
        u3 = await db.increment_downloads(user_id=10, free_daily_limit=2)
        assert (u3.downloads_today, u3.bonus_downloads, u3.total_downloads) == (3, 2, 3)

        u4 = await db.increment_downloads(user_id=10, free_daily_limit=2)
        assert (u4.downloads_today, u4.bonus_downloads, u4.total_downloads) == (4, 1, 4)

        # Roll over to next UTC day: daily quota resets, remaining 1 bonus download persists
        clock.advance(hours=1)
        next_day_quota = await db.get_quota_status(user_id=10, free_daily_limit=2)
        assert next_day_quota.remaining_today == 2
        assert next_day_quota.user.bonus_downloads == 1
        assert next_day_quota.can_download is True

        # Consume 2 fresh daily downloads + final 1 bonus download
        await db.increment_downloads(user_id=10, free_daily_limit=2)
        await db.increment_downloads(user_id=10, free_daily_limit=2)
        u_last = await db.increment_downloads(user_id=10, free_daily_limit=2)
        assert (u_last.downloads_today, u_last.bonus_downloads, u_last.total_downloads) == (3, 0, 7)

        exhausted = await db.get_quota_status(user_id=10, free_daily_limit=2)
        assert exhausted.remaining_today == 0
        assert exhausted.user.bonus_downloads == 0
        assert exhausted.can_download is False


@pytest.mark.asyncio
async def test_admin_stats_aggregation_accuracy(tmp_path: Path) -> None:
    clock = FakeClock(datetime(2026, 6, 1, 10, 0, 0, tzinfo=timezone.utc))
    db_path = tmp_path / "stats.db"

    async with Database(db_path, now_fn=clock) as db:
        # Day 1: User 1 (will have expired Pro by Day 2) and User 2 (active Pro)
        await db.get_or_create_user(user_id=1, username="u1")
        await db.get_or_create_user(user_id=2, username="u2")
        await db.increment_downloads(user_id=1, free_daily_limit=5)
        await db.increment_downloads(user_id=1, free_daily_limit=5)
        await db.activate_pro(user_id=1, duration_days=1)  # Expires 2026-06-02 10:00 UTC
        await db.record_payment(user_id=1, stars_amount=100)

        await db.activate_pro(user_id=2, duration_days=30)
        await db.record_payment(user_id=2, stars_amount=150)

        # Advance to Day 2 after User 1's Pro has expired (12:00 UTC)
        clock.advance(days=1, hours=2)

        # Day 2: User 3 joins today; User 2 and User 3 perform downloads today
        await db.get_or_create_user(user_id=3, username="u3")
        await db.increment_downloads(user_id=2, free_daily_limit=5)
        await db.increment_downloads(user_id=3, free_daily_limit=5)
        await db.increment_downloads(user_id=3, free_daily_limit=5)

        stats = await db.get_admin_stats()
        assert stats.total_users == 3
        assert stats.new_users_today == 1  # Only user 3 joined on 2026-06-02
        assert stats.downloads_today == 3  # User 1's 2 downloads from Day 1 excluded
        assert stats.total_downloads == 5  # 2 from Day 1 + 3 from Day 2
        assert stats.active_pro_users == 1  # User 2 active; User 1 expired even before sync
        assert stats.total_stars_earned == 250  # 100 + 150


def test_collect_media_items_filters_extensions_and_enforces_35_item_cap(tmp_path: Path) -> None:
    assert MAX_MEDIA_ITEMS == 35

    # Create 40 valid media files plus non-media sidecar files
    for idx in range(1, 41):
        ext = ".mp4" if idx % 5 == 0 else ".jpg"
        (tmp_path / f"item_{idx:02d}{ext}").write_bytes(b"x" * 1024)

    (tmp_path / "metadata.json").write_text("{}", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")
    (tmp_path / "partial.part").write_bytes(b"x" * 100)
    (tmp_path / "empty.jpg").write_bytes(b"")

    items = collect_media_items(tmp_path, max_items=MAX_MEDIA_ITEMS, max_file_size_mb=49)
    assert len(items) == 35
    assert sum(1 for i in items if i.kind == "photo") == 28
    assert sum(1 for i in items if i.kind == "video") == 7
    assert all(i.file_path.suffix in {".jpg", ".mp4"} for i in items)


def test_collect_media_items_enforces_total_and_per_file_caps(tmp_path: Path) -> None:
    # 12 images at 5 MB each = 60 MB (> 49 MB per-file cap, <= 150 MB total cap) -> accepted
    five_mb = b"\x00" * (5 * 1024 * 1024)
    gallery_ok = tmp_path / "gallery_60mb"
    gallery_ok.mkdir()
    for idx in range(1, 13):
        (gallery_ok / f"hd_{idx:02d}.jpg").write_bytes(five_mb)

    items = collect_media_items(
        gallery_ok,
        max_items=MAX_MEDIA_ITEMS,
        max_file_size_mb=49,
        max_total_download_mb=DEFAULT_MAX_TOTAL_DOWNLOAD_MB,
    )
    assert len(items) == 12
    assert sum(i.filesize_bytes for i in items) == 60 * 1024 * 1024

    # 16 images at 10 MB each = 160 MB (> 150 MB MAX_TOTAL_DOWNLOAD_MB) -> rejected cleanly
    ten_mb = b"\x00" * (10 * 1024 * 1024)
    gallery_too_big = tmp_path / "gallery_160mb"
    gallery_too_big.mkdir()
    for idx in range(1, 17):
        (gallery_too_big / f"huge_{idx:02d}.jpg").write_bytes(ten_mb)

    with pytest.raises(FileTooLargeError, match="150 MB"):
        collect_media_items(
            gallery_too_big,
            max_items=MAX_MEDIA_ITEMS,
            max_file_size_mb=49,
            max_total_download_mb=DEFAULT_MAX_TOTAL_DOWNLOAD_MB,
        )

    # Single file exceeding per-file limit (2 MB > 1 MB) raises FileTooLargeError when no valid items remain
    gallery_single_oversized = tmp_path / "single_over"
    gallery_single_oversized.mkdir()
    (gallery_single_oversized / "only.mp4").write_bytes(b"\x00" * (2 * 1024 * 1024))
    with pytest.raises(FileTooLargeError, match="1 MB"):
        collect_media_items(
            gallery_single_oversized,
            max_items=MAX_MEDIA_ITEMS,
            max_file_size_mb=1,
            max_total_download_mb=150,
        )


@pytest.mark.asyncio
async def test_size_aware_chunking_splits_60mb_gallery_into_under_45mb_albums(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleep_mock = AsyncMock()
    monkeypatch.setattr("bot.asyncio.sleep", sleep_mock)

    msg = AsyncMock()
    msg.answer_video = AsyncMock()
    msg.answer_photo = AsyncMock()
    msg.answer_document = AsyncMock()
    msg.answer_media_group = AsyncMock()

    # 12 images at 5 MB each = 60 MB total -> must split into [9 items (45 MB), 3 items (15 MB)]
    five_mb = 5 * 1024 * 1024
    items: list[MediaItem] = []
    for idx in range(1, 13):
        p = tmp_path / f"wall_{idx:02d}.jpg"
        p.write_bytes(b"img")
        items.append(MediaItem(file_path=p, kind="photo", filesize_bytes=five_mb))

    chunks = chunk_media_items(items)
    assert [len(c) for c in chunks] == [9, 3]
    for chunk in chunks:
        assert len(chunk) <= TELEGRAM_MEDIA_GROUP_LIMIT
        assert sum(item.filesize_bytes for item in chunk) <= TELEGRAM_MEDIA_GROUP_MAX_BYTES

    result = DownloadResult(items=tuple(items), platform="pinterest", source="gallery-dl")
    await send_download_result(msg, result, "Downloaded via @testbot")

    assert msg.answer_media_group.await_count == 2
    sent_chunks = [call.kwargs["media"] for call in msg.answer_media_group.await_args_list]
    assert [len(c) for c in sent_chunks] == [9, 3]
    assert all(item.caption is None for item in sent_chunks[0])
    assert sent_chunks[1][0].caption == "Downloaded via @testbot"
    assert all(item.caption is None for item in sent_chunks[1][1:])
    sleep_mock.assert_awaited_once_with(0.5)


@pytest.mark.asyncio
async def test_send_download_result_routing_single_video_photo_and_oversized_photo(
    tmp_path: Path,
) -> None:
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"video-data")
    small_photo_path = tmp_path / "small.jpg"
    small_photo_path.write_bytes(b"photo-data")
    large_photo_path = tmp_path / "large.png"
    large_photo_path.write_bytes(b"large-photo-data")

    def make_mock_message() -> AsyncMock:
        msg = AsyncMock()
        msg.answer_video = AsyncMock()
        msg.answer_photo = AsyncMock()
        msg.answer_document = AsyncMock()
        msg.answer_media_group = AsyncMock()
        return msg

    # 1. Single video -> answer_video
    msg_video = make_mock_message()
    video_result = DownloadResult(
        items=(MediaItem(file_path=video_path, kind="video", filesize_bytes=1024),),
        platform="tiktok",
    )
    await send_download_result(msg_video, video_result, "Downloaded via @testbot")
    msg_video.answer_video.assert_awaited_once()
    assert msg_video.answer_video.await_args.kwargs["caption"] == "Downloaded via @testbot"
    msg_video.answer_photo.assert_not_awaited()
    msg_video.answer_document.assert_not_awaited()

    # 2. Single photo <= 10 MB -> answer_photo
    msg_small = make_mock_message()
    small_photo_result = DownloadResult(
        items=(MediaItem(file_path=small_photo_path, kind="photo", filesize_bytes=5 * 1024 * 1024),),
        platform="pinterest",
        source="gallery-dl",
    )
    await send_download_result(msg_small, small_photo_result, "Downloaded via @testbot")
    msg_small.answer_photo.assert_awaited_once()
    assert msg_small.answer_photo.await_args.kwargs["caption"] == "Downloaded via @testbot"
    msg_small.answer_document.assert_not_awaited()

    # 3. Single photo > 10 MB -> answer_document fallback
    msg_large = make_mock_message()
    large_photo_result = DownloadResult(
        items=(
            MediaItem(
                file_path=large_photo_path,
                kind="photo",
                filesize_bytes=MAX_TELEGRAM_PHOTO_BYTES + 1,
            ),
        ),
        platform="x",
        source="gallery-dl",
    )
    await send_download_result(msg_large, large_photo_result, "Downloaded via @testbot")
    msg_large.answer_document.assert_awaited_once()
    assert msg_large.answer_document.await_args.kwargs["caption"] == "Downloaded via @testbot"
    msg_large.answer_photo.assert_not_awaited()


@pytest.mark.asyncio
async def test_send_download_result_multi_item_carousel_and_chunking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleep_mock = AsyncMock()
    monkeypatch.setattr("bot.asyncio.sleep", sleep_mock)

    msg = AsyncMock()
    msg.answer_video = AsyncMock()
    msg.answer_photo = AsyncMock()
    msg.answer_document = AsyncMock()
    msg.answer_media_group = AsyncMock()

    # Build 25 items (mixed photos + videos) -> expect 3 chunks: 10, 10, 5
    media_items: list[MediaItem] = []
    for idx in range(1, 26):
        if idx % 5 == 0:
            p = tmp_path / f"vid_{idx:02d}.mp4"
            p.write_bytes(b"vid")
            media_items.append(MediaItem(file_path=p, kind="video", filesize_bytes=4096))
        else:
            p = tmp_path / f"img_{idx:02d}.jpg"
            p.write_bytes(b"img")
            media_items.append(MediaItem(file_path=p, kind="photo", filesize_bytes=2048))

    carousel_result = DownloadResult(
        items=tuple(media_items),
        platform="instagram",
        source="gallery-dl",
    )
    await send_download_result(msg, carousel_result, "Downloaded via @testbot")

    assert msg.answer_media_group.await_count == 3
    sent_chunks = [call.kwargs["media"] for call in msg.answer_media_group.await_args_list]
    assert [len(chunk) for chunk in sent_chunks] == [10, 10, 5]

    # Sleep 0.5s between sequential chunks (2 sleeps for 3 chunks)
    assert sleep_mock.await_count == 2
    assert all(call.args == (0.5,) for call in sleep_mock.await_args_list)

    # First two chunks have no caption; final album has caption on its first item only
    assert all(item.caption is None for item in sent_chunks[0])
    assert all(item.caption is None for item in sent_chunks[1])
    assert isinstance(sent_chunks[2][0], InputMediaPhoto)
    assert isinstance(sent_chunks[2][4], InputMediaVideo)
    assert sent_chunks[2][0].caption == "Downloaded via @testbot"
    assert all(item.caption is None for item in sent_chunks[2][1:])


@pytest.mark.asyncio
async def test_send_download_result_separates_oversized_photo_in_carousel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleep_mock = AsyncMock()
    monkeypatch.setattr("bot.asyncio.sleep", sleep_mock)

    msg = AsyncMock()
    msg.answer_video = AsyncMock()
    msg.answer_photo = AsyncMock()
    msg.answer_document = AsyncMock()
    msg.answer_media_group = AsyncMock()

    p1 = tmp_path / "01.jpg"
    p2 = tmp_path / "02.jpg"
    p_big = tmp_path / "03.png"
    p1.write_bytes(b"a")
    p2.write_bytes(b"b")
    p_big.write_bytes(b"c")

    result = DownloadResult(
        items=(
            MediaItem(file_path=p1, kind="photo", filesize_bytes=1024),
            MediaItem(file_path=p2, kind="photo", filesize_bytes=1024),
            MediaItem(
                file_path=p_big,
                kind="photo",
                filesize_bytes=MAX_TELEGRAM_PHOTO_BYTES + 100,
            ),
        ),
        platform="x",
        source="gallery-dl",
    )
    await send_download_result(msg, result, "Downloaded via @testbot")

    msg.answer_media_group.assert_awaited_once()
    sent_album = msg.answer_media_group.await_args.kwargs["media"]
    assert len(sent_album) == 2
    assert sent_album[0].caption == "Downloaded via @testbot"
    assert sent_album[1].caption is None

    msg.answer_document.assert_awaited_once()
    assert msg.answer_document.await_args.kwargs["caption"] is None
    sleep_mock.assert_awaited_once_with(0.5)


@pytest.mark.asyncio
async def test_download_media_falls_back_to_gallery_dl_and_cleans_temp_dir(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_temp_dirs: list[Path] = []

    def fake_ytdlp_fail(*_args: object, **_kwargs: object) -> DownloadResult:
        raise MediaDownloadError("No video formats found")

    async def fake_gallery_dl(
        validated: downloader.ValidatedURL,
        target_dir: Path,
        *,
        max_file_size_mb: int,
        max_items: int = MAX_MEDIA_ITEMS,
        max_total_download_mb: int = DEFAULT_MAX_TOTAL_DOWNLOAD_MB,
        timeout_seconds: int = downloader.GALLERY_DL_TIMEOUT_SECONDS,
    ) -> DownloadResult:
        created_temp_dirs.append(target_dir.parent)
        target_dir.mkdir(parents=True, exist_ok=True)
        img1 = target_dir / "01.jpg"
        img2 = target_dir / "02.jpg"
        img1.write_bytes(b"image1")
        img2.write_bytes(b"image2")
        items = collect_media_items(
            target_dir,
            max_items=max_items,
            max_file_size_mb=max_file_size_mb,
            max_total_download_mb=max_total_download_mb,
        )
        return DownloadResult(items=items, platform=validated.platform, source="gallery-dl")

    monkeypatch.setattr(downloader, "_download_with_ytdlp_sync", fake_ytdlp_fail)
    monkeypatch.setattr(downloader, "_download_with_gallery_dl", fake_gallery_dl)

    async with download_media("https://www.instagram.com/p/AbCdEf12345/") as result:
        assert result.source == "gallery-dl"
        assert len(result.items) == 2
        assert all(item.file_path.exists() for item in result.items)

    # Verify per-request temp directory was completely removed in finally
    assert len(created_temp_dirs) == 1
    assert not created_temp_dirs[0].exists()


def test_extract_caption_from_ytdlp_info_deduplicates_and_cleans() -> None:
    # Identical title and description -> no duplication
    assert (
        extract_caption_from_ytdlp_info(
            {"title": "Sunset vibes #travel", "description": "Sunset vibes #travel"}
        )
        == "Sunset vibes #travel"
    )

    # Description starts with title (common on TikTok/Instagram/X) -> return full description once
    assert (
        extract_caption_from_ytdlp_info(
            {
                "title": "Check out this view",
                "description": "Check out this view\nShot on 35mm film #photography",
            }
        )
        == "Check out this view\nShot on 35mm film #photography"
    )

    # Distinct title and description (e.g. YouTube) -> combine cleanly
    assert (
        extract_caption_from_ytdlp_info(
            {"title": "How It Works", "description": "Full breakdown in the comments."}
        )
        == "How It Works\n\nFull breakdown in the comments."
    )

    # Empty / whitespace-only -> None
    assert extract_caption_from_ytdlp_info({"title": "   ", "description": ""}) is None
    assert extract_caption_from_ytdlp_info(None) is None


def test_extract_caption_from_gallery_metadata_priority_and_json_ignored(tmp_path: Path) -> None:
    # Priority order: description > content > caption > title
    d1 = tmp_path / "case1"
    d1.mkdir()
    (d1 / "01.jpg").write_bytes(b"img")
    (d1 / "info.json").write_text(
        '{"title": "T", "caption": "Cap", "content": "Cont", "description": "Desc text"}',
        encoding="utf-8",
    )
    assert extract_caption_from_gallery_metadata(d1) == "Desc text"
    assert len(collect_media_items(d1)) == 1  # info.json is ignored as media

    d2 = tmp_path / "case2"
    d2.mkdir()
    (d2 / "info.json").write_text(
        '{"description": "", "content": "Tweet body", "caption": "Cap", "title": "T"}',
        encoding="utf-8",
    )
    assert extract_caption_from_gallery_metadata(d2) == "Tweet body"

    d3 = tmp_path / "case3"
    d3.mkdir()
    (d3 / "01.jpg.json").write_text('{"caption": "IG caption", "title": "T"}', encoding="utf-8")
    assert extract_caption_from_gallery_metadata(d3) == "IG caption"

    d4 = tmp_path / "case4"
    d4.mkdir()
    (d4 / "broken.json").write_text("{not valid json", encoding="utf-8")
    (d4 / "info.json").write_text('{"title": "Pin Title"}', encoding="utf-8")
    assert extract_caption_from_gallery_metadata(d4) == "Pin Title"


@pytest.mark.asyncio
async def test_sqlite_caption_storage_and_48h_pruning(tmp_path: Path) -> None:
    clock = FakeClock(datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc))
    db_path = tmp_path / "captions.db"

    async with Database(db_path, now_fn=clock) as db:
        cid1 = await db.save_caption("First post caption #cool")
        assert len(cid1) == 8
        assert len(f"caption:{cid1}".encode("utf-8")) <= 64
        assert await db.get_caption(cid1) == "First post caption #cool"

        # Still available at 47 hours
        clock.advance(hours=47)
        assert await db.get_caption(cid1) == "First post caption #cool"

        # Advance past 48 hours and save a new caption -> old row is pruned automatically
        clock.advance(hours=2)
        cid2 = await db.save_caption("Fresh caption")
        assert await db.get_caption(cid2) == "Fresh caption"
        assert await db.get_caption(cid1) is None

        # Verify the old row was physically deleted from SQLite
        async with aiosqlite.connect(db_path) as conn:
            async with conn.execute("SELECT id FROM captions") as cursor:
                rows = await cursor.fetchall()
        assert [row[0] for row in rows] == [cid2]


@pytest.mark.asyncio
async def test_caption_button_attachment_and_callback_delivery(tmp_path: Path) -> None:
    clock = FakeClock(datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc))
    db_path = tmp_path / "caption_callback.db"

    # Single-item send attaches reply_markup directly and returns True
    photo_path = tmp_path / "pic.jpg"
    photo_path.write_bytes(b"img")
    single_msg = AsyncMock()
    single_msg.answer_photo = AsyncMock()
    kb = build_caption_keyboard("abcd1234")
    attached = await send_download_result(
        single_msg,
        DownloadResult(
            items=(MediaItem(file_path=photo_path, kind="photo", filesize_bytes=1024),),
            platform="instagram",
            caption="Nice shot!",
            source="gallery-dl",
        ),
        "Downloaded via @testbot",
        reply_markup=kb,
    )
    assert attached is True
    assert single_msg.answer_photo.await_args.kwargs["reply_markup"] == kb

    # Verify chunking for captions exceeding 4,096 chars
    long_text = ("Line of text with <tags> & emojis.\n") * 200
    text_chunks = split_telegram_text(long_text, max_length=4096)
    assert len(text_chunks) >= 2
    assert all(len(c) <= 4096 for c in text_chunks)

    async with Database(db_path, now_fn=clock) as db:
        cid = await db.save_caption(long_text)

        # Valid callback delivers caption (parse_mode=None), chunks it, and removes button
        cb = AsyncMock()
        cb.data = f"caption:{cid}"
        cb.answer = AsyncMock()
        cb.message = AsyncMock()
        cb.message.edit_reply_markup = AsyncMock()
        cb.message.reply = AsyncMock()
        cb.message.answer = AsyncMock()

        await deliver_caption_callback(cb, db)
        cb.answer.assert_awaited_once_with()
        cb.message.edit_reply_markup.assert_awaited_once_with(reply_markup=None)
        cb.message.reply.assert_awaited_once()
        assert cb.message.reply.await_args.kwargs["parse_mode"] is None
        assert cb.message.reply.await_args.args[0].startswith("📝 Post Caption:\n\n")
        assert cb.message.answer.await_count >= 1

        # Expired / missing callback shows alert and clears stale button
        cb_expired = AsyncMock()
        cb_expired.data = "caption:deadbeef"
        cb_expired.answer = AsyncMock()
        cb_expired.message = AsyncMock()
        cb_expired.message.edit_reply_markup = AsyncMock()
        cb_expired.message.reply = AsyncMock()

        await deliver_caption_callback(cb_expired, db)
        cb_expired.answer.assert_awaited_once_with(
            "Caption expired. Re-send the link to fetch it again.",
            show_alert=True,
        )
        cb_expired.message.edit_reply_markup.assert_awaited_once_with(reply_markup=None)
        cb_expired.message.reply.assert_not_awaited()


def test_audio_pro_only_config_parsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_env = tmp_path / ".empty.env"
    empty_env.write_text("", encoding="utf-8")
    monkeypatch.setenv("BOT_TOKEN", "123456:TEST_TOKEN")

    monkeypatch.delenv("AUDIO_PRO_ONLY", raising=False)
    assert load_settings(dotenv_path=empty_env).audio_pro_only is False

    for truthy in ("true", "TRUE", "1", "yes", "on"):
        monkeypatch.setenv("AUDIO_PRO_ONLY", truthy)
        assert load_settings(dotenv_path=empty_env).audio_pro_only is True

    for falsy in ("false", "FALSE", "0", "no", "off"):
        monkeypatch.setenv("AUDIO_PRO_ONLY", falsy)
        assert load_settings(dotenv_path=empty_env).audio_pro_only is False

    monkeypatch.setenv("AUDIO_PRO_ONLY", "maybe")
    with pytest.raises(ValueError, match="AUDIO_PRO_ONLY"):
        load_settings(dotenv_path=empty_env)


@pytest.mark.asyncio
async def test_sqlite_audio_requests_storage_and_48h_pruning(tmp_path: Path) -> None:
    clock = FakeClock(datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc))
    db_path = tmp_path / "audio_requests.db"

    async with Database(db_path, now_fn=clock) as db:
        req1 = await db.save_audio_request("https://youtu.be/dQw4w9WgXcQ")
        assert len(req1) == 8
        assert len(f"audio:{req1}".encode("utf-8")) <= 64
        assert await db.get_audio_request(req1) == "https://youtu.be/dQw4w9WgXcQ"

        # Still valid at 47 hours
        clock.advance(hours=47)
        assert await db.get_audio_request(req1) == "https://youtu.be/dQw4w9WgXcQ"

        # After 48+ hours, saving a new request prunes the old row
        clock.advance(hours=2)
        req2 = await db.save_audio_request("https://www.tiktok.com/@creator/video/123")
        assert await db.get_audio_request(req2) == "https://www.tiktok.com/@creator/video/123"
        assert await db.get_audio_request(req1) is None

        async with aiosqlite.connect(db_path) as conn:
            async with conn.execute("SELECT id FROM audio_requests") as cursor:
                rows = await cursor.fetchall()
        assert [row[0] for row in rows] == [req2]


@pytest.mark.asyncio
async def test_download_audio_metadata_size_check_and_native_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert (
        build_audio_format_selector(49)
        == "bestaudio[filesize<49M]/bestaudio/best[filesize<49M]"
    )

    seen_temp_dirs: list[Path] = []
    calls: list[str | None] = []

    def fake_attempt_mp3(
        validated: downloader.ValidatedURL,
        target_dir: Path,
        max_file_size_mb: int,
        *,
        ffmpeg_location: str | None,
    ) -> tuple[dict[str, object], Path]:
        seen_temp_dirs.append(target_dir.parent)
        calls.append(ffmpeg_location)
        target_dir.mkdir(parents=True, exist_ok=True)
        mp3_path = target_dir / "track.mp3"
        mp3_path.write_bytes(b"mp3-bytes" * 100)
        return (
            {"title": "Midnight Drive", "uploader": "SynthArtist", "duration": 185},
            mp3_path,
        )

    monkeypatch.setattr(downloader, "resolve_ffmpeg_location", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(downloader, "_run_ytdlp_audio_attempt", fake_attempt_mp3)

    async with download_audio("https://youtu.be/dQw4w9WgXcQ") as audio:
        assert audio.file_path.suffix == ".mp3"
        assert audio.title == "Midnight Drive"
        assert audio.performer == "SynthArtist"
        assert audio.duration == 185
        assert audio.filesize_bytes == 900
        assert audio.file_path.exists()

    assert calls == ["/usr/bin/ffmpeg"]
    assert not seen_temp_dirs[0].exists()  # Guaranteed temp dir cleanup

    # Test fallback to native .m4a when ffmpeg postprocessing fails
    fallback_calls: list[str | None] = []

    def fake_attempt_with_fallback(
        validated: downloader.ValidatedURL,
        target_dir: Path,
        max_file_size_mb: int,
        *,
        ffmpeg_location: str | None,
    ) -> tuple[dict[str, object], Path]:
        fallback_calls.append(ffmpeg_location)
        if ffmpeg_location is not None:
            raise RuntimeError("ERROR: Postprocessing: ffmpeg exited with code 1")
        target_dir.mkdir(parents=True, exist_ok=True)
        m4a_path = target_dir / "track.m4a"
        m4a_path.write_bytes(b"m4a-data")
        return ({"title": "Fallback Song", "uploader": "Creator", "duration": 42}, m4a_path)

    monkeypatch.setattr(downloader, "_run_ytdlp_audio_attempt", fake_attempt_with_fallback)
    async with download_audio("https://youtu.be/dQw4w9WgXcQ") as native_audio:
        assert native_audio.file_path.suffix == ".m4a"
        assert native_audio.title == "Fallback Song"
        assert native_audio.performer == "Creator"
    assert fallback_calls == ["/usr/bin/ffmpeg", None]

    # Test > MAX_FILE_SIZE_MB rejection
    def fake_attempt_oversized(
        validated: downloader.ValidatedURL,
        target_dir: Path,
        max_file_size_mb: int,
        *,
        ffmpeg_location: str | None,
    ) -> tuple[dict[str, object], Path]:
        target_dir.mkdir(parents=True, exist_ok=True)
        big_mp3 = target_dir / "huge.mp3"
        big_mp3.write_bytes(b"\x00" * (2 * 1024 * 1024))
        return ({"title": "Huge Track", "uploader": "DJ", "duration": 999}, big_mp3)

    monkeypatch.setattr(downloader, "_run_ytdlp_audio_attempt", fake_attempt_oversized)
    with pytest.raises(FileTooLargeError, match="1 MB"):
        async with download_audio("https://youtu.be/dQw4w9WgXcQ", max_file_size_mb=1):
            pass


@pytest.mark.asyncio
async def test_audio_callback_pro_gating_quota_and_delivery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = FakeClock(datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc))
    db_path = tmp_path / "audio_callback.db"

    # Verify combined action keyboard preserves audio button when caption button is clicked
    combined_kb = build_post_action_keyboard(caption_id="aaaa1111", audio_id="bbbb2222")
    assert combined_kb is not None
    assert len(combined_kb.inline_keyboard) == 2

    mp3_file = tmp_path / "sample.mp3"
    mp3_file.write_bytes(b"mp3-content")

    @asynccontextmanager
    async def fake_download_audio(url: str, *, max_file_size_mb: int = 49):
        yield DownloadedAudio(
            file_path=mp3_file,
            filesize_bytes=len(b"mp3-content"),
            platform="youtube",
            title="Test Song",
            performer="Test Uploader",
            duration=123,
        )

    monkeypatch.setattr("bot.download_audio", fake_download_audio)

    async with Database(db_path, now_fn=clock) as db:
        req_id = await db.save_audio_request("https://youtu.be/dQw4w9WgXcQ")

        # 1. Expired request ID shows alert
        cb_expired = AsyncMock()
        cb_expired.data = "audio:deadbeef"
        cb_expired.answer = AsyncMock()
        cb_expired.message = AsyncMock()
        cb_expired.message.reply_markup = None
        cb_expired.message.edit_reply_markup = AsyncMock()
        settings_open = Settings(bot_token="tok", free_daily_limit=2, audio_pro_only=False)
        await deliver_audio_callback(cb_expired, db, settings_open, "testbot")
        cb_expired.answer.assert_awaited_once_with(
            "Audio link expired. Re-send the URL to extract audio.",
            show_alert=True,
        )

        # 2. AUDIO_PRO_ONLY=True blocks free user with /upgrade prompt
        settings_pro_only = Settings(
            bot_token="tok",
            free_daily_limit=2,
            audio_pro_only=True,
            admin_ids=frozenset({999}),
        )
        cb_free_blocked = AsyncMock()
        cb_free_blocked.data = f"audio:{req_id}"
        cb_free_blocked.from_user = SimpleNamespace(id=501, username="freeuser")
        cb_free_blocked.answer = AsyncMock()
        cb_free_blocked.message = AsyncMock()
        cb_free_blocked.message.answer = AsyncMock()
        cb_free_blocked.message.answer_audio = AsyncMock()

        await deliver_audio_callback(cb_free_blocked, db, settings_pro_only, "testbot")
        cb_free_blocked.message.answer.assert_awaited_once()
        assert "/upgrade" in cb_free_blocked.message.answer.await_args.args[0]
        cb_free_blocked.message.answer_audio.assert_not_awaited()

        # 3. Free user succeeds when AUDIO_PRO_ONLY=False -> sends answer_audio & increments quota
        status_msg = AsyncMock()
        status_msg.delete = AsyncMock()
        cb_ok = AsyncMock()
        cb_ok.data = f"audio:{req_id}"
        cb_ok.from_user = SimpleNamespace(id=501, username="freeuser")
        cb_ok.answer = AsyncMock()
        cb_ok.message = AsyncMock()
        cb_ok.message.answer = AsyncMock(return_value=status_msg)
        cb_ok.message.answer_audio = AsyncMock()

        await deliver_audio_callback(cb_ok, db, settings_open, "testbot")
        cb_ok.message.answer_audio.assert_awaited_once()
        audio_kwargs = cb_ok.message.answer_audio.await_args.kwargs
        assert audio_kwargs["title"] == "Test Song"
        assert audio_kwargs["performer"] == "Test Uploader"
        assert audio_kwargs["duration"] == 123
        assert audio_kwargs["caption"] == "Downloaded via @testbot"
        status_msg.delete.assert_awaited_once()

        user_after = await db.get_or_create_user(user_id=501)
        assert user_after.downloads_today == 1
        assert user_after.total_downloads == 1

        # 4. Admin succeeds even when AUDIO_PRO_ONLY=True
        cb_admin = AsyncMock()
        cb_admin.data = f"audio:{req_id}"
        cb_admin.from_user = SimpleNamespace(id=999, username="adminuser")
        cb_admin.answer = AsyncMock()
        cb_admin.message = AsyncMock()
        cb_admin.message.answer = AsyncMock(return_value=AsyncMock())
        cb_admin.message.answer_audio = AsyncMock()

        await deliver_audio_callback(cb_admin, db, settings_pro_only, "testbot")
        cb_admin.message.answer_audio.assert_awaited_once()


def test_adsgram_block_id_strips_bot_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_env = tmp_path / ".empty.env"
    empty_env.write_text("", encoding="utf-8")
    monkeypatch.setenv("BOT_TOKEN", "123456:TEST_TOKEN")
    monkeypatch.setenv("ADSGRAM_TOKEN", "pub_secret_token")

    monkeypatch.setenv("ADSGRAM_BLOCK_ID", "bot-12345")
    settings = load_settings(dotenv_path=empty_env)
    assert settings.adsgram_block_id == "12345"
    assert settings.adsgram_enabled is True

    monkeypatch.setenv("ADSGRAM_BLOCK_ID", "  BOT-98765  ")
    assert load_settings(dotenv_path=empty_env).adsgram_block_id == "98765"

    monkeypatch.setenv("ADSGRAM_BLOCK_ID", "54321")
    assert load_settings(dotenv_path=empty_env).adsgram_block_id == "54321"

    monkeypatch.setenv("ADSGRAM_BLOCK_ID", "bot-abc")
    with pytest.raises(ValueError, match="ADSGRAM_BLOCK_ID"):
        load_settings(dotenv_path=empty_env)


@pytest.mark.asyncio
async def test_ad_claims_daily_cap_and_utc_midnight_reset(tmp_path: Path) -> None:
    clock = FakeClock(datetime(2026, 6, 1, 23, 50, 0, tzinfo=timezone.utc))
    db_path = tmp_path / "ad_claims.db"

    async with Database(db_path, now_fn=clock) as db:
        ok1, rem1 = await db.record_ad_claim(
            user_id=701, reward_downloads=3, max_claims_per_day=2, username="dana"
        )
        assert (ok1, rem1) == (True, 1)

        ok2, rem2 = await db.record_ad_claim(
            user_id=701, reward_downloads=3, max_claims_per_day=2, username="dana"
        )
        assert (ok2, rem2) == (True, 0)

        # Third claim on same UTC day must be blocked
        ok3, rem3 = await db.record_ad_claim(
            user_id=701, reward_downloads=3, max_claims_per_day=2, username="dana"
        )
        assert (ok3, rem3) == (False, 0)

        user_before = await db.get_or_create_user(user_id=701)
        assert user_before.ad_claims_today == 2
        assert user_before.bonus_downloads == 6

        # Roll over past 00:00 UTC -> ad_claims_today resets to 0 while bonus_downloads persists
        clock.advance(minutes=15)
        user_after_reset = await db.get_or_create_user(user_id=701)
        assert user_after_reset.ad_claims_today == 0
        assert user_after_reset.bonus_downloads == 6

        ok4, rem4 = await db.record_ad_claim(
            user_id=701, reward_downloads=3, max_claims_per_day=2, username="dana"
        )
        assert (ok4, rem4) == (True, 1)
        assert (await db.get_or_create_user(user_id=701)).bonus_downloads == 9


@pytest.mark.asyncio
async def test_adsgram_response_parsing_and_graceful_error_handling() -> None:
    # Full valid payload with image and reward button
    parsed = parse_adsgram_response(
        {
            "text_html": "<b>Try App X</b> — fast &amp; free!",
            "click_url": "https://adsgram.ai/click/abc",
            "button_name": "Open App",
            "image_url": "https://cdn.adsgram.ai/banner.jpg",
            "button_reward_name": "Claim Reward",
            "reward_url": "https://adsgram.ai/reward/abc",
        }
    )
    assert parsed == AdsGramAd(
        text_html="<b>Try App X</b> — fast &amp; free!",
        click_url="https://adsgram.ai/click/abc",
        button_name="Open App",
        image_url="https://cdn.adsgram.ai/banner.jpg",
        button_reward_name="Claim Reward",
        reward_url="https://adsgram.ai/reward/abc",
    )

    # Empty / malformed / missing required fields return None
    assert parse_adsgram_response({}) is None
    assert parse_adsgram_response(None) is None
    assert parse_adsgram_response({"text_html": "Only text"}) is None

    # Mocked aiohttp session: 200 OK with valid JSON
    class FakeResponse:
        def __init__(self, status: int, body: str) -> None:
            self.status = status
            self._body = body

        async def __aenter__(self) -> FakeResponse:
            return self

        async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
            return None

        async def text(self) -> str:
            return self._body

    class FakeSession:
        def __init__(self, response: FakeResponse | None = None, exc: Exception | None = None) -> None:
            self._response = response
            self._exc = exc
            self.last_params: dict[str, str] | None = None

        def get(self, url: str, *, params: dict[str, str], timeout: object) -> FakeResponse:
            self.last_params = params
            if self._exc is not None:
                raise self._exc
            assert self._response is not None
            return self._response

    ok_session = FakeSession(
        FakeResponse(
            200,
            '{"text_html": "<b>Deal</b>", "click_url": "https://example.com/ad", "button_name": "Go"}',
        )
    )
    ad = await fetch_adsgram_ad(
        user_id=123,
        block_id="9999",
        token="tok",
        language="en-US",
        session=ok_session,  # type: ignore[arg-type]
    )
    assert ad is not None
    assert ad.text_html == "<b>Deal</b>"
    assert ok_session.last_params == {
        "tgid": "123",
        "blockid": "9999",
        "language": "en",
        "token": "tok",
    }

    # Empty / no-fill 204 or 200 "{}" returns None gracefully
    assert (
        await fetch_adsgram_ad(
            user_id=123,
            block_id="9999",
            token="tok",
            session=FakeSession(FakeResponse(204, "")),  # type: ignore[arg-type]
        )
        is None
    )
    assert (
        await fetch_adsgram_ad(
            user_id=123,
            block_id="9999",
            token="tok",
            session=FakeSession(FakeResponse(200, "{}")),  # type: ignore[arg-type]
        )
        is None
    )

    # HTTP 500 or timeout returns None gracefully without raising
    assert (
        await fetch_adsgram_ad(
            user_id=123,
            block_id="9999",
            token="tok",
            session=FakeSession(FakeResponse(500, "Internal Server Error")),  # type: ignore[arg-type]
        )
        is None
    )
    assert (
        await fetch_adsgram_ad(
            user_id=123,
            block_id="9999",
            token="tok",
            session=FakeSession(exc=asyncio.TimeoutError()),  # type: ignore[arg-type]
        )
        is None
    )


@pytest.mark.asyncio
async def test_deliver_ad_reward_compliance_and_no_fill_handling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = FakeClock(datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc))
    db_path = tmp_path / "ad_flow.db"

    settings_disabled = Settings(bot_token="tok", adsgram_block_id="", adsgram_token="")
    settings_enabled = Settings(
        bot_token="tok",
        adsgram_block_id="12345",
        adsgram_token="secret",
        ad_reward_downloads=3,
        ad_max_claims_per_day=1,
    )

    async with Database(db_path, now_fn=clock) as db:
        # 1. Unconfigured AdsGram informs user politely
        msg_disabled = AsyncMock()
        msg_disabled.answer = AsyncMock()
        await deliver_ad_reward(
            msg_disabled,
            user_id=801,
            username="eve",
            language_code="en",
            db=db,
            settings=settings_disabled,
        )
        assert "temporarily unavailable" in msg_disabled.answer.await_args.args[0].lower()

        # 2. No-fill does not consume a daily claim
        monkeypatch.setattr("bot.fetch_adsgram_ad", AsyncMock(return_value=None))
        msg_nofill = AsyncMock()
        msg_nofill.answer = AsyncMock()
        await deliver_ad_reward(
            msg_nofill,
            user_id=801,
            username="eve",
            language_code="en",
            db=db,
            settings=settings_enabled,
        )
        assert "no sponsored offers" in msg_nofill.answer.await_args.args[0].lower()
        assert (await db.get_or_create_user(user_id=801)).ad_claims_today == 0

        # 3. Filled photo ad uses parse_mode=HTML & protect_content=True and credits bonus downloads
        sample_ad = AdsGramAd(
            text_html="<b>Sponsored Offer</b>",
            click_url="https://adsgram.ai/c/1",
            button_name="Visit",
            image_url="https://cdn.adsgram.ai/img.jpg",
            button_reward_name="Bonus",
            reward_url="https://adsgram.ai/r/1",
        )
        kb = build_adsgram_keyboard(sample_ad)
        assert len(kb.inline_keyboard) == 2

        monkeypatch.setattr("bot.fetch_adsgram_ad", AsyncMock(return_value=sample_ad))
        msg_ok = AsyncMock()
        msg_ok.answer_photo = AsyncMock()
        msg_ok.answer = AsyncMock()

        await deliver_ad_reward(
            msg_ok,
            user_id=801,
            username="eve",
            language_code="en",
            db=db,
            settings=settings_enabled,
        )
        msg_ok.answer_photo.assert_awaited_once()
        photo_kwargs = msg_ok.answer_photo.await_args.kwargs
        assert photo_kwargs["parse_mode"] == ParseMode.HTML
        assert photo_kwargs["protect_content"] is True
        assert photo_kwargs["caption"] == "<b>Sponsored Offer</b>"

        updated = await db.get_or_create_user(user_id=801)
        assert updated.ad_claims_today == 1
        assert updated.bonus_downloads == 3

        # 4. Daily cap reached on second attempt (does not call AdsGram again)
        fetch_spy = AsyncMock(return_value=sample_ad)
        monkeypatch.setattr("bot.fetch_adsgram_ad", fetch_spy)
        msg_capped = AsyncMock()
        msg_capped.answer = AsyncMock()
        await deliver_ad_reward(
            msg_capped,
            user_id=801,
            username="eve",
            language_code="en",
            db=db,
            settings=settings_enabled,
        )
        fetch_spy.assert_not_awaited()
        assert "reached today's limit" in msg_capped.answer.await_args.args[0].lower()


@pytest.mark.asyncio
async def test_ad_every_n_downloads_parsing_and_trigger_logic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_env = tmp_path / ".empty.env"
    empty_env.write_text("", encoding="utf-8")
    monkeypatch.setenv("BOT_TOKEN", "123456:TEST_TOKEN")

    # Config parsing: default 1, 0 disables, positive ints accepted, negative/invalid rejected
    monkeypatch.delenv("AD_EVERY_N_DOWNLOADS", raising=False)
    assert load_settings(dotenv_path=empty_env).ad_every_n_downloads == 1

    monkeypatch.setenv("AD_EVERY_N_DOWNLOADS", "0")
    assert load_settings(dotenv_path=empty_env).ad_every_n_downloads == 0

    monkeypatch.setenv("AD_EVERY_N_DOWNLOADS", "2")
    assert load_settings(dotenv_path=empty_env).ad_every_n_downloads == 2

    monkeypatch.setenv("AD_EVERY_N_DOWNLOADS", "-1")
    with pytest.raises(ValueError, match="AD_EVERY_N_DOWNLOADS"):
        load_settings(dotenv_path=empty_env)

    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

    def make_user(*, total_downloads: int, is_pro: bool = False) -> UserRecord:
        return UserRecord(
            user_id=555,
            username="tester",
            is_pro=is_pro,
            pro_until=(now + timedelta(days=30)) if is_pro else None,
            downloads_today=total_downloads,
            last_reset_date="2026-06-01",
            created_at=now,
            total_downloads=total_downloads,
        )

    every_2 = Settings(
        bot_token="tok",
        adsgram_block_id="12345",
        adsgram_token="secret",
        ad_every_n_downloads=2,
    )
    disabled_interval = Settings(
        bot_token="tok",
        adsgram_block_id="12345",
        adsgram_token="secret",
        ad_every_n_downloads=0,
    )

    # Free user triggers only on matching intervals (2, 4, ...)
    assert should_show_post_download_ad(
        user_record=make_user(total_downloads=1), is_admin_user=False, settings=every_2
    ) is False
    assert should_show_post_download_ad(
        user_record=make_user(total_downloads=2), is_admin_user=False, settings=every_2
    ) is True
    assert should_show_post_download_ad(
        user_record=make_user(total_downloads=3), is_admin_user=False, settings=every_2
    ) is False
    assert should_show_post_download_ad(
        user_record=make_user(total_downloads=4), is_admin_user=False, settings=every_2
    ) is True

    # Disabled when AD_EVERY_N_DOWNLOADS=0
    assert should_show_post_download_ad(
        user_record=make_user(total_downloads=2), is_admin_user=False, settings=disabled_interval
    ) is False

    # Never triggers for Pro or Admin users
    assert should_show_post_download_ad(
        user_record=make_user(total_downloads=2, is_pro=True), is_admin_user=False, settings=every_2
    ) is False
    assert should_show_post_download_ad(
        user_record=make_user(total_downloads=2, is_pro=False), is_admin_user=True, settings=every_2
    ) is False

    # End-to-end delivery sends compliant HTML + protect_content=True for Free user
    sample_ad = AdsGramAd(
        text_html="<b>Sponsored</b>",
        click_url="https://adsgram.ai/click/9",
        button_name="Open",
    )
    fetch_mock = AsyncMock(return_value=sample_ad)
    monkeypatch.setattr("bot.fetch_adsgram_ad", fetch_mock)

    msg = AsyncMock()
    msg.answer = AsyncMock()
    sent = await maybe_send_post_download_ad(
        msg,
        user_record=make_user(total_downloads=2),
        is_admin_user=False,
        language_code="en",
        settings=every_2,
    )
    assert sent is True
    msg.answer.assert_awaited_once()
    assert msg.answer.await_args.kwargs["parse_mode"] == ParseMode.HTML
    assert msg.answer.await_args.kwargs["protect_content"] is True

    # Pro user does not even invoke AdsGram API
    fetch_mock.reset_mock()
    msg_pro = AsyncMock()
    msg_pro.answer = AsyncMock()
    sent_pro = await maybe_send_post_download_ad(
        msg_pro,
        user_record=make_user(total_downloads=2, is_pro=True),
        is_admin_user=False,
        language_code="en",
        settings=every_2,
    )
    assert sent_pro is False
    fetch_mock.assert_not_awaited()
    msg_pro.answer.assert_not_awaited()

    # Errors / failures fail silently without raising
    monkeypatch.setattr("bot.fetch_adsgram_ad", AsyncMock(side_effect=RuntimeError("boom")))
    msg_err = AsyncMock()
    assert (
        await maybe_send_post_download_ad(
            msg_err,
            user_record=make_user(total_downloads=2),
            is_admin_user=False,
            language_code="en",
            settings=every_2,
        )
        is False
    )


@pytest.mark.asyncio
async def test_limit_reached_choice_screen_and_all_three_button_callbacks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = FakeClock(datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc))
    db_path = tmp_path / "limit_choice.db"

    settings = Settings(
        bot_token="123456:TEST_TOKEN",
        free_daily_limit=3,
        referral_bonus_downloads=3,
        ad_reward_downloads=2,
        ad_max_claims_per_day=3,
        pro_price_stars=100,
        adsgram_block_id="12345",
        adsgram_token="secret_tok",
    )

    # 1. Verify redesigned choice message & 3-option keyboard
    prompt = format_limit_reached_message(settings)
    assert "⚠️ <b>Daily Limit Reached!</b>" in prompt
    assert "used your 3 free daily downloads" in prompt
    assert "1️⃣" in prompt and "+3 downloads" in prompt
    assert "2️⃣" in prompt and "+2 downloads (max 3/day)" in prompt
    assert "3️⃣" in prompt and "Go Pro" in prompt

    kb = build_limit_reached_keyboard(
        referral_bonus=settings.referral_bonus_downloads,
        ad_reward=settings.ad_reward_downloads,
    )
    assert [row[0].text for row in kb.inline_keyboard] == [
        "👥 Invite a Friend (+3 Downloads)",
        "📺 View Quick Ad (+2 Downloads)",
        "💎 Go Pro / Upgrade (Unlimited)",
    ]
    assert [row[0].callback_data for row in kb.inline_keyboard] == [
        "invite_friends",
        "watch_ad",
        "upgrade_pro_pay",
    ]

    async with Database(db_path, now_fn=clock) as db:
        # 2. Clicking "Invite a Friend" sends referral link + quick-share button + stats
        cb_invite = AsyncMock()
        cb_invite.data = CALLBACK_INVITE_FRIENDS
        cb_invite.from_user = SimpleNamespace(id=601, username="alice")
        cb_invite.answer = AsyncMock()
        cb_invite.message = AsyncMock()
        cb_invite.message.answer = AsyncMock()

        await deliver_invite_callback(cb_invite, db, settings, "testbot")
        cb_invite.answer.assert_awaited_once()
        cb_invite.message.answer.assert_awaited_once()
        invite_text = cb_invite.message.answer.await_args.args[0]
        invite_markup = cb_invite.message.answer.await_args.kwargs["reply_markup"]
        assert "https://t.me/testbot?start=ref_601" in invite_text
        assert "Friends invited: <b>0</b>" in invite_text
        assert invite_markup.inline_keyboard[0][0].url.startswith("https://t.me/share/url?")

        # 3. Clicking "View Quick Ad" prompts user, sends compliant AdsGram ad, awards +2 downloads
        sample_ad = AdsGramAd(
            text_html="<b>Sponsored App</b>",
            click_url="https://adsgram.ai/click/42",
            button_name="Try Now",
        )
        monkeypatch.setattr("bot.fetch_adsgram_ad", AsyncMock(return_value=sample_ad))

        cb_ad = AsyncMock()
        cb_ad.data = CALLBACK_WATCH_AD
        cb_ad.from_user = SimpleNamespace(id=601, username="alice", language_code="en")
        cb_ad.answer = AsyncMock()
        cb_ad.message = AsyncMock()
        cb_ad.message.answer = AsyncMock()

        await deliver_watch_ad_callback(cb_ad, db, settings)
        cb_ad.answer.assert_awaited_once()
        assert "+2 downloads" in cb_ad.answer.await_args.args[0]
        # First answer call is the AdsGram ad (HTML + protect_content=True), second is reward confirmation
        assert cb_ad.message.answer.await_count == 2
        ad_call = cb_ad.message.answer.await_args_list[0]
        assert ad_call.kwargs["parse_mode"] == ParseMode.HTML
        assert ad_call.kwargs["protect_content"] is True
        reward_call = cb_ad.message.answer.await_args_list[1]
        assert "+2 bonus downloads unlocked" in reward_call.args[0]

        user_after_ad = await db.get_or_create_user(user_id=601)
        assert user_after_ad.bonus_downloads == 2
        assert user_after_ad.ad_claims_today == 1

        # 4. Clicking "Go Pro / Upgrade" triggers Telegram Stars (XTR) invoice checkout
        bot_mock = AsyncMock()
        bot_mock.send_invoice = AsyncMock()
        cb_pro = AsyncMock()
        cb_pro.data = CALLBACK_UPGRADE_PRO_PAY
        cb_pro.from_user = SimpleNamespace(id=601, username="alice")
        cb_pro.answer = AsyncMock()
        cb_pro.message = AsyncMock()
        cb_pro.message.chat = SimpleNamespace(id=601)
        cb_pro.message.answer = AsyncMock()

        await deliver_upgrade_callback(cb_pro, bot_mock, settings)
        cb_pro.answer.assert_awaited_once()
        bot_mock.send_invoice.assert_awaited_once()
        invoice_kwargs = bot_mock.send_invoice.await_args.kwargs
        assert invoice_kwargs["currency"] == "XTR"
        assert invoice_kwargs["provider_token"] == ""
        assert invoice_kwargs["prices"][0].amount == 100

