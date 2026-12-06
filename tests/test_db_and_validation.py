"""Unit tests for URL validation, config loading, and SQLite quota reset logic."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import aiosqlite
import pytest

from bot import (
    build_invite_content,
    build_limit_reached_keyboard,
    format_quota_line,
    is_admin,
    parse_referral_payload,
)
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
        "REFERRAL_BONUS_DOWNLOADS",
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

    limit_kb = build_limit_reached_keyboard(referral_bonus=3)
    button_texts = [row[0].text for row in limit_kb.inline_keyboard]
    assert "Upgrade to Pro (Telegram Stars)" in button_texts
    assert "Invite Friends (+3 Downloads)" in button_texts
    assert "Watch Ad for +3 Downloads (Coming Soon)" in button_texts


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

