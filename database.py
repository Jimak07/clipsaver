"""Async SQLite persistence layer for user quotas, referrals, payments, and analytics."""

from __future__ import annotations

import asyncio
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import aiosqlite

CAPTION_TTL_HOURS = 48
CAPTION_ID_BYTES = 4  # 8 hex characters
AUDIO_REQUEST_TTL_HOURS = 48
AUDIO_REQUEST_ID_BYTES = 4  # 8 hex characters

_USERS_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("bonus_downloads", "INTEGER NOT NULL DEFAULT 0"),
    ("total_downloads", "INTEGER NOT NULL DEFAULT 0"),
    ("referred_by", "INTEGER"),
    ("referrals_count", "INTEGER NOT NULL DEFAULT 0"),
    ("ad_claims_today", "INTEGER NOT NULL DEFAULT 0"),
)

_USER_SELECT_COLUMNS = (
    "user_id, username, is_pro, pro_until, downloads_today, last_reset_date, "
    "created_at, bonus_downloads, total_downloads, referred_by, referrals_count, "
    "ad_claims_today"
)


@dataclass(frozen=True, slots=True)
class UserRecord:
    """Snapshot of a user row from SQLite."""

    user_id: int
    username: str | None
    is_pro: bool
    pro_until: datetime | None
    downloads_today: int
    last_reset_date: str
    created_at: datetime
    bonus_downloads: int = 0
    total_downloads: int = 0
    referred_by: int | None = None
    referrals_count: int = 0
    ad_claims_today: int = 0


@dataclass(frozen=True, slots=True)
class QuotaStatus:
    """Computed daily and bonus quota status for a user."""

    user: UserRecord
    free_daily_limit: int
    remaining_today: int | None
    can_download: bool


@dataclass(frozen=True, slots=True)
class ReferralResult:
    """Outcome of registering/fetching a user with an optional referral code."""

    user: UserRecord
    is_new_user: bool
    credited: bool
    referrer_id: int | None
    bonus_awarded: int


@dataclass(frozen=True, slots=True)
class AdminStats:
    """Aggregated bot usage and revenue analytics."""

    total_users: int
    new_users_today: int
    downloads_today: int
    total_downloads: int
    active_pro_users: int
    total_stars_earned: int


def _default_utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_iso_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    return _ensure_utc(datetime.fromisoformat(value))


class Database:
    """Async SQLite repository tracking daily usage, referrals, payments, and Pro status."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self._now_fn: Callable[[], datetime] = now_fn or _default_utc_now
        self._conn: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    async def __aenter__(self) -> Database:
        await self.init()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.close()

    def _utc_now(self) -> datetime:
        return _ensure_utc(self._now_fn())

    async def _migrate_users_table(self, conn: aiosqlite.Connection) -> None:
        """Safely add any missing columns to an existing users table."""
        async with conn.execute("PRAGMA table_info(users)") as cursor:
            rows = await cursor.fetchall()
        existing_columns = {str(row["name"]) for row in rows}

        for column_name, column_def in _USERS_MIGRATIONS:
            if column_name not in existing_columns:
                await conn.execute(
                    f"ALTER TABLE users ADD COLUMN {column_name} {column_def}"
                )

    async def init(self) -> None:
        """Open the SQLite connection, ensure tables exist, and run safe migrations."""
        async with self._lock:
            if self._conn is not None:
                return

            if self.db_path.parent != Path("."):
                self.db_path.parent.mkdir(parents=True, exist_ok=True)

            conn = await aiosqlite.connect(self.db_path)
            conn.row_factory = aiosqlite.Row
            await conn.execute("PRAGMA journal_mode=WAL;")
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id INTEGER PRIMARY KEY,
                    username TEXT,
                    is_pro INTEGER NOT NULL DEFAULT 0,
                    pro_until TEXT,
                    downloads_today INTEGER NOT NULL DEFAULT 0,
                    last_reset_date TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    bonus_downloads INTEGER NOT NULL DEFAULT 0,
                    total_downloads INTEGER NOT NULL DEFAULT 0,
                    referred_by INTEGER,
                    referrals_count INTEGER NOT NULL DEFAULT 0,
                    ad_claims_today INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            await self._migrate_users_table(conn)
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS payments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    stars_amount INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(user_id)
                )
                """
            )
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS captions (
                    id TEXT PRIMARY KEY,
                    text TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audio_requests (
                    id TEXT PRIMARY KEY,
                    url TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            await conn.commit()
            self._conn = conn

    async def close(self) -> None:
        """Close the active SQLite connection if open."""
        async with self._lock:
            if self._conn is not None:
                await self._conn.close()
                self._conn = None

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("Database is not initialized. Call 'await db.init()' first.")
        return self._conn

    async def _sync_user_locked(
        self,
        user_id: int,
        username: str | None = None,
    ) -> UserRecord:
        """Fetch or create a user, resetting daily usage on UTC date change."""
        conn = self._require_conn()
        now = self._utc_now()
        today = now.strftime("%Y-%m-%d")
        now_iso = now.isoformat()

        async with conn.execute(
            f"SELECT {_USER_SELECT_COLUMNS} FROM users WHERE user_id = ?",
            (user_id,),
        ) as cursor:
            row = await cursor.fetchone()

        if row is None:
            await conn.execute(
                """
                INSERT INTO users (
                    user_id, username, is_pro, pro_until, downloads_today,
                    last_reset_date, created_at, bonus_downloads, total_downloads,
                    referred_by, referrals_count, ad_claims_today
                )
                VALUES (?, ?, 0, NULL, 0, ?, ?, 0, 0, NULL, 0, 0)
                """,
                (user_id, username, today, now_iso),
            )
            await conn.commit()
            return UserRecord(
                user_id=user_id,
                username=username,
                is_pro=False,
                pro_until=None,
                downloads_today=0,
                last_reset_date=today,
                created_at=now,
                bonus_downloads=0,
                total_downloads=0,
                referred_by=None,
                referrals_count=0,
                ad_claims_today=0,
            )

        stored_username: str | None = row["username"]
        is_pro = bool(row["is_pro"])
        pro_until = _parse_iso_datetime(row["pro_until"])
        downloads_today = int(row["downloads_today"])
        last_reset_date = str(row["last_reset_date"])
        created_at = _parse_iso_datetime(row["created_at"]) or now
        bonus_downloads = int(row["bonus_downloads"] or 0)
        total_downloads = int(row["total_downloads"] or 0)
        referred_by = int(row["referred_by"]) if row["referred_by"] is not None else None
        referrals_count = int(row["referrals_count"] or 0)
        ad_claims_today = int(row["ad_claims_today"] or 0)

        changed = False

        if username is not None and username != stored_username:
            stored_username = username
            changed = True

        if last_reset_date != today:
            downloads_today = 0
            ad_claims_today = 0
            last_reset_date = today
            changed = True

        if is_pro and pro_until is not None and pro_until <= now:
            is_pro = False
            pro_until = None
            changed = True

        if changed:
            await conn.execute(
                """
                UPDATE users
                SET username = ?,
                    is_pro = ?,
                    pro_until = ?,
                    downloads_today = ?,
                    ad_claims_today = ?,
                    last_reset_date = ?
                WHERE user_id = ?
                """,
                (
                    stored_username,
                    int(is_pro),
                    pro_until.isoformat() if pro_until is not None else None,
                    downloads_today,
                    ad_claims_today,
                    last_reset_date,
                    user_id,
                ),
            )
            await conn.commit()

        return UserRecord(
            user_id=int(row["user_id"]),
            username=stored_username,
            is_pro=is_pro,
            pro_until=pro_until,
            downloads_today=downloads_today,
            last_reset_date=last_reset_date,
            created_at=created_at,
            bonus_downloads=bonus_downloads,
            total_downloads=total_downloads,
            referred_by=referred_by,
            referrals_count=referrals_count,
            ad_claims_today=ad_claims_today,
        )

    async def get_or_create_user(
        self,
        user_id: int,
        username: str | None = None,
    ) -> UserRecord:
        """Return an up-to-date UserRecord, creating the user if needed."""
        async with self._lock:
            return await self._sync_user_locked(user_id=user_id, username=username)

    async def register_user_with_referral(
        self,
        user_id: int,
        username: str | None = None,
        *,
        referrer_id: int | None = None,
        bonus_downloads: int = 3,
    ) -> ReferralResult:
        """Register a user and atomically credit a referral only if the user is brand new."""
        if bonus_downloads < 0:
            raise ValueError("bonus_downloads must be >= 0.")

        async with self._lock:
            conn = self._require_conn()
            async with conn.execute(
                "SELECT 1 FROM users WHERE user_id = ?",
                (user_id,),
            ) as cursor:
                exists = await cursor.fetchone() is not None

            if exists:
                existing_user = await self._sync_user_locked(user_id=user_id, username=username)
                return ReferralResult(
                    user=existing_user,
                    is_new_user=False,
                    credited=False,
                    referrer_id=None,
                    bonus_awarded=0,
                )

            valid_referrer_id: int | None = None
            if referrer_id is not None and referrer_id != user_id:
                async with conn.execute(
                    "SELECT user_id FROM users WHERE user_id = ?",
                    (referrer_id,),
                ) as cursor:
                    if await cursor.fetchone() is not None:
                        valid_referrer_id = referrer_id

            now = self._utc_now()
            today = now.strftime("%Y-%m-%d")
            now_iso = now.isoformat()

            await conn.execute(
                """
                INSERT INTO users (
                    user_id, username, is_pro, pro_until, downloads_today,
                    last_reset_date, created_at, bonus_downloads, total_downloads,
                    referred_by, referrals_count
                )
                VALUES (?, ?, 0, NULL, 0, ?, ?, 0, 0, ?, 0)
                """,
                (user_id, username, today, now_iso, valid_referrer_id),
            )

            credited = False
            awarded = 0
            if valid_referrer_id is not None:
                await conn.execute(
                    """
                    UPDATE users
                    SET referrals_count = referrals_count + 1,
                        bonus_downloads = bonus_downloads + ?
                    WHERE user_id = ?
                    """,
                    (bonus_downloads, valid_referrer_id),
                )
                credited = True
                awarded = bonus_downloads

            await conn.commit()

            new_user = UserRecord(
                user_id=user_id,
                username=username,
                is_pro=False,
                pro_until=None,
                downloads_today=0,
                last_reset_date=today,
                created_at=now,
                bonus_downloads=0,
                total_downloads=0,
                referred_by=valid_referrer_id,
                referrals_count=0,
            )
            return ReferralResult(
                user=new_user,
                is_new_user=True,
                credited=credited,
                referrer_id=valid_referrer_id,
                bonus_awarded=awarded,
            )

    async def get_quota_status(
        self,
        user_id: int,
        free_daily_limit: int,
        username: str | None = None,
    ) -> QuotaStatus:
        """Check whether the user can download and how many daily/bonus downloads remain."""
        user = await self.get_or_create_user(user_id=user_id, username=username)
        if user.is_pro:
            return QuotaStatus(
                user=user,
                free_daily_limit=free_daily_limit,
                remaining_today=None,
                can_download=True,
            )

        remaining = max(0, free_daily_limit - user.downloads_today)
        can_download = remaining > 0 or user.bonus_downloads > 0
        return QuotaStatus(
            user=user,
            free_daily_limit=free_daily_limit,
            remaining_today=remaining,
            can_download=can_download,
        )

    async def increment_downloads(
        self,
        user_id: int,
        username: str | None = None,
        *,
        free_daily_limit: int | None = None,
        is_admin: bool = False,
    ) -> UserRecord:
        """Record a completed download, consuming bonus_downloads once free daily quota is spent."""
        async with self._lock:
            user = await self._sync_user_locked(user_id=user_id, username=username)
            new_downloads_today = user.downloads_today + 1
            new_total_downloads = user.total_downloads + 1
            new_bonus_downloads = user.bonus_downloads

            if (
                not is_admin
                and not user.is_pro
                and free_daily_limit is not None
                and user.downloads_today >= free_daily_limit
                and user.bonus_downloads > 0
            ):
                new_bonus_downloads = user.bonus_downloads - 1

            conn = self._require_conn()
            await conn.execute(
                """
                UPDATE users
                SET downloads_today = ?,
                    total_downloads = ?,
                    bonus_downloads = ?
                WHERE user_id = ?
                """,
                (new_downloads_today, new_total_downloads, new_bonus_downloads, user_id),
            )
            await conn.commit()
            return UserRecord(
                user_id=user.user_id,
                username=user.username,
                is_pro=user.is_pro,
                pro_until=user.pro_until,
                downloads_today=new_downloads_today,
                last_reset_date=user.last_reset_date,
                created_at=user.created_at,
                bonus_downloads=new_bonus_downloads,
                total_downloads=new_total_downloads,
                referred_by=user.referred_by,
                referrals_count=user.referrals_count,
                ad_claims_today=user.ad_claims_today,
            )

    async def record_ad_claim(
        self,
        user_id: int,
        reward_downloads: int,
        max_claims_per_day: int,
        username: str | None = None,
    ) -> tuple[bool, int]:
        """Credit bonus downloads for a sponsored ad view if daily cap isn't reached."""
        if reward_downloads < 1:
            raise ValueError("reward_downloads must be >= 1.")
        if max_claims_per_day < 1:
            raise ValueError("max_claims_per_day must be >= 1.")

        async with self._lock:
            user = await self._sync_user_locked(user_id=user_id, username=username)
            if user.ad_claims_today >= max_claims_per_day:
                return False, 0

            new_ad_claims = user.ad_claims_today + 1
            new_bonus = user.bonus_downloads + reward_downloads
            conn = self._require_conn()
            await conn.execute(
                """
                UPDATE users
                SET ad_claims_today = ?,
                    bonus_downloads = ?
                WHERE user_id = ?
                """,
                (new_ad_claims, new_bonus, user_id),
            )
            await conn.commit()
            remaining = max(0, max_claims_per_day - new_ad_claims)
            return True, remaining

    async def activate_pro(
        self,
        user_id: int,
        duration_days: int = 30,
        username: str | None = None,
    ) -> UserRecord:
        """Activate or extend a user's Pro subscription."""
        if duration_days < 1:
            raise ValueError("duration_days must be >= 1.")

        async with self._lock:
            user = await self._sync_user_locked(user_id=user_id, username=username)
            now = self._utc_now()
            base_time = (
                user.pro_until
                if user.is_pro and user.pro_until is not None and user.pro_until > now
                else now
            )
            new_pro_until = base_time + timedelta(days=duration_days)
            conn = self._require_conn()
            await conn.execute(
                """
                UPDATE users
                SET is_pro = 1,
                    pro_until = ?
                WHERE user_id = ?
                """,
                (new_pro_until.isoformat(), user_id),
            )
            await conn.commit()
            return UserRecord(
                user_id=user.user_id,
                username=user.username,
                is_pro=True,
                pro_until=new_pro_until,
                downloads_today=user.downloads_today,
                last_reset_date=user.last_reset_date,
                created_at=user.created_at,
                bonus_downloads=user.bonus_downloads,
                total_downloads=user.total_downloads,
                referred_by=user.referred_by,
                referrals_count=user.referrals_count,
                ad_claims_today=user.ad_claims_today,
            )

    async def record_payment(self, user_id: int, stars_amount: int) -> int:
        """Log a completed Telegram Stars payment and return its row ID."""
        if stars_amount < 0:
            raise ValueError("stars_amount must be >= 0.")

        async with self._lock:
            conn = self._require_conn()
            now_iso = self._utc_now().isoformat()
            cursor = await conn.execute(
                """
                INSERT INTO payments (user_id, stars_amount, created_at)
                VALUES (?, ?, ?)
                """,
                (user_id, stars_amount, now_iso),
            )
            await conn.commit()
            return int(cursor.lastrowid or 0)

    async def get_admin_stats(self) -> AdminStats:
        """Return aggregated user, download, Pro, and Telegram Stars analytics."""
        async with self._lock:
            conn = self._require_conn()
            now = self._utc_now()
            today = now.strftime("%Y-%m-%d")

            async with conn.execute(
                """
                SELECT
                    COUNT(*) AS total_users,
                    COALESCE(SUM(CASE WHEN substr(created_at, 1, 10) = ? THEN 1 ELSE 0 END), 0) AS new_users_today,
                    COALESCE(SUM(CASE WHEN last_reset_date = ? THEN downloads_today ELSE 0 END), 0) AS downloads_today,
                    COALESCE(SUM(total_downloads), 0) AS total_downloads
                FROM users
                """,
                (today, today),
            ) as cursor:
                user_row = await cursor.fetchone()

            async with conn.execute(
                "SELECT pro_until FROM users WHERE is_pro = 1"
            ) as cursor:
                pro_rows = await cursor.fetchall()

            active_pro_users = 0
            for pro_row in pro_rows:
                pro_until = _parse_iso_datetime(pro_row["pro_until"])
                if pro_until is None or pro_until > now:
                    active_pro_users += 1

            async with conn.execute(
                "SELECT COALESCE(SUM(stars_amount), 0) AS total_stars FROM payments"
            ) as cursor:
                payment_row = await cursor.fetchone()

            return AdminStats(
                total_users=int(user_row["total_users"] if user_row else 0),
                new_users_today=int(user_row["new_users_today"] if user_row else 0),
                downloads_today=int(user_row["downloads_today"] if user_row else 0),
                total_downloads=int(user_row["total_downloads"] if user_row else 0),
                active_pro_users=active_pro_users,
                total_stars_earned=int(payment_row["total_stars"] if payment_row else 0),
            )

    async def save_caption(
        self,
        text: str,
        *,
        ttl_hours: int = CAPTION_TTL_HOURS,
    ) -> str:
        """Store a post caption under an 8-char ID and prune entries older than ttl_hours."""
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Caption text cannot be empty.")

        async with self._lock:
            conn = self._require_conn()
            now = self._utc_now()
            cutoff_iso = (now - timedelta(hours=ttl_hours)).strftime("%Y-%m-%dT%H:%M:%S+00:00")
            now_iso = now.strftime("%Y-%m-%dT%H:%M:%S+00:00")

            await conn.execute(
                "DELETE FROM captions WHERE created_at <= ?",
                (cutoff_iso,),
            )

            caption_id = ""
            for _ in range(10):
                candidate = secrets.token_hex(CAPTION_ID_BYTES)
                try:
                    await conn.execute(
                        """
                        INSERT INTO captions (id, text, created_at)
                        VALUES (?, ?, ?)
                        """,
                        (candidate, cleaned, now_iso),
                    )
                    caption_id = candidate
                    break
                except aiosqlite.IntegrityError:
                    continue

            if not caption_id:
                raise RuntimeError("Failed to generate a unique caption ID.")

            await conn.commit()
            return caption_id

    async def get_caption(
        self,
        caption_id: str,
        *,
        ttl_hours: int = CAPTION_TTL_HOURS,
    ) -> str | None:
        """Retrieve an unexpired caption by ID, or None if missing/expired."""
        if not caption_id:
            return None

        async with self._lock:
            conn = self._require_conn()
            async with conn.execute(
                "SELECT text, created_at FROM captions WHERE id = ?",
                (caption_id,),
            ) as cursor:
                row = await cursor.fetchone()

            if row is None:
                return None

            created_at = _parse_iso_datetime(row["created_at"])
            cutoff = self._utc_now() - timedelta(hours=ttl_hours)
            if created_at is not None and created_at <= cutoff:
                await conn.execute("DELETE FROM captions WHERE id = ?", (caption_id,))
                await conn.commit()
                return None

            return str(row["text"])

    async def save_audio_request(
        self,
        url: str,
        *,
        ttl_hours: int = AUDIO_REQUEST_TTL_HOURS,
    ) -> str:
        """Store a source URL under an 8-char ID and prune entries older than ttl_hours."""
        cleaned = url.strip()
        if not cleaned:
            raise ValueError("Audio request URL cannot be empty.")

        async with self._lock:
            conn = self._require_conn()
            now = self._utc_now()
            cutoff_iso = (now - timedelta(hours=ttl_hours)).strftime("%Y-%m-%dT%H:%M:%S+00:00")
            now_iso = now.strftime("%Y-%m-%dT%H:%M:%S+00:00")

            await conn.execute(
                "DELETE FROM audio_requests WHERE created_at <= ?",
                (cutoff_iso,),
            )

            request_id = ""
            for _ in range(10):
                candidate = secrets.token_hex(AUDIO_REQUEST_ID_BYTES)
                try:
                    await conn.execute(
                        """
                        INSERT INTO audio_requests (id, url, created_at)
                        VALUES (?, ?, ?)
                        """,
                        (candidate, cleaned, now_iso),
                    )
                    request_id = candidate
                    break
                except aiosqlite.IntegrityError:
                    continue

            if not request_id:
                raise RuntimeError("Failed to generate a unique audio request ID.")

            await conn.commit()
            return request_id

    async def get_audio_request(
        self,
        request_id: str,
        *,
        ttl_hours: int = AUDIO_REQUEST_TTL_HOURS,
    ) -> str | None:
        """Retrieve an unexpired source URL by ID, or None if missing/expired."""
        if not request_id:
            return None

        async with self._lock:
            conn = self._require_conn()
            async with conn.execute(
                "SELECT url, created_at FROM audio_requests WHERE id = ?",
                (request_id,),
            ) as cursor:
                row = await cursor.fetchone()

            if row is None:
                return None

            created_at = _parse_iso_datetime(row["created_at"])
            cutoff = self._utc_now() - timedelta(hours=ttl_hours)
            if created_at is not None and created_at <= cutoff:
                await conn.execute("DELETE FROM audio_requests WHERE id = ?", (request_id,))
                await conn.commit()
                return None

            return str(row["url"])
