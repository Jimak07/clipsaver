"""Async SQLite persistence layer for user quotas and Pro subscriptions."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import aiosqlite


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


@dataclass(frozen=True, slots=True)
class QuotaStatus:
    """Computed daily quota status for a user."""

    user: UserRecord
    free_daily_limit: int
    remaining_today: int | None
    can_download: bool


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
    """Async SQLite repository tracking daily usage and Pro subscriptions."""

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

    async def init(self) -> None:
        """Open the SQLite connection and ensure schema exists."""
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
            """
            SELECT user_id, username, is_pro, pro_until, downloads_today, last_reset_date, created_at
            FROM users
            WHERE user_id = ?
            """,
            (user_id,),
        ) as cursor:
            row = await cursor.fetchone()

        if row is None:
            await conn.execute(
                """
                INSERT INTO users (
                    user_id, username, is_pro, pro_until, downloads_today, last_reset_date, created_at
                )
                VALUES (?, ?, 0, NULL, 0, ?, ?)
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
            )

        stored_username: str | None = row["username"]
        is_pro = bool(row["is_pro"])
        pro_until = _parse_iso_datetime(row["pro_until"])
        downloads_today = int(row["downloads_today"])
        last_reset_date = str(row["last_reset_date"])
        created_at = _parse_iso_datetime(row["created_at"]) or now

        changed = False

        if username is not None and username != stored_username:
            stored_username = username
            changed = True

        if last_reset_date != today:
            downloads_today = 0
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
                    last_reset_date = ?
                WHERE user_id = ?
                """,
                (
                    stored_username,
                    int(is_pro),
                    pro_until.isoformat() if pro_until is not None else None,
                    downloads_today,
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
        )

    async def get_or_create_user(
        self,
        user_id: int,
        username: str | None = None,
    ) -> UserRecord:
        """Return an up-to-date UserRecord, creating the user if needed."""
        async with self._lock:
            return await self._sync_user_locked(user_id=user_id, username=username)

    async def get_quota_status(
        self,
        user_id: int,
        free_daily_limit: int,
        username: str | None = None,
    ) -> QuotaStatus:
        """Check whether the user can download and how many downloads remain today."""
        user = await self.get_or_create_user(user_id=user_id, username=username)
        if user.is_pro:
            return QuotaStatus(
                user=user,
                free_daily_limit=free_daily_limit,
                remaining_today=None,
                can_download=True,
            )

        remaining = max(0, free_daily_limit - user.downloads_today)
        return QuotaStatus(
            user=user,
            free_daily_limit=free_daily_limit,
            remaining_today=remaining,
            can_download=remaining > 0,
        )

    async def increment_downloads(
        self,
        user_id: int,
        username: str | None = None,
    ) -> UserRecord:
        """Increment today's download counter after ensuring UTC date reset."""
        async with self._lock:
            user = await self._sync_user_locked(user_id=user_id, username=username)
            new_count = user.downloads_today + 1
            conn = self._require_conn()
            await conn.execute(
                """
                UPDATE users
                SET downloads_today = ?
                WHERE user_id = ?
                """,
                (new_count, user_id),
            )
            await conn.commit()
            return UserRecord(
                user_id=user.user_id,
                username=user.username,
                is_pro=user.is_pro,
                pro_until=user.pro_until,
                downloads_today=new_count,
                last_reset_date=user.last_reset_date,
                created_at=user.created_at,
            )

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
            )
