"""Async yt-dlp wrapper with domain validation and per-request temp cleanup."""

from __future__ import annotations

import asyncio
import re
import shutil
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yt_dlp

URL_REGEX = re.compile(r"https?://[^\s<>()\[\]{}\"']+", re.IGNORECASE)
PINTEREST_HOST_REGEX = re.compile(
    r"^(?:[a-z0-9-]+\.)*pinterest\.(?:com|co\.[a-z]{2}|com\.[a-z]{2}|[a-z]{2})$"
)

PLATFORM_DOMAINS: dict[str, tuple[str, ...]] = {
    "tiktok": ("tiktok.com",),
    "instagram": ("instagram.com", "instagr.am"),
    "x": ("x.com", "twitter.com"),
    "pinterest": ("pin.it", "pinterest.com"),
    "youtube": ("youtube.com", "youtu.be"),
}

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp"})
VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".m4v", ".webm", ".mkv"})
PARTIAL_SUFFIXES = frozenset({".part", ".ytdl", ".temp", ".tmp"})


class DownloadError(Exception):
    """Base error for user-facing media download failures."""


class UnsupportedURLError(DownloadError):
    """Raised when a URL is malformed or not from a supported platform."""


class PrivateContentError(DownloadError):
    """Raised when media is private, removed, or requires authentication."""


class DRMProtectedError(DownloadError):
    """Raised when media is protected by DRM."""


class FileTooLargeError(DownloadError):
    """Raised when downloaded media exceeds the Telegram size limit."""


class MediaDownloadError(DownloadError):
    """Raised for general download or network failures."""


@dataclass(frozen=True, slots=True)
class ValidatedURL:
    """Normalized URL verified against supported media platforms."""

    url: str
    platform: str
    host: str


@dataclass(frozen=True, slots=True)
class DownloadedMedia:
    """Metadata and local file path for a downloaded media item."""

    file_path: Path
    title: str
    platform: str
    filesize_bytes: int
    width: int | None = None
    height: int | None = None
    duration: int | None = None

    @property
    def is_image(self) -> bool:
        return self.file_path.suffix.lower() in IMAGE_EXTENSIONS

    @property
    def is_video(self) -> bool:
        return self.file_path.suffix.lower() in VIDEO_EXTENSIONS


def _match_platform(host: str) -> str | None:
    """Return canonical platform name if host belongs to an allowlisted domain."""
    normalized = host.strip().lower().rstrip(".")
    if not normalized:
        return None

    for platform, domains in PLATFORM_DOMAINS.items():
        for domain in domains:
            if normalized == domain or normalized.endswith(f".{domain}"):
                return platform

    if PINTEREST_HOST_REGEX.match(normalized):
        return "pinterest"

    return None


def validate_url(url: str) -> ValidatedURL:
    """Validate that a URL is an HTTP(S) link on a supported platform."""
    cleaned = url.strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        raise UnsupportedURLError("Please provide a valid link from a supported platform.")

    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise UnsupportedURLError("Only http:// and https:// links are supported.")

    if parsed.username or parsed.password:
        raise UnsupportedURLError("Links containing credentials are not supported.")

    host = (parsed.hostname or "").lower().rstrip(".")
    platform = _match_platform(host)
    if platform is None:
        raise UnsupportedURLError(
            "Unsupported link. Supported platforms: TikTok, Instagram, X (Twitter), Pinterest, and YouTube."
        )

    if parsed.path in {"", "/"} and not parsed.query:
        raise UnsupportedURLError(
            "Please send a direct link to a video or post rather than a homepage."
        )

    return ValidatedURL(url=cleaned, platform=platform, host=host)


def extract_urls(text: str) -> list[str]:
    """Extract all HTTP(S) URLs from a message string."""
    if not text:
        return []
    matches = URL_REGEX.findall(text)
    cleaned: list[str] = []
    for raw in matches:
        trimmed = raw.rstrip(".,!?;:)>]'\"")
        if trimmed:
            cleaned.append(trimmed)
    return cleaned


def extract_supported_url(text: str) -> ValidatedURL | None:
    """Return the first supported platform URL found in text, or None."""
    for candidate in extract_urls(text):
        try:
            return validate_url(candidate)
        except UnsupportedURLError:
            continue
    return None


def build_format_selector(max_file_size_mb: int) -> str:
    """Build the yt-dlp format selector honoring Telegram's size constraint."""
    video_stream_mb = max(1, max_file_size_mb - 9)
    return (
        f"best[ext=mp4][filesize<{max_file_size_mb}M]/"
        f"bestvideo[ext=mp4][filesize<{video_stream_mb}M]+bestaudio[ext=m4a]/"
        "best"
    )


def _classify_ytdlp_error(exc: Exception, max_file_size_mb: int) -> DownloadError:
    """Map raw yt-dlp exceptions to clean user-facing errors."""
    msg = str(exc).lower()

    if any(token in msg for token in ("drm", "widevine", "fairplay", "protected by drm")):
        return DRMProtectedError("This media is DRM-protected and cannot be downloaded.")

    if any(
        token in msg
        for token in (
            "file is larger than max-filesize",
            "larger than max-filesize",
            "max_filesize",
            "filesize",
        )
    ):
        return FileTooLargeError(
            f"This file is larger than the {max_file_size_mb} MB limit for Telegram bots."
        )

    if any(
        token in msg
        for token in (
            "private",
            "login required",
            "sign in",
            "log in",
            "cookies",
            "authentication",
            "members-only",
            "subscribers only",
            "age-restricted",
            "confirm your age",
            "not available",
            "unavailable",
            "http error 401",
            "http error 403",
        )
    ):
        return PrivateContentError(
            "This content is private, age-restricted, or unavailable to public downloads."
        )

    if "unsupported url" in msg:
        return UnsupportedURLError("This link is not supported for media download.")

    return MediaDownloadError(
        "Could not download media from this link right now. Please check the URL and try again."
    )


def _locate_downloaded_file(
    temp_dir: Path,
    info: dict[str, Any] | None,
    ydl: yt_dlp.YoutubeDL,
) -> Path | None:
    """Find the final media file produced by yt-dlp inside temp_dir."""
    if isinstance(info, dict):
        requested = info.get("requested_downloads")
        if isinstance(requested, list):
            for entry in requested:
                if isinstance(entry, dict) and entry.get("filepath"):
                    candidate = Path(str(entry["filepath"]))
                    if candidate.is_file():
                        return candidate

        try:
            prepared = Path(ydl.prepare_filename(info))
            if prepared.is_file():
                return prepared
            mp4_candidate = prepared.with_suffix(".mp4")
            if mp4_candidate.is_file():
                return mp4_candidate
        except Exception:
            pass

    files = [
        path
        for path in temp_dir.iterdir()
        if path.is_file() and path.suffix.lower() not in PARTIAL_SUFFIXES
    ]
    if not files:
        return None
    return max(files, key=lambda p: p.stat().st_size)


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _download_sync(
    validated: ValidatedURL,
    temp_dir: Path,
    max_file_size_mb: int,
) -> DownloadedMedia:
    """Synchronous yt-dlp download intended to run inside asyncio.to_thread."""
    max_bytes = max_file_size_mb * 1024 * 1024
    ydl_opts: dict[str, Any] = {
        "format": build_format_selector(max_file_size_mb),
        "outtmpl": str(temp_dir / "%(id).80s.%(ext)s"),
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "restrictfilenames": True,
        "socket_timeout": 30,
        "retries": 2,
        "max_filesize": max_bytes,
        "geo_bypass": True,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(validated.url, download=True)
            if isinstance(info, dict) and "entries" in info:
                entries = [entry for entry in info["entries"] if entry]
                info = entries[0] if entries else None

            file_path = _locate_downloaded_file(temp_dir, info, ydl)
    except yt_dlp.utils.DownloadError as exc:
        raise _classify_ytdlp_error(exc, max_file_size_mb) from exc
    except Exception as exc:
        raise _classify_ytdlp_error(exc, max_file_size_mb) from exc

    if file_path is None or not file_path.is_file():
        raise FileTooLargeError(
            f"No downloadable media under {max_file_size_mb} MB was found for this link."
        )

    size_bytes = file_path.stat().st_size
    if size_bytes == 0:
        raise MediaDownloadError("Downloaded file was empty. Please try another link.")
    if size_bytes > max_bytes:
        raise FileTooLargeError(
            f"This video is {size_bytes / (1024 * 1024):.1f} MB, which exceeds the "
            f"{max_file_size_mb} MB Telegram limit."
        )

    title = ""
    width = None
    height = None
    duration = None
    if isinstance(info, dict):
        title = str(info.get("title") or "").strip()
        width = _int_or_none(info.get("width"))
        height = _int_or_none(info.get("height"))
        duration = _int_or_none(info.get("duration"))

    return DownloadedMedia(
        file_path=file_path,
        title=title,
        platform=validated.platform,
        filesize_bytes=size_bytes,
        width=width,
        height=height,
        duration=duration,
    )


@asynccontextmanager
async def download_media(
    url: str,
    *,
    max_file_size_mb: int = 49,
) -> AsyncIterator[DownloadedMedia]:
    """Download media into an isolated temp directory and guarantee cleanup."""
    validated = validate_url(url)
    temp_dir = Path(tempfile.mkdtemp(prefix="tgdl_"))
    try:
        media = await asyncio.to_thread(_download_sync, validated, temp_dir, max_file_size_mb)
        yield media
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
