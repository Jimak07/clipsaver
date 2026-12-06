"""Async yt-dlp + gallery-dl media downloader with strict container guardrails."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import sys
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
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

MAX_MEDIA_ITEMS = 35
DEFAULT_MAX_TOTAL_DOWNLOAD_MB = 150
TELEGRAM_MEDIA_GROUP_LIMIT = 10
TELEGRAM_MEDIA_GROUP_MAX_BYTES = 45 * 1024 * 1024
MAX_TELEGRAM_PHOTO_BYTES = 10 * 1024 * 1024
GALLERY_DL_TIMEOUT_SECONDS = 45

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp"})
VIDEO_EXTENSIONS = frozenset({".mp4", ".mov"})
ALLOWED_MEDIA_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
YTDLP_EXTRA_VIDEO_EXTENSIONS = frozenset({".m4v", ".webm", ".mkv"})
PARTIAL_SUFFIXES = frozenset({".part", ".ytdl", ".temp", ".tmp"})

MediaKind = Literal["photo", "video"]
DownloadSource = Literal["yt-dlp", "gallery-dl"]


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
    """Raised for general download, timeout, or network failures."""


@dataclass(frozen=True, slots=True)
class ValidatedURL:
    """Normalized URL verified against supported media platforms."""

    url: str
    platform: str
    host: str


@dataclass(frozen=True, slots=True)
class MediaItem:
    """Single downloaded photo or video item ready for Telegram delivery."""

    file_path: Path
    kind: MediaKind
    filesize_bytes: int
    width: int | None = None
    height: int | None = None
    duration: int | None = None

    @property
    def is_photo(self) -> bool:
        return self.kind == "photo"

    @property
    def is_video(self) -> bool:
        return self.kind == "video"


@dataclass(frozen=True, slots=True)
class DownloadResult:
    """Structured multi-item download outcome from yt-dlp or gallery-dl."""

    items: tuple[MediaItem, ...]
    platform: str
    title: str = ""
    caption: str | None = None
    source: DownloadSource = "yt-dlp"

    @property
    def total_size_bytes(self) -> int:
        return sum(item.filesize_bytes for item in self.items)


@dataclass(frozen=True, slots=True)
class DownloadedAudio:
    """Extracted audio track ready for Telegram's answer_audio endpoint."""

    file_path: Path
    filesize_bytes: int
    platform: str
    title: str | None = None
    performer: str | None = None
    duration: int | None = None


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
            "Please send a direct link to a video, image, or post rather than a homepage."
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


def build_audio_format_selector(max_file_size_mb: int) -> str:
    """Build the yt-dlp audio format selector honoring Telegram's size constraint."""
    return (
        f"bestaudio[filesize<{max_file_size_mb}M]/"
        f"bestaudio/best[filesize<{max_file_size_mb}M]"
    )


def resolve_ffmpeg_location() -> str | None:
    """Find ffmpeg on system PATH first, then fall back to imageio-ffmpeg."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    try:
        import imageio_ffmpeg

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None

    if bundled and Path(bundled).is_file():
        return bundled
    return None


def _is_gallery_first_url(validated: ValidatedURL) -> bool:
    """Detect URLs that are unambiguously photo slideshows or image posts."""
    path = urlparse(validated.url).path.lower()
    if validated.platform == "tiktok" and "/photo/" in path:
        return True
    if validated.platform == "youtube" and "/post/" in path:
        return True
    return False


def _classify_error_message(message: str, max_file_size_mb: int) -> DownloadError:
    """Map raw yt-dlp or gallery-dl error text to a clean user-facing error."""
    msg = message.lower()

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
            "401 unauthorized",
            "403 forbidden",
        )
    ):
        return PrivateContentError(
            "This content is private, age-restricted, or unavailable to public downloads."
        )

    if "unsupported url" in msg or "no suitable extractor" in msg:
        return UnsupportedURLError("This link is not supported for media download.")

    return MediaDownloadError(
        "Could not download media from this link right now. Please check the URL and try again."
    )


def _classify_ytdlp_error(exc: Exception, max_file_size_mb: int) -> DownloadError:
    """Map raw yt-dlp exceptions to clean user-facing errors."""
    return _classify_error_message(str(exc), max_file_size_mb)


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


def _locate_downloaded_audio_file(
    target_dir: Path,
    info: dict[str, Any] | None,
    ydl: yt_dlp.YoutubeDL,
) -> Path | None:
    """Find the extracted MP3 or native audio file produced by yt-dlp."""
    mp3_files = [
        path
        for path in sorted(target_dir.iterdir())
        if path.is_file() and path.suffix.lower() == ".mp3"
    ]
    if mp3_files:
        return max(mp3_files, key=lambda p: p.stat().st_size)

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
            mp3_candidate = prepared.with_suffix(".mp3")
            if mp3_candidate.is_file():
                return mp3_candidate
            if prepared.is_file():
                return prepared
        except Exception:
            pass

    excluded = PARTIAL_SUFFIXES | {".json"}
    files = [
        path
        for path in target_dir.iterdir()
        if path.is_file() and path.suffix.lower() not in excluded
    ]
    if not files:
        return None
    return max(files, key=lambda p: p.stat().st_size)


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _clean_caption_text(value: Any) -> str:
    """Normalize line endings and trim whitespace for an extracted metadata string."""
    if not isinstance(value, str):
        return ""
    return value.replace("\r\n", "\n").replace("\r", "\n").strip()


def extract_caption_from_ytdlp_info(info: dict[str, Any] | None) -> str | None:
    """Extract and deduplicate a post caption from a yt-dlp info dictionary."""
    if not isinstance(info, dict):
        return None

    description = _clean_caption_text(info.get("description"))
    title = _clean_caption_text(info.get("title"))

    if not description and not title:
        return None
    if not description:
        return title
    if not title:
        return description

    desc_lower = description.lower()
    title_lower = title.lower()
    if title_lower == desc_lower or desc_lower.startswith(title_lower) or title_lower in desc_lower:
        return description
    if title_lower.startswith(desc_lower) or desc_lower in title_lower:
        return title

    return f"{title}\n\n{description}"


def extract_caption_from_gallery_metadata(directory: Path) -> str | None:
    """Parse gallery-dl JSON metadata files in priority order: description, content, caption, title."""
    if not directory.exists():
        return None

    json_candidates: list[Path] = []
    info_json = directory / "info.json"
    if info_json.is_file():
        json_candidates.append(info_json)
    for path in sorted(directory.rglob("*.json")):
        if path.is_file() and path != info_json:
            json_candidates.append(path)

    for json_path in json_candidates:
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue

        if not isinstance(payload, dict):
            continue

        for key in ("description", "content", "caption", "title"):
            text = _clean_caption_text(payload.get(key))
            if text:
                return text

    return None


def collect_media_items(
    directory: Path,
    *,
    max_items: int = MAX_MEDIA_ITEMS,
    max_file_size_mb: int = 49,
    max_total_download_mb: int = DEFAULT_MAX_TOTAL_DOWNLOAD_MB,
) -> tuple[MediaItem, ...]:
    """Collect, filter, cap, and validate downloaded media files in a directory."""
    if max_items < 1:
        raise ValueError("max_items must be >= 1.")

    max_single_bytes = max_file_size_mb * 1024 * 1024
    max_total_bytes = max_total_download_mb * 1024 * 1024
    collected: list[MediaItem] = []
    skipped_oversized = False

    if not directory.exists():
        return ()

    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix not in ALLOWED_MEDIA_EXTENSIONS:
            continue

        size_bytes = path.stat().st_size
        if size_bytes <= 0:
            continue

        if size_bytes > max_single_bytes:
            skipped_oversized = True
            continue

        kind: MediaKind = "photo" if suffix in IMAGE_EXTENSIONS else "video"
        collected.append(
            MediaItem(
                file_path=path,
                kind=kind,
                filesize_bytes=size_bytes,
            )
        )
        if len(collected) >= max_items:
            break

    if not collected and skipped_oversized:
        raise FileTooLargeError(
            f"All media items exceed the {max_file_size_mb} MB per-file Telegram limit."
        )

    total_bytes = sum(item.filesize_bytes for item in collected)
    if total_bytes > max_total_bytes:
        raise FileTooLargeError(
            f"Downloaded media totals {total_bytes / (1024 * 1024):.1f} MB, which exceeds the "
            f"{max_total_download_mb} MB total download limit."
        )

    return tuple(collected)


def _download_with_ytdlp_sync(
    validated: ValidatedURL,
    target_dir: Path,
    max_file_size_mb: int,
) -> DownloadResult:
    """Synchronous yt-dlp download intended to run inside asyncio.to_thread."""
    target_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = max_file_size_mb * 1024 * 1024
    ydl_opts: dict[str, Any] = {
        "format": build_format_selector(max_file_size_mb),
        "outtmpl": str(target_dir / "%(id).80s.%(ext)s"),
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

            file_path = _locate_downloaded_file(target_dir, info, ydl)
    except yt_dlp.utils.DownloadError as exc:
        raise _classify_ytdlp_error(exc, max_file_size_mb) from exc
    except Exception as exc:
        raise _classify_ytdlp_error(exc, max_file_size_mb) from exc

    if file_path is None or not file_path.is_file():
        raise MediaDownloadError("No downloadable video was found for this link.")

    suffix = file_path.suffix.lower()
    if suffix not in (ALLOWED_MEDIA_EXTENSIONS | YTDLP_EXTRA_VIDEO_EXTENSIONS):
        raise MediaDownloadError("Downloaded media is in an unsupported format.")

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

    caption = extract_caption_from_ytdlp_info(info if isinstance(info, dict) else None)
    kind: MediaKind = "photo" if suffix in IMAGE_EXTENSIONS else "video"
    item = MediaItem(
        file_path=file_path,
        kind=kind,
        filesize_bytes=size_bytes,
        width=width,
        height=height,
        duration=duration,
    )
    return DownloadResult(
        items=(item,),
        platform=validated.platform,
        title=title,
        caption=caption,
        source="yt-dlp",
    )


async def _download_with_gallery_dl(
    validated: ValidatedURL,
    target_dir: Path,
    *,
    max_file_size_mb: int,
    max_items: int = MAX_MEDIA_ITEMS,
    max_total_download_mb: int = DEFAULT_MAX_TOTAL_DOWNLOAD_MB,
    timeout_seconds: int = GALLERY_DL_TIMEOUT_SECONDS,
) -> DownloadResult:
    """Run gallery-dl in an isolated subprocess with hard item, size, and time limits."""
    target_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "gallery_dl",
        "--quiet",
        "--write-info-json",
        "--range",
        f"1-{max_items}",
        "--filesize-max",
        f"{max_file_size_mb}M",
        "-D",
        str(target_dir),
        "--",
        validated.url,
    ]

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    try:
        _, stderr_bytes = await asyncio.wait_for(
            proc.communicate(),
            timeout=timeout_seconds,
        )
    except asyncio.TimeoutError as exc:
        with suppress(ProcessLookupError):
            proc.kill()
        with suppress(Exception):
            await proc.wait()
        raise MediaDownloadError(
            "Download timed out while fetching media. Please try a shorter post or try again."
        ) from exc

    items = collect_media_items(
        target_dir,
        max_items=max_items,
        max_file_size_mb=max_file_size_mb,
        max_total_download_mb=max_total_download_mb,
    )
    if items:
        caption = extract_caption_from_gallery_metadata(target_dir)
        return DownloadResult(
            items=items,
            platform=validated.platform,
            title="",
            caption=caption,
            source="gallery-dl",
        )

    stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
    if stderr_text:
        raise _classify_error_message(stderr_text, max_file_size_mb)

    raise MediaDownloadError(
        f"No downloadable images or videos under {max_file_size_mb} MB were found for this link."
    )


def _run_ytdlp_audio_attempt(
    validated: ValidatedURL,
    target_dir: Path,
    max_file_size_mb: int,
    *,
    ffmpeg_location: str | None,
) -> tuple[dict[str, Any] | None, Path | None]:
    """Run one yt-dlp audio extraction attempt (with or without FFmpeg MP3 conversion)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = max_file_size_mb * 1024 * 1024
    ydl_opts: dict[str, Any] = {
        "format": build_audio_format_selector(max_file_size_mb),
        "outtmpl": str(target_dir / "%(id).80s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "restrictfilenames": True,
        "socket_timeout": 30,
        "retries": 2,
        "max_filesize": max_bytes,
        "geo_bypass": True,
    }
    if ffmpeg_location:
        ydl_opts["ffmpeg_location"] = ffmpeg_location
        ydl_opts["postprocessors"] = [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ]

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(validated.url, download=True)
        if isinstance(info, dict) and "entries" in info:
            entries = [entry for entry in info["entries"] if entry]
            info = entries[0] if entries else None
        file_path = _locate_downloaded_audio_file(target_dir, info, ydl)
    return info if isinstance(info, dict) else None, file_path


def _is_ffmpeg_postprocess_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        token in msg
        for token in ("ffmpeg", "ffprobe", "postprocess", "audio conversion", "avconv")
    )


def _download_audio_sync(
    validated: ValidatedURL,
    temp_dir: Path,
    max_file_size_mb: int,
) -> DownloadedAudio:
    """Synchronous yt-dlp audio extraction intended to run inside asyncio.to_thread."""
    max_bytes = max_file_size_mb * 1024 * 1024
    ffmpeg_exe = resolve_ffmpeg_location()

    info: dict[str, Any] | None = None
    file_path: Path | None = None

    try:
        info, file_path = _run_ytdlp_audio_attempt(
            validated,
            temp_dir / "mp3" if ffmpeg_exe else temp_dir / "native",
            max_file_size_mb,
            ffmpeg_location=ffmpeg_exe,
        )
    except Exception as exc:
        if ffmpeg_exe and _is_ffmpeg_postprocess_error(exc):
            try:
                info, file_path = _run_ytdlp_audio_attempt(
                    validated,
                    temp_dir / "native",
                    max_file_size_mb,
                    ffmpeg_location=None,
                )
            except Exception as fallback_exc:
                raise _classify_ytdlp_error(fallback_exc, max_file_size_mb) from fallback_exc
        else:
            raise _classify_ytdlp_error(exc, max_file_size_mb) from exc

    if file_path is None or not file_path.is_file():
        raise MediaDownloadError(
            f"No downloadable audio under {max_file_size_mb} MB was found for this link."
        )

    size_bytes = file_path.stat().st_size
    if size_bytes == 0:
        raise MediaDownloadError("Extracted audio file was empty. Please try another link.")
    if size_bytes > max_bytes:
        raise FileTooLargeError(
            f"This audio file is {size_bytes / (1024 * 1024):.1f} MB, which exceeds the "
            f"{max_file_size_mb} MB Telegram limit."
        )

    title: str | None = None
    performer: str | None = None
    duration: int | None = None
    if isinstance(info, dict):
        title = _clean_caption_text(info.get("title")) or None
        performer = (
            _clean_caption_text(info.get("uploader"))
            or _clean_caption_text(info.get("artist"))
            or _clean_caption_text(info.get("creator"))
            or _clean_caption_text(info.get("channel"))
            or None
        )
        duration = _int_or_none(info.get("duration"))

    return DownloadedAudio(
        file_path=file_path,
        filesize_bytes=size_bytes,
        platform=validated.platform,
        title=title,
        performer=performer,
        duration=duration,
    )


@asynccontextmanager
async def download_audio(
    url: str,
    *,
    max_file_size_mb: int = 49,
) -> AsyncIterator[DownloadedAudio]:
    """Extract MP3 (or fallback native audio) into a per-request temp dir with guaranteed cleanup."""
    validated = validate_url(url)
    temp_dir = Path(tempfile.mkdtemp(prefix="tgdl_audio_"))
    try:
        audio = await asyncio.to_thread(_download_audio_sync, validated, temp_dir, max_file_size_mb)
        yield audio
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


@asynccontextmanager
async def download_media(
    url: str,
    *,
    max_file_size_mb: int = 49,
    max_items: int = MAX_MEDIA_ITEMS,
    max_total_download_mb: int = DEFAULT_MAX_TOTAL_DOWNLOAD_MB,
) -> AsyncIterator[DownloadResult]:
    """Download video/image/carousel media into an isolated temp dir with guaranteed cleanup."""
    validated = validate_url(url)
    temp_dir = Path(tempfile.mkdtemp(prefix="tgdl_"))
    try:
        if _is_gallery_first_url(validated):
            result = await _download_with_gallery_dl(
                validated,
                temp_dir / "gallery",
                max_file_size_mb=max_file_size_mb,
                max_items=max_items,
                max_total_download_mb=max_total_download_mb,
            )
            yield result
            return

        try:
            result = await asyncio.to_thread(
                _download_with_ytdlp_sync,
                validated,
                temp_dir / "ytdlp",
                max_file_size_mb,
            )
        except (DRMProtectedError, FileTooLargeError):
            raise
        except DownloadError as ytdlp_error:
            try:
                result = await _download_with_gallery_dl(
                    validated,
                    temp_dir / "gallery",
                    max_file_size_mb=max_file_size_mb,
                    max_items=max_items,
                    max_total_download_mb=max_total_download_mb,
                )
            except FileTooLargeError:
                raise
            except DownloadError as gallery_error:
                if isinstance(ytdlp_error, PrivateContentError):
                    raise ytdlp_error from gallery_error
                raise gallery_error from ytdlp_error

        yield result
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
