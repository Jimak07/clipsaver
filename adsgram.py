"""Async client for the AdsGram Direct Bot Ads API."""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any

import aiohttp

logger = logging.getLogger(__name__)

ADSGRAM_API_URL = "https://api.adsgram.ai/advbot"
ADSGRAM_TIMEOUT_SECONDS = 10.0


@dataclass(frozen=True, slots=True)
class AdsGramAd:
    """Parsed sponsored ad payload returned by AdsGram."""

    text_html: str
    click_url: str
    button_name: str
    image_url: str | None = None
    button_reward_name: str | None = None
    reward_url: str | None = None


def _clean_str(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip()


def _clean_http_url(value: Any) -> str | None:
    url = _clean_str(value)
    if not url:
        return None
    lower = url.lower()
    if lower.startswith(("http://", "https://")):
        return url
    return None


def _normalize_language(language: str | None) -> str:
    raw = _clean_str(language).lower()
    if not raw:
        return "en"
    primary = raw.split("-", 1)[0].split("_", 1)[0]
    return primary if primary.isalpha() and 2 <= len(primary) <= 3 else "en"


def parse_adsgram_response(payload: Any) -> AdsGramAd | None:
    """Validate and parse an AdsGram JSON response, returning None on empty/no-fill."""
    if not isinstance(payload, dict) or not payload:
        return None

    text_html = _clean_str(payload.get("text_html"))
    click_url = _clean_http_url(payload.get("click_url"))
    button_name = _clean_str(payload.get("button_name"))

    if not text_html or not click_url or not button_name:
        return None

    image_url = _clean_http_url(payload.get("image_url"))
    button_reward_name = _clean_str(payload.get("button_reward_name")) or None
    reward_url = _clean_http_url(payload.get("reward_url"))

    if not button_reward_name or not reward_url:
        button_reward_name = None
        reward_url = None

    return AdsGramAd(
        text_html=text_html,
        click_url=click_url,
        button_name=button_name,
        image_url=image_url,
        button_reward_name=button_reward_name,
        reward_url=reward_url,
    )


async def fetch_adsgram_ad(
    *,
    user_id: int,
    block_id: str,
    token: str,
    language: str | None = "en",
    timeout_seconds: float = ADSGRAM_TIMEOUT_SECONDS,
    session: aiohttp.ClientSession | None = None,
) -> AdsGramAd | None:
    """Fetch a sponsored ad from AdsGram Direct Bot API, returning None on any error/no-fill."""
    if not block_id or not token:
        return None

    params = {
        "tgid": str(user_id),
        "blockid": block_id,
        "language": _normalize_language(language),
        "token": token,
    }
    timeout = aiohttp.ClientTimeout(total=timeout_seconds)

    owns_session = session is None
    client_session = session or aiohttp.ClientSession(timeout=timeout)

    try:
        async with client_session.get(
            ADSGRAM_API_URL,
            params=params,
            timeout=timeout,
        ) as response:
            if response.status != 200:
                logger.info(
                    "AdsGram returned non-200 status=%s for user=%s",
                    response.status,
                    user_id,
                )
                return None

            raw_text = await response.text()
            if not raw_text or not raw_text.strip():
                return None

            try:
                payload = json.loads(raw_text)
            except json.JSONDecodeError as exc:
                logger.warning("AdsGram returned invalid JSON: %s", exc)
                return None

            return parse_adsgram_response(payload)
    except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
        logger.warning("AdsGram request failed for user=%s: %s", user_id, exc)
        return None
    except Exception:
        logger.exception("Unexpected error fetching AdsGram ad for user=%s", user_id)
        return None
    finally:
        if owns_session:
            await client_session.close()
