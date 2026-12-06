"""Main aiogram v3 entrypoint for the Telegram Video Downloader Bot."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from contextlib import suppress
from urllib.parse import quote

from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ChatType, ParseMode
from aiogram.exceptions import TelegramBadRequest, TelegramForbiddenError
from aiogram.filters import Command, CommandObject, CommandStart
from aiogram.types import (
    CallbackQuery,
    FSInputFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InputMediaPhoto,
    InputMediaVideo,
    LabeledPrice,
    Message,
    PreCheckoutQuery,
)

from adsgram import AdsGramAd, fetch_adsgram_ad
from config import Settings, load_settings
from database import AdminStats, Database, QuotaStatus, UserRecord
from downloader import (
    MAX_TELEGRAM_PHOTO_BYTES,
    TELEGRAM_MEDIA_GROUP_LIMIT,
    TELEGRAM_MEDIA_GROUP_MAX_BYTES,
    DownloadError,
    DownloadResult,
    MediaItem,
    download_audio,
    download_media,
    extract_supported_url,
    extract_urls,
)

logger = logging.getLogger(__name__)

CALLBACK_UPGRADE_PRO = "upgrade_pro"
CALLBACK_UPGRADE_PRO_PAY = "upgrade_pro_pay"
CALLBACK_INVITE_FRIENDS = "invite_friends"
CALLBACK_WATCH_AD = "watch_ad"
CALLBACK_CAPTION_PREFIX = "caption:"
CALLBACK_AUDIO_PREFIX = "audio:"
PRO_PAYLOAD_PREFIX = "pro_upgrade:"
REFERRAL_PREFIX = "ref_"
MEDIA_GROUP_CHUNK_DELAY_SECONDS = 0.5
TELEGRAM_MAX_MESSAGE_LENGTH = 4096


def parse_referral_payload(args: str | None) -> int | None:
    """Parse a `/start ref_<user_id>` deep-link payload into a positive user ID."""
    if not args:
        return None
    token = args.strip()
    if not token.startswith(REFERRAL_PREFIX):
        return None
    raw_id = token[len(REFERRAL_PREFIX) :]
    if not raw_id.isdigit():
        return None
    user_id = int(raw_id)
    return user_id if user_id > 0 else None


def format_limit_reached_message(settings: Settings) -> str:
    """Format the interactive choice screen shown when a Free user runs out of downloads."""
    return (
        "⚠️ <b>Daily Limit Reached!</b>\n"
        f"You’ve used your {settings.free_daily_limit} free daily downloads. "
        "Choose how you want to unlock more:\n\n"
        "💡 <b>Options:</b>\n"
        f"1️⃣ <b>Invite a friend</b> — They get free access, you get +{settings.referral_bonus_downloads} downloads instantly!\n"
        f"2️⃣ <b>View a sponsored ad</b> — Helps keep the bot free, you get +{settings.ad_reward_downloads} downloads "
        f"(max {settings.ad_max_claims_per_day}/day).\n"
        "3️⃣ <b>Go Pro</b> — No limits, no ads, extract full audio/captions anytime!"
    )


def build_limit_reached_keyboard(
    referral_bonus: int = 3,
    ad_reward: int = 2,
) -> InlineKeyboardMarkup:
    """Inline keyboard shown when a free user reaches their daily & bonus limit."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=f"👥 Invite a Friend (+{referral_bonus} Downloads)",
                    callback_data=CALLBACK_INVITE_FRIENDS,
                )
            ],
            [
                InlineKeyboardButton(
                    text=f"📺 View Quick Ad (+{ad_reward} Downloads)",
                    callback_data=CALLBACK_WATCH_AD,
                )
            ],
            [
                InlineKeyboardButton(
                    text="💎 Go Pro / Upgrade (Unlimited)",
                    callback_data=CALLBACK_UPGRADE_PRO_PAY,
                )
            ],
        ]
    )


def build_adsgram_keyboard(ad: AdsGramAd) -> InlineKeyboardMarkup:
    """Build the inline keyboard for an AdsGram Direct Bot sponsored ad."""
    rows: list[list[InlineKeyboardButton]] = [
        [InlineKeyboardButton(text=ad.button_name, url=ad.click_url)]
    ]
    if ad.button_reward_name and ad.reward_url:
        rows.append([InlineKeyboardButton(text=ad.button_reward_name, url=ad.reward_url)])
    return InlineKeyboardMarkup(inline_keyboard=rows)


async def _send_adsgram_ad(message: Message, ad: AdsGramAd) -> None:
    """Send an AdsGram ad with strict HTML + protect_content=True compliance."""
    ad_keyboard = build_adsgram_keyboard(ad)
    if ad.image_url:
        try:
            await message.answer_photo(
                photo=ad.image_url,
                caption=ad.text_html,
                parse_mode=ParseMode.HTML,
                reply_markup=ad_keyboard,
                protect_content=True,
            )
            return
        except TelegramBadRequest:
            pass

    await message.answer(
        ad.text_html,
        parse_mode=ParseMode.HTML,
        reply_markup=ad_keyboard,
        protect_content=True,
    )


def should_show_post_download_ad(
    *,
    user_record: UserRecord,
    is_admin_user: bool,
    settings: Settings,
) -> bool:
    """Return True if a Free user should receive an automatic post-download ad."""
    if is_admin_user or user_record.is_pro:
        return False
    if not settings.adsgram_enabled:
        return False
    if settings.ad_every_n_downloads <= 0:
        return False
    if user_record.total_downloads <= 0:
        return False
    return user_record.total_downloads % settings.ad_every_n_downloads == 0


async def maybe_send_post_download_ad(
    message: Message,
    *,
    user_record: UserRecord,
    is_admin_user: bool,
    language_code: str | None,
    settings: Settings,
) -> bool:
    """Send a non-intrusive AdsGram ad after a Free download; fail silently on no-fill/errors."""
    if not should_show_post_download_ad(
        user_record=user_record,
        is_admin_user=is_admin_user,
        settings=settings,
    ):
        return False

    try:
        ad = await fetch_adsgram_ad(
            user_id=user_record.user_id,
            block_id=settings.adsgram_block_id,
            token=settings.adsgram_token,
            language=language_code or "en",
        )
        if ad is None:
            return False
        await _send_adsgram_ad(message, ad)
        return True
    except Exception as exc:
        logger.debug("Silent failure sending post-download ad to user %s: %s", user_record.user_id, exc)
        return False


async def deliver_ad_reward(
    message: Message,
    *,
    user_id: int,
    username: str | None,
    language_code: str | None,
    db: Database,
    settings: Settings,
) -> None:
    """Fetch and display an AdsGram sponsored ad and credit bonus downloads."""
    if not settings.adsgram_enabled:
        await message.answer(
            "Sponsored rewards are temporarily unavailable. "
            "Use /invite to earn bonus downloads or /upgrade for unlimited Pro access!"
        )
        return

    user_record = await db.get_or_create_user(user_id=user_id, username=username)
    if user_record.ad_claims_today >= settings.ad_max_claims_per_day:
        await message.answer(
            f"You've reached today's limit of <b>{settings.ad_max_claims_per_day}</b> sponsored ad rewards.\n"
            "Come back tomorrow (00:00 UTC), invite friends with /invite, or /upgrade to Pro!"
        )
        return

    ad = await fetch_adsgram_ad(
        user_id=user_id,
        block_id=settings.adsgram_block_id,
        token=settings.adsgram_token,
        language=language_code or "en",
    )
    if ad is None:
        await message.answer(
            "No sponsored offers available right now. Try again later or invite friends with /invite!"
        )
        return

    await _send_adsgram_ad(message, ad)

    success, claims_remaining = await db.record_ad_claim(
        user_id=user_id,
        reward_downloads=settings.ad_reward_downloads,
        max_claims_per_day=settings.ad_max_claims_per_day,
        username=username,
    )
    if success:
        updated = await db.get_or_create_user(user_id=user_id, username=username)
        await message.answer(
            f"🎉 <b>+{settings.ad_reward_downloads} bonus downloads unlocked!</b>\n"
            f"Bonus downloads available: <b>{updated.bonus_downloads}</b>\n"
            f"Sponsored rewards remaining today: <b>{claims_remaining}/{settings.ad_max_claims_per_day}</b>"
        )


async def deliver_invite_callback(
    callback: CallbackQuery,
    db: Database,
    settings: Settings,
    bot_username: str,
) -> None:
    """Handle `invite_friends` clicks by sending the user's personalized referral & share card."""
    await callback.answer()
    if callback.from_user is None or callback.message is None:
        return
    user_record = await db.get_or_create_user(
        user_id=callback.from_user.id,
        username=callback.from_user.username,
    )
    text, keyboard = build_invite_content(
        user_id=user_record.user_id,
        bot_username=bot_username,
        referrals_count=user_record.referrals_count,
        bonus_downloads=user_record.bonus_downloads,
        referral_bonus=settings.referral_bonus_downloads,
    )
    await callback.message.answer(text, reply_markup=keyboard, disable_web_page_preview=True)


async def deliver_watch_ad_callback(
    callback: CallbackQuery,
    db: Database,
    settings: Settings,
) -> None:
    """Handle `watch_ad` clicks: prompt user for the ad & reward, then run AdsGram delivery."""
    if settings.adsgram_enabled:
        await callback.answer(
            f"📺 Check out the sponsored offer below for +{settings.ad_reward_downloads} downloads!"
        )
    else:
        await callback.answer()
    if callback.from_user is None or callback.message is None:
        return
    await deliver_ad_reward(
        callback.message,
        user_id=callback.from_user.id,
        username=callback.from_user.username,
        language_code=callback.from_user.language_code,
        db=db,
        settings=settings,
    )


async def deliver_upgrade_callback(
    callback: CallbackQuery,
    bot: Bot,
    settings: Settings,
) -> None:
    """Handle `upgrade_pro_pay` / `upgrade_pro` clicks by opening Telegram Stars checkout."""
    await callback.answer()
    if callback.from_user is None or callback.message is None:
        return
    if is_admin(callback.from_user.id, settings):
        await callback.message.answer(
            "You already have permanent <b>Pro (Admin)</b> access with unlimited downloads."
        )
        return
    try:
        await send_pro_invoice(
            bot=bot,
            chat_id=callback.message.chat.id,
            user_id=callback.from_user.id,
            settings=settings,
        )
    except Exception:
        logger.exception("Failed to send invoice via callback for user %s", callback.from_user.id)
        await callback.message.answer(
            "Could not create the Telegram Stars invoice right now. Try /upgrade in a private chat."
        )


def build_invite_content(
    *,
    user_id: int,
    bot_username: str,
    referrals_count: int,
    bonus_downloads: int,
    referral_bonus: int,
) -> tuple[str, InlineKeyboardMarkup | None]:
    """Build the `/invite` response text and Telegram share button."""
    if bot_username:
        ref_link = f"https://t.me/{bot_username}?start={REFERRAL_PREFIX}{user_id}"
        share_text = (
            "Download videos from TikTok, Instagram, X, Pinterest & YouTube right inside Telegram!"
        )
        share_url = (
            "https://t.me/share/url?"
            f"url={quote(ref_link, safe='')}&text={quote(share_text, safe='')}"
        )
        keyboard: InlineKeyboardMarkup | None = InlineKeyboardMarkup(
            inline_keyboard=[
                [InlineKeyboardButton(text="Share Invite Link", url=share_url)]
            ]
        )
        link_block = f"Your referral link:\n<code>{ref_link}</code>\n\n"
    else:
        keyboard = None
        link_block = ""

    text = (
        "<b>Invite Friends &amp; Earn Bonus Downloads</b>\n\n"
        f"Share your link below. For every new friend who starts the bot, you earn "
        f"<b>+{referral_bonus} bonus downloads</b> that never expire at midnight!\n\n"
        f"{link_block}"
        f"Friends invited: <b>{referrals_count}</b>\n"
        f"Available bonus downloads: <b>{bonus_downloads}</b>"
    )
    return text, keyboard


def format_admin_stats(stats: AdminStats) -> str:
    """Format aggregated analytics for the admin `/stats` command."""
    return (
        "<b>Bot Analytics (UTC)</b>\n\n"
        f"Total users: <b>{stats.total_users}</b>\n"
        f"New users today: <b>{stats.new_users_today}</b>\n"
        f"Downloads today: <b>{stats.downloads_today}</b>\n"
        f"Total downloads: <b>{stats.total_downloads}</b>\n"
        f"Active Pro users: <b>{stats.active_pro_users}</b>\n"
        f"Total Stars earned: <b>{stats.total_stars_earned} XTR</b>"
    )


def is_admin(user_id: int, settings: Settings) -> bool:
    """Return True if the user ID is configured as a bot admin."""
    return user_id in settings.admin_ids


def format_quota_line(quota: QuotaStatus, *, is_admin_user: bool = False) -> str:
    """Format a concise plan and remaining quota summary."""
    if is_admin_user:
        return "Plan: <b>Pro (Admin)</b> (permanent unlimited downloads)"

    if quota.user.is_pro:
        if quota.user.pro_until is not None:
            until_str = quota.user.pro_until.strftime("%Y-%m-%d %H:%M UTC")
            return f"Plan: <b>Pro</b> (unlimited until {until_str})"
        return "Plan: <b>Pro</b> (unlimited downloads)"

    remaining = quota.remaining_today or 0
    lines = [
        "Plan: <b>Free</b>",
        f"Downloads remaining today: <b>{remaining}/{quota.free_daily_limit}</b> (resets at 00:00 UTC)",
    ]
    if quota.user.bonus_downloads > 0:
        lines.append(f"Bonus downloads available: <b>{quota.user.bonus_downloads}</b>")
    return "\n".join(lines)


async def send_pro_invoice(
    bot: Bot,
    chat_id: int,
    user_id: int,
    settings: Settings,
) -> None:
    """Send a native Telegram Stars (XTR) invoice for Pro access."""
    await bot.send_invoice(
        chat_id=chat_id,
        title=f"Pro Access ({settings.pro_duration_days} Days)",
        description=(
            f"Unlock unlimited daily video downloads for {settings.pro_duration_days} days "
            "across TikTok, Instagram, X, Pinterest, and YouTube."
        ),
        payload=f"{PRO_PAYLOAD_PREFIX}{user_id}",
        provider_token="",
        currency="XTR",
        prices=[
            LabeledPrice(
                label=f"Pro Access ({settings.pro_duration_days} Days)",
                amount=settings.pro_price_stars,
            )
        ],
    )


def build_post_action_keyboard(
    *,
    caption_id: str | None = None,
    audio_id: str | None = None,
) -> InlineKeyboardMarkup | None:
    """Build inline action buttons (Get Caption and/or Extract Audio) for a downloaded post."""
    rows: list[list[InlineKeyboardButton]] = []
    if caption_id:
        rows.append(
            [
                InlineKeyboardButton(
                    text="📝 Get Caption",
                    callback_data=f"{CALLBACK_CAPTION_PREFIX}{caption_id}",
                )
            ]
        )
    if audio_id:
        rows.append(
            [
                InlineKeyboardButton(
                    text="🎵 Extract Audio (MP3)",
                    callback_data=f"{CALLBACK_AUDIO_PREFIX}{audio_id}",
                )
            ]
        )
    if not rows:
        return None
    return InlineKeyboardMarkup(inline_keyboard=rows)


def build_caption_keyboard(caption_id: str) -> InlineKeyboardMarkup:
    """Inline button allowing the user to fetch the extracted post caption on demand."""
    keyboard = build_post_action_keyboard(caption_id=caption_id)
    assert keyboard is not None
    return keyboard


def build_upgrade_only_keyboard() -> InlineKeyboardMarkup:
    """Inline keyboard offering a direct Telegram Stars upgrade button."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Upgrade to Pro (Telegram Stars)",
                    callback_data=CALLBACK_UPGRADE_PRO,
                )
            ]
        ]
    )


async def _remove_button_with_prefix(message: Message, prefix: str) -> None:
    """Remove buttons matching `prefix` while preserving any sibling action buttons."""
    existing_markup = getattr(message, "reply_markup", None)
    new_markup: InlineKeyboardMarkup | None = None

    if isinstance(existing_markup, InlineKeyboardMarkup):
        remaining_rows: list[list[InlineKeyboardButton]] = []
        for row in existing_markup.inline_keyboard:
            kept = [
                btn
                for btn in row
                if not (btn.callback_data and btn.callback_data.startswith(prefix))
            ]
            if kept:
                remaining_rows.append(kept)
        if remaining_rows:
            new_markup = InlineKeyboardMarkup(inline_keyboard=remaining_rows)

    with suppress(TelegramBadRequest, TelegramForbiddenError):
        await message.edit_reply_markup(reply_markup=new_markup)


def split_telegram_text(
    text: str,
    max_length: int = TELEGRAM_MAX_MESSAGE_LENGTH,
) -> list[str]:
    """Split text into chunks safely within Telegram's message length limit."""
    if max_length < 1:
        raise ValueError("max_length must be >= 1.")
    if len(text) <= max_length:
        return [text]

    chunks: list[str] = []
    remaining = text
    while len(remaining) > max_length:
        window = remaining[:max_length]
        split_at = window.rfind("\n")
        if split_at <= 0:
            split_at = window.rfind(" ")
        if split_at <= 0:
            split_at = max_length

        chunk = remaining[:split_at].rstrip()
        if not chunk:
            chunk = remaining[:max_length]
            split_at = max_length
        chunks.append(chunk)
        remaining = remaining[split_at:].lstrip("\n ")

    if remaining:
        chunks.append(remaining)
    return chunks


async def deliver_caption_callback(callback: CallbackQuery, db: Database) -> None:
    """Handle `caption:<id>` button clicks: fetch from SQLite, reply, and remove button."""
    data = callback.data or ""
    caption_id = data[len(CALLBACK_CAPTION_PREFIX) :].strip()
    caption_text = await db.get_caption(caption_id)

    if caption_text is None:
        await callback.answer(
            "Caption expired. Re-send the link to fetch it again.",
            show_alert=True,
        )
        if callback.message is not None:
            await _remove_button_with_prefix(callback.message, CALLBACK_CAPTION_PREFIX)
        return

    await callback.answer()
    if callback.message is None:
        return

    await _remove_button_with_prefix(callback.message, CALLBACK_CAPTION_PREFIX)

    formatted = f"📝 Post Caption:\n\n{caption_text}"
    chunks = split_telegram_text(formatted, max_length=TELEGRAM_MAX_MESSAGE_LENGTH)
    for idx, chunk in enumerate(chunks):
        if idx == 0:
            try:
                await callback.message.reply(chunk, parse_mode=None)
            except TelegramBadRequest:
                await callback.message.answer(chunk, parse_mode=None)
        else:
            await callback.message.answer(chunk, parse_mode=None)


async def deliver_audio_callback(
    callback: CallbackQuery,
    db: Database,
    settings: Settings,
    bot_username: str,
) -> None:
    """Handle `audio:<id>` clicks: check Pro/quota, extract MP3, send via answer_audio."""
    data = callback.data or ""
    request_id = data[len(CALLBACK_AUDIO_PREFIX) :].strip()
    url = await db.get_audio_request(request_id)

    if url is None:
        await callback.answer(
            "Audio link expired. Re-send the URL to extract audio.",
            show_alert=True,
        )
        if callback.message is not None:
            await _remove_button_with_prefix(callback.message, CALLBACK_AUDIO_PREFIX)
        return

    if callback.from_user is None or callback.message is None:
        await callback.answer()
        return

    user = callback.from_user
    admin_user = is_admin(user.id, settings)
    quota = await db.get_quota_status(
        user_id=user.id,
        free_daily_limit=settings.free_daily_limit,
        username=user.username,
    )
    has_pro_access = admin_user or quota.user.is_pro

    if settings.audio_pro_only and not has_pro_access:
        await callback.answer()
        await callback.message.answer(
            "<b>MP3 audio extraction is a Pro feature.</b>\n\n"
            "Upgrade with /upgrade (Telegram Stars) for unlimited downloads and audio extraction:",
            reply_markup=build_upgrade_only_keyboard(),
        )
        return

    if not has_pro_access and not quota.can_download:
        await callback.answer()
        await callback.message.answer(
            format_limit_reached_message(settings),
            reply_markup=build_limit_reached_keyboard(
                referral_bonus=settings.referral_bonus_downloads,
                ad_reward=settings.ad_reward_downloads,
            ),
        )
        return

    await callback.answer()

    status_message: Message | None = None
    with suppress(TelegramBadRequest, TelegramForbiddenError):
        status_message = await callback.message.answer("🎵 Extracting audio...")

    footer = f"Downloaded via @{bot_username}" if bot_username else "Downloaded via Video Bot"

    try:
        async with download_audio(
            url,
            max_file_size_mb=settings.max_file_size_mb,
        ) as audio:
            await callback.message.answer_audio(
                audio=FSInputFile(audio.file_path),
                title=audio.title,
                performer=audio.performer,
                duration=audio.duration,
                caption=footer,
            )

        updated_user = await db.increment_downloads(
            user_id=user.id,
            username=user.username,
            free_daily_limit=settings.free_daily_limit,
            is_admin=admin_user,
        )
        await maybe_send_post_download_ad(
            callback.message,
            user_record=updated_user,
            is_admin_user=admin_user,
            language_code=getattr(user, "language_code", None),
            settings=settings,
        )
    except DownloadError as exc:
        await callback.message.answer(f"❌ {exc}")
    except TelegramBadRequest as exc:
        logger.warning("Telegram audio upload failed for %s: %s", url, exc)
        await callback.message.answer(
            "❌ Telegram rejected this audio file (it may be too large or in an unsupported format)."
        )
    except Exception:
        logger.exception("Unexpected error extracting audio for %s", url)
        await callback.message.answer(
            "❌ Something went wrong while extracting audio. Please try again later."
        )
    finally:
        if status_message is not None:
            with suppress(TelegramBadRequest, TelegramForbiddenError):
                await status_message.delete()


async def _send_single_item(
    message: Message,
    item: MediaItem,
    caption: str | None,
    *,
    reply_markup: InlineKeyboardMarkup | None = None,
) -> None:
    """Send a single photo or video item, falling back to document for >10 MB photos."""
    upload_file = FSInputFile(item.file_path)
    if item.is_video:
        await message.answer_video(
            video=upload_file,
            caption=caption,
            supports_streaming=True,
            width=item.width,
            height=item.height,
            duration=item.duration,
            reply_markup=reply_markup,
        )
        return

    if item.filesize_bytes <= MAX_TELEGRAM_PHOTO_BYTES:
        await message.answer_photo(
            photo=upload_file,
            caption=caption,
            reply_markup=reply_markup,
        )
    else:
        await message.answer_document(
            document=upload_file,
            caption=caption,
            reply_markup=reply_markup,
        )


def chunk_media_items(
    items: Sequence[MediaItem],
    *,
    max_items_per_chunk: int = TELEGRAM_MEDIA_GROUP_LIMIT,
    max_bytes_per_chunk: int = TELEGRAM_MEDIA_GROUP_MAX_BYTES,
) -> list[list[MediaItem]]:
    """Split media items into chunks respecting both item-count and combined byte limits."""
    chunks: list[list[MediaItem]] = []
    current_chunk: list[MediaItem] = []
    current_bytes = 0

    for item in items:
        exceeds_count = len(current_chunk) >= max_items_per_chunk
        exceeds_size = bool(current_chunk) and (
            current_bytes + item.filesize_bytes > max_bytes_per_chunk
        )
        if exceeds_count or exceeds_size:
            chunks.append(current_chunk)
            current_chunk = []
            current_bytes = 0

        current_chunk.append(item)
        current_bytes += item.filesize_bytes

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


async def send_download_result(
    message: Message,
    result: DownloadResult,
    caption: str,
    *,
    reply_markup: InlineKeyboardMarkup | None = None,
    chunk_delay_seconds: float = MEDIA_GROUP_CHUNK_DELAY_SECONDS,
) -> bool:
    """Deliver single-item or multi-item media results.

    Returns True if `reply_markup` was attached directly to the sent media message,
    or False if multiple items were sent (caller should attach markup to a summary message).
    """
    if not result.items:
        raise DownloadError("No downloadable media items were found.")

    if len(result.items) == 1:
        await _send_single_item(
            message,
            result.items[0],
            caption,
            reply_markup=reply_markup,
        )
        return True

    album_items: list[MediaItem] = []
    oversized_photos: list[MediaItem] = []
    for item in result.items:
        if item.is_photo and item.filesize_bytes > MAX_TELEGRAM_PHOTO_BYTES:
            oversized_photos.append(item)
        else:
            album_items.append(item)

    caption_used = False
    sent_any = False

    if len(album_items) >= 2:
        chunks = chunk_media_items(
            album_items,
            max_items_per_chunk=TELEGRAM_MEDIA_GROUP_LIMIT,
            max_bytes_per_chunk=TELEGRAM_MEDIA_GROUP_MAX_BYTES,
        )
        last_chunk_idx = len(chunks) - 1

        for chunk_idx, chunk in enumerate(chunks):
            if sent_any and chunk_delay_seconds > 0:
                await asyncio.sleep(chunk_delay_seconds)

            is_final_chunk = chunk_idx == last_chunk_idx
            if len(chunk) == 1:
                single_caption = caption if is_final_chunk and not caption_used else None
                if single_caption is not None:
                    caption_used = True
                await _send_single_item(message, chunk[0], single_caption)
                sent_any = True
                continue

            media_group: list[InputMediaPhoto | InputMediaVideo] = []
            for item_idx, item in enumerate(chunk):
                item_caption = (
                    caption if is_final_chunk and item_idx == 0 and not caption_used else None
                )
                if item_caption is not None:
                    caption_used = True
                upload_file = FSInputFile(item.file_path)
                if item.is_photo:
                    media_group.append(InputMediaPhoto(media=upload_file, caption=item_caption))
                else:
                    media_group.append(
                        InputMediaVideo(
                            media=upload_file,
                            caption=item_caption,
                            supports_streaming=True,
                            width=item.width,
                            height=item.height,
                            duration=item.duration,
                        )
                    )
            await message.answer_media_group(media=media_group)
            sent_any = True
    elif len(album_items) == 1:
        await _send_single_item(message, album_items[0], caption)
        caption_used = True
        sent_any = True

    last_photo_idx = len(oversized_photos) - 1
    for photo_idx, photo in enumerate(oversized_photos):
        if sent_any and chunk_delay_seconds > 0:
            await asyncio.sleep(chunk_delay_seconds)
        doc_caption = (
            caption if not caption_used and photo_idx == last_photo_idx else None
        )
        if doc_caption is not None:
            caption_used = True
        await message.answer_document(
            document=FSInputFile(photo.file_path),
            caption=doc_caption,
        )
        sent_any = True

    return False


def build_router(db: Database, settings: Settings, bot_username: str) -> Router:
    """Create the bot router with all command, referral, analytics, payment, and URL handlers."""
    router = Router(name="main")

    @router.message(CommandStart())
    async def handle_start(message: Message, command: CommandObject, bot: Bot) -> None:
        if message.from_user is None:
            return

        user = message.from_user
        referrer_id = parse_referral_payload(command.args)
        referral_result = await db.register_user_with_referral(
            user_id=user.id,
            username=user.username,
            referrer_id=referrer_id,
            bonus_downloads=settings.referral_bonus_downloads,
        )

        if referral_result.credited and referral_result.referrer_id is not None:
            try:
                await bot.send_message(
                    chat_id=referral_result.referrer_id,
                    text=(
                        "<b>A friend joined using your referral link!</b>\n\n"
                        f"You received <b>+{referral_result.bonus_awarded} bonus downloads</b>. "
                        "Use /invite to check your referrals."
                    ),
                )
            except Exception as exc:
                logger.info(
                    "Could not notify referrer %s about new referral: %s",
                    referral_result.referrer_id,
                    exc,
                )

        admin_user = is_admin(user.id, settings)
        quota = await db.get_quota_status(
            user_id=user.id,
            free_daily_limit=settings.free_daily_limit,
            username=user.username,
        )
        welcome_text = (
            "<b>Welcome to Media Downloader Bot!</b>\n\n"
            "Send me a public link from any of these platforms and I'll fetch the "
            "<b>videos, images, or carousels</b> for you:\n"
            "• TikTok (watermark-free videos &amp; photo slideshows)\n"
            "• Instagram (Reels, Posts &amp; Carousels)\n"
            "• X (Twitter) (Videos &amp; Photo Posts)\n"
            "• Pinterest (Videos &amp; Image Pins)\n"
            f"• YouTube (short clips under {settings.max_file_size_mb} MB &amp; image posts)\n\n"
            f"{format_quota_line(quota, is_admin_user=admin_user)}\n\n"
            "Commands: /status · /invite · /free · /upgrade"
        )
        await message.answer(welcome_text)

    @router.message(Command("status"))
    async def handle_status(message: Message) -> None:
        if message.from_user is None:
            return
        admin_user = is_admin(message.from_user.id, settings)
        quota = await db.get_quota_status(
            user_id=message.from_user.id,
            free_daily_limit=settings.free_daily_limit,
            username=message.from_user.username,
        )
        lines = [
            "<b>Your Account Status</b>",
            "",
            format_quota_line(quota, is_admin_user=admin_user),
        ]
        if (admin_user or quota.user.is_pro) and quota.user.bonus_downloads > 0:
            lines.append(f"Bonus downloads available: <b>{quota.user.bonus_downloads}</b>")
        lines.append(f"Downloads used today: <b>{quota.user.downloads_today}</b>")

        if not admin_user and not quota.user.is_pro:
            lines.append("\nNeed more downloads? Use /invite for bonus downloads or /upgrade for Pro.")

        await message.answer("\n".join(lines))

    @router.message(Command("invite"))
    async def handle_invite(message: Message) -> None:
        if message.from_user is None:
            return
        user_record = await db.get_or_create_user(
            user_id=message.from_user.id,
            username=message.from_user.username,
        )
        text, keyboard = build_invite_content(
            user_id=user_record.user_id,
            bot_username=bot_username,
            referrals_count=user_record.referrals_count,
            bonus_downloads=user_record.bonus_downloads,
            referral_bonus=settings.referral_bonus_downloads,
        )
        await message.answer(text, reply_markup=keyboard, disable_web_page_preview=True)

    @router.callback_query(F.data == CALLBACK_INVITE_FRIENDS)
    async def handle_invite_callback(callback: CallbackQuery) -> None:
        await deliver_invite_callback(callback, db, settings, bot_username)

    @router.message(Command("stats"))
    async def handle_stats(message: Message) -> None:
        if message.from_user is None:
            return
        if not is_admin(message.from_user.id, settings):
            if message.chat.type == ChatType.PRIVATE:
                await message.answer("You are not authorized to view bot analytics.")
            return

        stats = await db.get_admin_stats()
        await message.answer(format_admin_stats(stats))

    @router.message(Command("upgrade"))
    async def handle_upgrade(message: Message, bot: Bot) -> None:
        if message.from_user is None:
            return
        if is_admin(message.from_user.id, settings):
            await message.answer(
                "You already have permanent <b>Pro (Admin)</b> access with unlimited downloads."
            )
            return
        try:
            await send_pro_invoice(
                bot=bot,
                chat_id=message.chat.id,
                user_id=message.from_user.id,
                settings=settings,
            )
        except Exception:
            logger.exception("Failed to send Telegram Stars invoice to user %s", message.from_user.id)
            await message.answer(
                "Could not open the Telegram Stars invoice right now. Please try /upgrade again shortly."
            )

    @router.callback_query(F.data.in_({CALLBACK_UPGRADE_PRO, CALLBACK_UPGRADE_PRO_PAY}))
    async def handle_upgrade_callback(callback: CallbackQuery, bot: Bot) -> None:
        await deliver_upgrade_callback(callback, bot, settings)

    @router.message(Command("free", "bonus"))
    async def handle_free_command(message: Message) -> None:
        if message.from_user is None:
            return
        await deliver_ad_reward(
            message,
            user_id=message.from_user.id,
            username=message.from_user.username,
            language_code=message.from_user.language_code,
            db=db,
            settings=settings,
        )

    @router.callback_query(F.data == CALLBACK_WATCH_AD)
    async def handle_watch_ad_callback(callback: CallbackQuery) -> None:
        await deliver_watch_ad_callback(callback, db, settings)

    @router.callback_query(F.data.startswith(CALLBACK_CAPTION_PREFIX))
    async def handle_caption_callback(callback: CallbackQuery) -> None:
        await deliver_caption_callback(callback, db)

    @router.callback_query(F.data.startswith(CALLBACK_AUDIO_PREFIX))
    async def handle_audio_callback(callback: CallbackQuery) -> None:
        await deliver_audio_callback(callback, db, settings, bot_username)

    @router.pre_checkout_query()
    async def handle_pre_checkout(pre_checkout_query: PreCheckoutQuery) -> None:
        payload = pre_checkout_query.invoice_payload or ""
        if pre_checkout_query.currency == "XTR" and payload.startswith(PRO_PAYLOAD_PREFIX):
            await pre_checkout_query.answer(ok=True)
        else:
            await pre_checkout_query.answer(
                ok=False,
                error_message="Invalid upgrade invoice. Please run /upgrade to generate a new one.",
            )

    @router.message(F.successful_payment)
    async def handle_successful_payment(message: Message) -> None:
        if message.from_user is None or message.successful_payment is None:
            return
        payment = message.successful_payment
        if payment.currency != "XTR" or not payment.invoice_payload.startswith(PRO_PAYLOAD_PREFIX):
            logger.warning("Unexpected payment payload=%s currency=%s", payment.invoice_payload, payment.currency)
            return

        updated_user = await db.activate_pro(
            user_id=message.from_user.id,
            duration_days=settings.pro_duration_days,
            username=message.from_user.username,
        )
        await db.record_payment(
            user_id=message.from_user.id,
            stars_amount=int(payment.total_amount),
        )
        until_str = (
            updated_user.pro_until.strftime("%Y-%m-%d %H:%M UTC")
            if updated_user.pro_until is not None
            else "active"
        )
        await message.answer(
            "<b>Payment received — you're now Pro!</b>\n\n"
            f"Unlimited downloads are unlocked until <b>{until_str}</b>. Thank you for supporting the bot!"
        )

    @router.message(F.text | F.caption)
    async def handle_url_message(message: Message) -> None:
        if message.from_user is None or message.from_user.is_bot:
            return

        content = message.text or message.caption or ""
        if content.startswith("/"):
            return

        urls = extract_urls(content)
        if not urls:
            return

        validated = extract_supported_url(content)
        if validated is None:
            if message.chat.type == ChatType.PRIVATE:
                await message.reply(
                    "Unsupported link. Please send a public link from TikTok, Instagram, "
                    "X (Twitter), Pinterest, or YouTube."
                )
            return

        user = message.from_user
        admin_user = is_admin(user.id, settings)
        quota = await db.get_quota_status(
            user_id=user.id,
            free_daily_limit=settings.free_daily_limit,
            username=user.username,
        )
        if not admin_user and not quota.can_download:
            await message.reply(
                format_limit_reached_message(settings),
                reply_markup=build_limit_reached_keyboard(
                    referral_bonus=settings.referral_bonus_downloads,
                    ad_reward=settings.ad_reward_downloads,
                ),
            )
            return

        status_message: Message | None = None
        keep_status_message = False
        with suppress(TelegramBadRequest, TelegramForbiddenError):
            status_message = await message.reply("⏳ Downloading...")

        caption = f"Downloaded via @{bot_username}" if bot_username else "Downloaded via Video Bot"

        try:
            async with download_media(
                validated.url,
                max_file_size_mb=settings.max_file_size_mb,
                max_items=settings.max_media_items,
                max_total_download_mb=settings.max_total_download_mb,
            ) as result:
                caption_id: str | None = None
                if result.caption:
                    caption_id = await db.save_caption(result.caption)

                audio_id: str | None = None
                if any(item.is_video for item in result.items):
                    audio_id = await db.save_audio_request(validated.url)

                action_keyboard = build_post_action_keyboard(
                    caption_id=caption_id,
                    audio_id=audio_id,
                )

                markup_attached = await send_download_result(
                    message,
                    result,
                    caption,
                    reply_markup=action_keyboard,
                )

                if action_keyboard is not None and not markup_attached:
                    summary_text = (
                        f"✅ Sent {len(result.items)} items via @{bot_username}"
                        if bot_username
                        else f"✅ Sent {len(result.items)} items"
                    )
                    if status_message is not None:
                        try:
                            await status_message.edit_text(
                                summary_text,
                                reply_markup=action_keyboard,
                            )
                            keep_status_message = True
                        except (TelegramBadRequest, TelegramForbiddenError):
                            await message.answer(summary_text, reply_markup=action_keyboard)
                    else:
                        await message.answer(summary_text, reply_markup=action_keyboard)

            updated_user = await db.increment_downloads(
                user_id=user.id,
                username=user.username,
                free_daily_limit=settings.free_daily_limit,
                is_admin=admin_user,
            )
            await maybe_send_post_download_ad(
                message,
                user_record=updated_user,
                is_admin_user=admin_user,
                language_code=getattr(user, "language_code", None),
                settings=settings,
            )
        except DownloadError as exc:
            await message.reply(f"❌ {exc}")
        except TelegramBadRequest as exc:
            logger.warning("Telegram upload failed for %s: %s", validated.url, exc)
            await message.reply(
                "❌ Telegram rejected this media file (it may be too large or in an unsupported format)."
            )
        except Exception:
            logger.exception("Unexpected error processing URL %s", validated.url)
            await message.reply(
                "❌ Something went wrong while processing that link. Please try again later."
            )
        finally:
            if status_message is not None and not keep_status_message:
                with suppress(TelegramBadRequest, TelegramForbiddenError):
                    await status_message.delete()

    return router


async def run_bot() -> None:
    """Initialize config, database, and start aiogram long polling."""
    settings = load_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    bot = Bot(
        token=settings.bot_token,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )

    try:
        me = await bot.get_me()
        bot_username = me.username or ""
        logger.info("Starting bot @%s", bot_username or me.id)

        async with Database(settings.database_path) as db:
            dp = Dispatcher()
            dp.include_router(build_router(db=db, settings=settings, bot_username=bot_username))
            await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())
    finally:
        await bot.session.close()


def main() -> None:
    """Synchronous CLI entrypoint."""
    try:
        asyncio.run(run_bot())
    except KeyboardInterrupt:
        logger.info("Bot stopped by user.")


if __name__ == "__main__":
    main()
