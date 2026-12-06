"""Main aiogram v3 entrypoint for the Telegram Video Downloader Bot."""

from __future__ import annotations

import asyncio
import logging
from contextlib import suppress

from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ChatType, ParseMode
from aiogram.exceptions import TelegramBadRequest, TelegramForbiddenError
from aiogram.filters import Command, CommandStart
from aiogram.types import (
    CallbackQuery,
    FSInputFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    LabeledPrice,
    Message,
    PreCheckoutQuery,
)

from config import Settings, load_settings
from database import Database, QuotaStatus
from downloader import (
    DownloadError,
    download_media,
    extract_supported_url,
    extract_urls,
)

logger = logging.getLogger(__name__)

CALLBACK_UPGRADE_PRO = "upgrade_pro"
CALLBACK_WATCH_AD = "watch_ad_soon"
PRO_PAYLOAD_PREFIX = "pro_upgrade:"


def build_limit_reached_keyboard() -> InlineKeyboardMarkup:
    """Inline keyboard shown when a free user reaches their daily limit."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Upgrade to Pro (Telegram Stars)",
                    callback_data=CALLBACK_UPGRADE_PRO,
                )
            ],
            [
                InlineKeyboardButton(
                    text="Watch Ad for +3 Downloads (Coming Soon)",
                    callback_data=CALLBACK_WATCH_AD,
                )
            ],
        ]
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
    return (
        f"Plan: <b>Free</b>\n"
        f"Downloads remaining today: <b>{remaining}/{quota.free_daily_limit}</b> (resets at 00:00 UTC)"
    )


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


def build_router(db: Database, settings: Settings, bot_username: str) -> Router:
    """Create the bot router with all command, payment, and URL handlers."""
    router = Router(name="main")

    @router.message(CommandStart())
    async def handle_start(message: Message) -> None:
        if message.from_user is None:
            return
        admin_user = is_admin(message.from_user.id, settings)
        quota = await db.get_quota_status(
            user_id=message.from_user.id,
            free_daily_limit=settings.free_daily_limit,
            username=message.from_user.username,
        )
        welcome_text = (
            "<b>Welcome to Video Downloader Bot!</b>\n\n"
            "Send me a public link from any of these platforms and I'll fetch the video for you:\n"
            "• TikTok (watermark-free where supported)\n"
            "• Instagram (Reels &amp; Posts)\n"
            "• X (Twitter)\n"
            "• Pinterest\n"
            f"• YouTube (short clips under {settings.max_file_size_mb} MB)\n\n"
            f"{format_quota_line(quota, is_admin_user=admin_user)}\n\n"
            "Commands: /status · /upgrade"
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
        status_text = (
            f"<b>Your Account Status</b>\n\n"
            f"{format_quota_line(quota, is_admin_user=admin_user)}\n"
            f"Downloads used today: <b>{quota.user.downloads_today}</b>"
        )
        if not admin_user and not quota.user.is_pro:
            status_text += "\n\nNeed unlimited downloads? Use /upgrade."
        await message.answer(status_text)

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

    @router.callback_query(F.data == CALLBACK_UPGRADE_PRO)
    async def handle_upgrade_callback(callback: CallbackQuery, bot: Bot) -> None:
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

    @router.callback_query(F.data == CALLBACK_WATCH_AD)
    async def handle_watch_ad_callback(callback: CallbackQuery) -> None:
        await callback.answer(
            "Rewarded ads for +3 bonus downloads are coming soon!",
            show_alert=True,
        )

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
                f"You've reached your daily limit of <b>{settings.free_daily_limit}</b> free downloads.\n"
                "Your quota resets automatically at 00:00 UTC, or upgrade now for unlimited downloads:",
                reply_markup=build_limit_reached_keyboard(),
            )
            return

        status_message: Message | None = None
        with suppress(TelegramBadRequest, TelegramForbiddenError):
            status_message = await message.reply("⏳ Downloading...")

        caption = f"Downloaded via @{bot_username}" if bot_username else "Downloaded via Video Bot"

        try:
            async with download_media(
                validated.url,
                max_file_size_mb=settings.max_file_size_mb,
            ) as media:
                upload_file = FSInputFile(media.file_path)
                if media.is_image:
                    await message.reply_photo(photo=upload_file, caption=caption)
                elif media.is_video:
                    await message.reply_video(
                        video=upload_file,
                        caption=caption,
                        supports_streaming=True,
                        width=media.width,
                        height=media.height,
                        duration=media.duration,
                    )
                else:
                    await message.reply_document(document=upload_file, caption=caption)

            await db.increment_downloads(user_id=user.id, username=user.username)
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
            if status_message is not None:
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
