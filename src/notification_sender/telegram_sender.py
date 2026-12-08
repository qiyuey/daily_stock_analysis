# -*- coding: utf-8 -*-
"""
Telegram 发送提醒服务

职责：
1. 通过 Telegram Bot API 发送 文本消息
2. 通过 Telegram Bot API 发送 图片消息
"""
import logging
import re
import time
from typing import Any, Iterator, Optional

import markdown2
import requests

from src.config import Config
from src.formatters import _custom_unit_to_index, strip_hidden_markdown_metadata, utf16_len
from src.services.telegram_html_renderer import (
    render_telegram_html_chunks,
    strip_telegram_html_tags,
)


logger = logging.getLogger(__name__)

_RICH_MESSAGE_TEXT_LIMIT = 32768
_INLINE_MARKUP = re.compile(
    r"(?P<escaped>\\[\\`*_\[\]()])"
    r"|\[(?P<label>[^\[\]\n]+)\]\((?P<url>https?://(?:[^\s()]|\([^()\n]*\))+)\)"
    r"|(?<!`)`(?P<code>[^`\n]+)`(?!`)"
    r"|(?<!\*)\*\*(?P<bold>[^*\n]+)\*\*(?!\*)"
    r"|(?<![\w_])_(?P<italic>[^_\n]+)_(?![\w_])"
)


def _render_telegram_text(markdown: str) -> tuple[str, list[dict]]:
    """Preserve report layout and encode supported inline formatting as Telegram entities."""
    markdown = re.sub(r"^#{1,6}[ \t]+", "", markdown, flags=re.MULTILINE).strip()
    parts = []
    entities = []
    cursor = offset = 0
    for match in _INLINE_MARKUP.finditer(markdown):
        prefix = markdown[cursor:match.start()]
        parts.append(prefix)
        offset += utf16_len(prefix)
        if match["escaped"]:
            text = match["escaped"][1:]
            entity = None
        elif match["url"]:
            text = match["label"]
            entity = {"type": "text_link", "url": match["url"]}
        else:
            kind = match.lastgroup
            text = match[kind]
            entity = {"type": kind}
        length = utf16_len(text)
        if entity and text.strip():
            entities.append({**entity, "offset": offset, "length": length})
        parts.append(text)
        offset += length
        cursor = match.end()
    parts.append(markdown[cursor:])
    return "".join(parts), entities


def _split_telegram_text(text: str, entities: list[dict], limit: int) -> Iterator[tuple[str, list[dict]]]:
    """Keep UTF-16 offsets relative to each independently sent message."""
    offset = 0
    while text:
        cut = _custom_unit_to_index(text, limit, utf16_len)
        if cut < len(text):
            boundary = text.rfind("\n---\n", cut // 2, cut)
            if boundary >= 0:
                cut = boundary + len("\n---\n")
        chunk, text = text[:cut], text[cut:]
        end = offset + utf16_len(chunk)
        chunk_entities = []
        for entity in entities:
            start = max(offset, entity["offset"])
            stop = min(end, entity["offset"] + entity["length"])
            if start < stop:
                chunk_entities.append({**entity, "offset": start - offset, "length": stop - start})
        if chunk.strip():
            yield chunk, chunk_entities
        offset = end


class TelegramSender:

    def __init__(self, config: Config):
        """
        初始化 Telegram 配置

        Args:
            config: 配置对象
        """
        self._telegram_config = {
            'bot_token': getattr(config, 'telegram_bot_token', None),
            'chat_id': getattr(config, 'telegram_chat_id', None),
            'message_thread_id': getattr(config, 'telegram_message_thread_id', None),
        }

    def _is_telegram_configured(self) -> bool:
        """检查 Telegram 配置是否完整"""
        return bool(self._telegram_config['bot_token'] and self._telegram_config['chat_id'])

    def send_to_telegram(
        self,
        content: str,
        *,
        chat_id: Optional[str] = None,
        message_thread_id: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
        viewmodel: Optional[Any] = None,
    ) -> bool:
        """
        推送消息到 Telegram。含 Markdown 表格的报告使用富文本消息。

        Args:
            content: 消息内容（Markdown 格式）
            viewmodel: 可选结构化报告 ViewModel；非富文本表格消息使用 Telegram HTML 渲染

        Returns:
            是否发送成功
        """
        target_chat_id = chat_id if chat_id is not None else self._telegram_config.get("chat_id")
        target_message_thread_id = (
            message_thread_id
            if message_thread_id is not None
            else self._telegram_config.get("message_thread_id")
        )

        if not (self._telegram_config["bot_token"] and target_chat_id):
            logger.warning("Telegram configuration incomplete, skipping")
            return False

        bot_token = self._telegram_config['bot_token']
        chat_id = target_chat_id
        message_thread_id = target_message_thread_id

        try:
            sanitized_content = strip_hidden_markdown_metadata(content or "").strip()
            api_base = f"https://api.telegram.org/bot{bot_token}"
            if "|" in sanitized_content and "<table>\n<thead>" in markdown2.markdown(
                sanitized_content, extras=["tables", "fenced-code-blocks"]
            ):
                if len(sanitized_content) <= _RICH_MESSAGE_TEXT_LIMIT:
                    rich_result = self._send_telegram_rich_message(
                        f"{api_base}/sendRichMessage", chat_id, sanitized_content,
                        message_thread_id, timeout_seconds=timeout_seconds,
                    )
                    if rich_result is not None:
                        return rich_result
                else:
                    logger.warning("Telegram rich message exceeds the text limit; sending regular text")

            if viewmodel is not None:
                try:
                    html_chunks = render_telegram_html_chunks(viewmodel, max_utf16=4096)
                except Exception as exc:
                    logger.warning("Telegram HTML render failed, falling back to report text: %s", exc)
                    html_chunks = []
                if html_chunks:
                    all_success = True
                    for idx, chunk in enumerate(html_chunks):
                        if not self._send_telegram_message(
                            f"{api_base}/sendMessage", chat_id, chunk, message_thread_id,
                            timeout_seconds=timeout_seconds, parse_mode="HTML",
                            plain_fallback_text=strip_telegram_html_tags(chunk),
                        ):
                            all_success = False
                        if idx < len(html_chunks) - 1:
                            time.sleep(0.5)
                    return all_success

            if not sanitized_content:
                logger.warning("Telegram message content is empty, skipping")
                return False

            text, entities = _render_telegram_text(sanitized_content)
            if not text.strip():
                logger.warning("Telegram rendered message is empty, skipping")
                return False

            all_success = True
            for chunk, chunk_entities in _split_telegram_text(text, entities, 4096):
                if not self._send_telegram_message(
                    f"{api_base}/sendMessage",
                    chat_id,
                    chunk,
                    message_thread_id,
                    timeout_seconds=timeout_seconds,
                    entities=chunk_entities,
                ):
                    all_success = False
            return all_success

        except Exception as e:
            logger.error(f"Failed to send Telegram message: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return False

    def _send_telegram_rich_message(
        self,
        api_url: str,
        chat_id: str,
        markdown: str,
        message_thread_id: Optional[str],
        *,
        timeout_seconds: Optional[float],
    ) -> Optional[bool]:
        """Return None only when Telegram explicitly rejects the rich content."""
        payload = {"chat_id": chat_id, "rich_message": {"markdown": markdown}}
        if message_thread_id:
            payload["message_thread_id"] = message_thread_id

        response = self._post_telegram_message(api_url, payload, timeout_seconds=timeout_seconds)
        if response is None:
            return False
        try:
            result = response.json()
        except ValueError:
            result = None
        if isinstance(result, dict):
            if response.status_code == 200 and result.get("ok") is True:
                logger.info("Telegram rich message sent successfully")
                return True
            if response.status_code == 400 and result.get("ok") is False:
                description = str(result.get("description") or "").lower()
                if any(marker in description for marker in (
                    "can't parse rich message", "can't parse markdown",
                    "rich message is too long", "too many blocks", "too many columns",
                )):
                    logger.warning("Telegram rejected rich content; sending regular text")
                    return None
        logger.error("Telegram rich message failed: HTTP %s", response.status_code)
        return False

    def _send_telegram_message(
        self,
        api_url: str,
        chat_id: str,
        text: str,
        message_thread_id: Optional[str] = None,
        *,
        timeout_seconds: Optional[float] = None,
        entities: Optional[list[dict]] = None,
        parse_mode: Optional[str] = None,
        plain_fallback_text: Optional[str] = None,
    ) -> bool:
        """Send a single Telegram message with exponential backoff retry (Fixes #287)"""
        payload = {
            "chat_id": chat_id,
            "text": text,
            "disable_web_page_preview": True
        }

        if entities:
            payload['entities'] = entities
        elif parse_mode:
            payload['parse_mode'] = parse_mode
        if message_thread_id:
            payload['message_thread_id'] = message_thread_id

        response = self._post_telegram_message(api_url, payload, timeout_seconds=timeout_seconds)
        if response is None:
            return False

        if response.status_code == 200:
            result = response.json()
            if result.get('ok'):
                logger.info("Telegram message sent successfully")
                return True
            error_desc = result.get('description', 'unknown error')
            logger.error(f"Telegram returned error: {error_desc}")
            if (entities or parse_mode) and self._should_fallback_to_plain_text(error_desc=error_desc):
                return self._send_plain_text_fallback(
                    api_url, payload, text=plain_fallback_text, timeout_seconds=timeout_seconds,
                )
            return False

        if (entities or parse_mode) and self._should_fallback_to_plain_text(response_text=response.text):
            return self._send_plain_text_fallback(
                api_url, payload, text=plain_fallback_text, timeout_seconds=timeout_seconds,
            )
        logger.error(f"Telegram request failed: HTTP {response.status_code}")
        logger.error(f"Response body: {response.text}")
        return False

    def _post_telegram_message(
        self, api_url: str, payload: dict, *, timeout_seconds: Optional[float],
    ) -> Optional[requests.Response]:
        """Share the delivery retry policy across ordinary and rich messages."""
        max_retries = 3
        for attempt in range(1, max_retries + 1):
            try:
                response = requests.post(api_url, json=payload, timeout=timeout_seconds or 10)
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
                if attempt < max_retries:
                    delay = 2 ** attempt  # 2s, 4s
                    logger.warning("Telegram request failed (attempt %s/%s): %s; retrying in %ss",
                                   attempt, max_retries, type(e).__name__, delay)
                    time.sleep(delay)
                    continue
                logger.error("Telegram request failed after %s attempts: %s", max_retries, type(e).__name__)
                return None

            if response.status_code == 429:
                if attempt < max_retries:
                    retry_after = self._get_telegram_retry_after_seconds(response, attempt)
                    logger.warning(f"Telegram rate limited, retrying in {retry_after}s "
                                   f"(attempt {attempt}/{max_retries})...")
                    time.sleep(retry_after)
                    continue
                logger.error(f"Telegram rate limited after {max_retries} attempts")
                return None
            if attempt < max_retries and response.status_code >= 500:
                delay = 2 ** attempt
                logger.warning(f"Telegram server error HTTP {response.status_code} "
                               f"(attempt {attempt}/{max_retries}), retrying in {delay}s...")
                time.sleep(delay)
                continue
            return response

        return None

    @staticmethod
    def _get_telegram_retry_after_seconds(response: requests.Response, attempt: int) -> int:
        try:
            retry_after = response.json().get("parameters", {}).get("retry_after")
        except (AttributeError, ValueError):
            retry_after = None

        for value in (retry_after, response.headers.get("Retry-After")):
            try:
                delay = int(value)
            except (TypeError, ValueError, OverflowError):
                continue
            if delay >= 0:
                return delay

        return 2 ** attempt

    @staticmethod
    def _should_fallback_to_plain_text(error_desc: str = "", response_text: str = "") -> bool:
        """Detect a Telegram formatting rejection that can be retried as plain text."""
        haystack = f"{error_desc}\n{response_text}".lower()
        markers = (
            "can't parse entities",
            "can't parse entity",
            "can't find end of the entity",
            "parse entities",
            "parse_mode",
            "markdown",
            "unsupported start tag",
            "unexpected end tag",
        )
        return any(marker in haystack for marker in markers)

    def _send_plain_text_fallback(
        self,
        api_url: str,
        payload: dict,
        *,
        text: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
    ) -> bool:
        """Retry without formatting if Telegram rejects the supplied formatting."""
        logger.info("Telegram rejected message formatting, retrying in plain text...")
        plain_payload = dict(payload)
        plain_payload.pop('entities', None)
        plain_payload.pop('parse_mode', None)
        if text is not None:
            plain_payload['text'] = text

        try:
            response = requests.post(api_url, json=plain_payload, timeout=timeout_seconds or 10)
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
            logger.error(f"Telegram plain-text fallback failed: {e}")
            return False

        if response.status_code == 200:
            try:
                result = response.json()
            except ValueError:
                logger.error("Telegram plain-text fallback failed: response is not valid JSON")
                logger.error(f"Response body: {response.text}")
                return False

            if result.get('ok'):
                logger.info("Telegram message sent successfully (plain text)")
                return True

            logger.error("Telegram plain-text fallback failed: Telegram API returned ok=false")
            logger.error(f"Response body: {response.text}")
            return False

        logger.error(f"Telegram plain-text fallback failed: HTTP {response.status_code}")
        logger.error(f"Response body: {response.text}")
        return False

    def _send_telegram_photo(self, image_bytes: bytes) -> bool:
        """Send image via Telegram sendPhoto API (Issue #289)."""
        if not self._is_telegram_configured():
            return False
        bot_token = self._telegram_config['bot_token']
        chat_id = self._telegram_config['chat_id']
        message_thread_id = self._telegram_config.get('message_thread_id')
        api_url = f"https://api.telegram.org/bot{bot_token}/sendPhoto"
        try:
            data = {"chat_id": chat_id}
            if message_thread_id:
                data['message_thread_id'] = message_thread_id
            files = {"photo": ("report.png", image_bytes, "image/png")}
            response = requests.post(api_url, data=data, files=files, timeout=30)
            if response.status_code == 200 and response.json().get('ok'):
                logger.info("Telegram image sent successfully")
                return True
            logger.error("Telegram image send failed: %s", response.text[:200])
            return False
        except Exception as e:
            logger.error("Telegram image send exception: %s", e)
            return False
