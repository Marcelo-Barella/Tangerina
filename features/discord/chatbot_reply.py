import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

DISCORD_MESSAGE_LIMIT = 2000

_SUPPRESSED_RESPONSES = frozenset({
    "Ação executada.",
    "Ação executada com sucesso!",
})
_SUPPRESSED_PREFIXES = ("Entrei no canal ",)


def split_discord_message(text: str) -> list[str]:
    if len(text) <= DISCORD_MESSAGE_LIMIT:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + DISCORD_MESSAGE_LIMIT
        if end >= len(text):
            chunks.append(text[start:])
            break
        window = text[start:end]
        newline_pos = window.rfind("\n")
        if newline_pos > 0:
            cut = start + newline_pos + 1
        else:
            cut = end
        chunks.append(text[start:cut])
        start = cut
    return chunks


def _bot_role_mentioned(message: Any) -> bool:
    guild = getattr(message, "guild", None)
    if guild is None:
        return False
    me = getattr(guild, "me", None)
    if me is None:
        return False
    mentioned_role_ids = {role.id for role in getattr(message, "role_mentions", [])}
    if not mentioned_role_ids:
        return False
    default_role = getattr(guild, "default_role", None)
    default_role_id = getattr(default_role, "id", None)
    return any(
        role.id in mentioned_role_ids and role.id != default_role_id
        for role in me.roles
    )


def _bot_user_mentioned(message: Any, bot_user: Any) -> bool:
    if not bot_user:
        return False
    if getattr(message, "mention_everyone", False) is True:
        return any(user.id == bot_user.id for user in message.mentions)
    return bot_user.mentioned_in(message)


def should_respond_with_chatbot(message: Any, bot_user: Any = None) -> bool:
    if message.author.bot:
        return False
    content = (message.content or "").lower().strip()
    return (
        "tangerina" in content
        or _bot_user_mentioned(message, bot_user)
        or _bot_role_mentioned(message)
        or message.guild is None
    )


def _successful_send_mensagem_texts(
    tool_calls: Optional[list[dict[str, Any]]],
    channel_id: Optional[int] = None,
) -> list[str]:
    sent: list[str] = []
    for tc in tool_calls or []:
        if tc.get("tool") != "SEND_Mensagem":
            continue
        if tc.get("result", {}).get("success") is not True:
            continue
        params = tc.get("parameters", {})
        tc_channel_id = params.get("channel_id")
        if channel_id is not None and tc_channel_id is not None:
            try:
                if int(tc_channel_id) != int(channel_id):
                    continue
            except (TypeError, ValueError):
                continue
        text = params.get("text")
        if not isinstance(text, str):
            continue
        normalized = text.strip()
        if normalized:
            sent.append(normalized)
    return sent


def should_post_chatbot_reply(
    response: Any,
    tool_calls: Optional[list[dict[str, Any]]],
    channel_id: Optional[int] = None,
) -> Optional[str]:
    if not isinstance(response, str):
        return None
    normalized = response.strip()
    if not normalized:
        return None
    if normalized in _SUPPRESSED_RESPONSES:
        return None
    if any(normalized.startswith(prefix) for prefix in _SUPPRESSED_PREFIXES):
        return None
    sent_texts = _successful_send_mensagem_texts(tool_calls, channel_id)
    if sent_texts:
        if normalized in sent_texts:
            return None
        if normalized == " ".join(sent_texts):
            return None
    return normalized


async def post_chatbot_reply(
    channel: Any,
    response: Any,
    tool_calls: Optional[list[dict[str, Any]]],
) -> None:
    if channel is None:
        return
    channel_id = getattr(channel, "id", None)
    text = should_post_chatbot_reply(response, tool_calls, channel_id)
    if text is None:
        return
    for chunk in split_discord_message(text):
        try:
            await channel.send(chunk)
        except Exception as e:
            logger.error(f"Error sending chatbot reply: {e}")
            return
