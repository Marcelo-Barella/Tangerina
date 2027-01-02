import json
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

from chatbot.model_helper import BaseChatbot
from chatbot.provider_errors import EMPTY_RESPONSE, ProviderError

logger = logging.getLogger(__name__)

READ_ONLY_TOOLS = frozenset({"GET_Canais", "GET_UserVoiceChannel", "GET_MusicQueue", "WebSearch"})
EQUIVALENT_ACTIONS = {
    "MusicLeave": "LeaveChannel",
    "MusicSpotifyPlay": "MusicPlay",
}
AMBIGUOUS_FAILURES = ("Tool execution failed", "Invalid parameter")
HANDOFF_HEADER = (
    "FERRAMENTAS JÁ EXECUTADAS NESTE PEDIDO\n"
    "As ferramentas abaixo já foram executadas para este pedido. Não as repita. "
    "Use os resultados para continuar e responder ao usuário."
)

FallbackProvider = Tuple[str, BaseChatbot]


@dataclass
class FallbackTurn:
    prompt: List[Dict[str, Any]] = field(default_factory=list)
    provider_index: int = -1
    completed_actions: Set[str] = field(default_factory=set)


_active_turn: ContextVar[Optional[FallbackTurn]] = ContextVar("chat_fallback_turn", default=None)


@contextmanager
def fallback_turn() -> Iterator[FallbackTurn]:
    turn = FallbackTurn()
    token = _active_turn.set(turn)
    try:
        yield turn
    finally:
        _active_turn.reset(token)


def active_turn() -> Optional[FallbackTurn]:
    return _active_turn.get()


def _action(tool_name: str) -> str:
    return EQUIVALENT_ACTIONS.get(tool_name, tool_name)


def _may_have_taken_effect(result: Any) -> bool:
    if not isinstance(result, dict) or result.get("success") is not False:
        return True
    return str(result.get("error") or "").startswith(AMBIGUOUS_FAILURES)


def hand_off(turn: FallbackTurn, messages: List[Dict], executed: List[Dict[str, Any]]) -> None:
    messages[:] = [dict(message) for message in turn.prompt]
    if not executed:
        return
    turn.completed_actions = {
        _action(call["tool"])
        for call in executed
        if call["tool"] not in READ_ONLY_TOOLS and _may_have_taken_effect(call.get("result"))
    }
    record = json.dumps(executed, ensure_ascii=False, default=str)
    messages[-1]["content"] = f"{messages[-1]['content']}\n\n{HANDOFF_HEADER}\n{record}"


def remaining_tools(turn: FallbackTurn, tools: Optional[List[Dict]]) -> Optional[List[Dict]]:
    if not tools or not turn.completed_actions:
        return tools
    return [tool for tool in tools if _action(tool["function"]["name"]) not in turn.completed_actions]


def is_completed(tool_name: str) -> bool:
    turn = _active_turn.get()
    return turn is not None and _action(tool_name) in turn.completed_actions


def drop_completed_actions(provider: BaseChatbot, completion: SimpleNamespace) -> SimpleNamespace:
    choice = completion.choices[0]
    message = choice.message
    kept = []
    for tool_call in message.tool_calls:
        parsed = provider._parse_tool_call(tool_call)
        if parsed and is_completed(parsed[0]):
            logger.info(f"Skipping {parsed[0]}: already executed before chat fallback")
            continue
        kept.append(tool_call)
    text_call = None if message.tool_calls or not message.content else provider._parse_tool_call_from_text(message.content)
    if text_call and is_completed(text_call[0]):
        logger.info(f"Skipping {text_call[0]}: already executed before chat fallback")
        message.content = ""
        choice.finish_reason = "stop"
    elif message.tool_calls and not kept:
        choice.finish_reason = "stop"
    message.tool_calls = kept
    return completion


def is_empty(completion: SimpleNamespace) -> bool:
    message = completion.choices[0].message
    return not message.tool_calls and not (message.content or "").strip()


def require_content(completion: SimpleNamespace, provider: str, executed: List[Dict[str, Any]]) -> SimpleNamespace:
    if not executed and is_empty(completion):
        raise ProviderError(EMPTY_RESPONSE, f"{provider} returned an empty response")
    return completion


def normalize_completion(provider: BaseChatbot, response: Any) -> SimpleNamespace:
    choices = getattr(response, "choices", None) or []
    if not choices:
        return SimpleNamespace(choices=[SimpleNamespace(
            finish_reason="stop", message=SimpleNamespace(content="", tool_calls=[]),
        )])
    choice = choices[0]
    return SimpleNamespace(choices=[SimpleNamespace(
        finish_reason=getattr(choice, "finish_reason", None),
        message=SimpleNamespace(
            content=provider._extract_choice_content(choice) or "",
            tool_calls=list(provider._extract_tool_calls(choice) or []),
        ),
    )])
