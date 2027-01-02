import asyncio
import json
import logging
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

from chatbot.chat_fallback import (
    FallbackProvider,
    FallbackTurn,
    active_turn,
    drop_completed_actions,
    fallback_turn,
    hand_off,
    is_completed,
    normalize_completion,
    remaining_tools,
    require_content,
)
from chatbot.model_helper import BaseChatbot
from chatbot.provider_errors import (
    INVALID_RESPONSE,
    SERVER_ERROR,
    ProviderError,
    classify_body_error,
    classify_error,
)
from chatbot.xai_config import XAI_PROVIDER, post_xai_json, xai_setting
from features.voice_perf import record_error, record_provider_fallback

logger = logging.getLogger(__name__)

DEFAULT_XAI_MODEL = "grok-4.3"
XAI_CHAT_TIMEOUT = 60.0
XAI_TEMPERATURE = 0.7
REASONING_KEY = "_xai_reasoning"
UNAVAILABLE_REPLY = "Meu assistente de IA está indisponível agora. Falta configurar uma chave de API."


def _to_input_items(messages: List[Dict]) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for message in messages:
        if message.get("tool_calls"):
            items.extend(
                {
                    "type": "function_call",
                    "call_id": call["id"],
                    "name": call["function"]["name"],
                    "arguments": call["function"]["arguments"],
                }
                for call in message["tool_calls"]
            )
        elif message.get("role") == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message.get("tool_call_id"),
                    "output": message.get("content", ""),
                }
            )
        else:
            items.append({"role": message["role"], "content": message.get("content") or ""})
        items.extend(message.get(REASONING_KEY, []))
    return items


def _tool_arguments(arguments: Any) -> str:
    arguments = arguments or "{}"
    try:
        parsed = json.loads(arguments)
    except (TypeError, ValueError):
        parsed = None
    if not isinstance(parsed, dict):
        raise ProviderError(INVALID_RESPONSE, "xAI /responses returned invalid tool arguments")
    return arguments


def _to_completion(body: Dict[str, Any]) -> SimpleNamespace:
    if body.get("error"):
        raise ProviderError(classify_body_error(str(body["error"])), f"xAI /responses failed: {body['error']}")
    if body.get("status") == "failed":
        raise ProviderError(SERVER_ERROR, "xAI /responses failed")
    try:
        return _parse_output(body)
    except (AttributeError, TypeError):
        raise ProviderError(INVALID_RESPONSE, "xAI /responses returned an unexpected output") from None


def _parse_output(body: Dict[str, Any]) -> SimpleNamespace:
    texts: List[str] = []
    reasoning: List[Dict[str, Any]] = []
    tool_calls: List[SimpleNamespace] = []
    for item in body.get("output") or []:
        if item.get("type") == "function_call":
            if not isinstance(item.get("name"), str) or not item["name"]:
                raise ProviderError(INVALID_RESPONSE, "xAI /responses returned a tool call without a name")
            tool_calls.append(
                SimpleNamespace(
                    id=item.get("call_id"),
                    function=SimpleNamespace(
                        name=item["name"], arguments=_tool_arguments(item.get("arguments"))
                    ),
                )
            )
        elif item.get("type") == "reasoning":
            reasoning.append(item)
        elif item.get("type") == "message":
            texts.extend(
                part.get("text") or ""
                for part in item.get("content") or []
                if part.get("type") == "output_text"
            )
    finish_reason = "length" if body.get("status") == "incomplete" else "stop"
    choice = SimpleNamespace(
        finish_reason="tool_calls" if tool_calls else finish_reason,
        message=SimpleNamespace(content="".join(texts), tool_calls=tool_calls),
    )
    return SimpleNamespace(choices=[choice], reasoning=reasoning)


class XAIChatbot(BaseChatbot):
    def _initialize_client(self, api_key: str) -> None:
        self.api_key = api_key
        self.fallback_providers: List[FallbackProvider] = []

    def set_fallback_providers(self, providers: Sequence[FallbackProvider]) -> List[str]:
        self.fallback_providers = []
        for name, provider in providers:
            try:
                provider.limit_to_single_attempt(XAI_CHAT_TIMEOUT)
            except Exception as error:
                logger.error(f"{name} chat fallback could not be configured: {error}")
                continue
            self.fallback_providers.append((name, provider))
        return [name for name, _ in self.fallback_providers]

    def _get_models_to_try(self) -> List[str]:
        return [xai_setting("XAI_MODEL", DEFAULT_XAI_MODEL)]

    async def _make_api_request(
        self, messages: List[Dict], max_tokens: int = 1000, tools: Optional[List] = None
    ) -> SimpleNamespace:
        payload: Dict[str, Any] = {
            "model": self._get_models_to_try()[0],
            "input": _to_input_items(messages),
            "max_output_tokens": max_tokens,
            "temperature": XAI_TEMPERATURE,
            "store": False,
        }
        if tools:
            payload["tools"] = [{"type": "function", **tool["function"]} for tool in tools]
        body = await asyncio.to_thread(
            post_xai_json, "responses", self.api_key, XAI_CHAT_TIMEOUT, json=payload
        )
        completion = _to_completion(body)
        if completion.reasoning and completion.choices[0].message.tool_calls:
            messages[-1][REASONING_KEY] = completion.reasoning
        return completion

    async def generate_response(self, message: str, context: Optional[List[Dict]] = None) -> str:
        with fallback_turn():
            return await super().generate_response(message, context)

    async def generate_response_with_tools(self, message: str, *args: Any, **kwargs: Any) -> Tuple[str, List[Dict[str, Any]]]:
        with fallback_turn():
            return await super().generate_response_with_tools(message, *args, **kwargs)

    async def _request_completion(
        self, messages: List[Dict], max_tokens: int, tools: Optional[List], executed: List[Dict[str, Any]]
    ) -> SimpleNamespace:
        turn = active_turn()
        if turn is None or not self.fallback_providers:
            return await super()._request_completion(messages, max_tokens, tools, executed)
        if not turn.prompt:
            turn.prompt = [dict(message) for message in messages]
        while True:
            name, provider = self._active_provider(turn)
            try:
                return await self._complete_with(turn, name, provider, messages, max_tokens, tools, executed)
            except Exception as error:
                if turn.provider_index < 0 and not isinstance(error, ProviderError):
                    raise
                if turn.provider_index + 1 >= len(self.fallback_providers):
                    raise
                reason = classify_error(error)
                turn.provider_index += 1
                hand_off(turn, messages, executed)
                next_name, next_provider = self._active_provider(turn)
                logger.warning(f"{name} chat error ({reason}), falling back to {next_name}: {error}")
                record_provider_fallback(next_name, next_provider._get_models_to_try()[0], reason)

    def _active_provider(self, turn: FallbackTurn) -> FallbackProvider:
        if turn.provider_index < 0:
            return XAI_PROVIDER, self
        return self.fallback_providers[turn.provider_index]

    async def _complete_with(
        self,
        turn: FallbackTurn,
        name: str,
        provider: BaseChatbot,
        messages: List[Dict],
        max_tokens: int,
        tools: Optional[List],
        executed: List[Dict[str, Any]],
    ) -> SimpleNamespace:
        if provider is self:
            completion = await self._make_api_request(messages, max_tokens=max_tokens, tools=tools)
        else:
            response = await provider._make_api_request(
                messages, max_tokens=max_tokens, tools=remaining_tools(turn, tools)
            )
            completion = drop_completed_actions(provider, normalize_completion(provider, response))
        return require_content(completion, name, executed)

    async def _auto_enter_voice_if_needed(self, *args: Any, **kwargs: Any) -> None:
        if not is_completed("EnterChannel"):
            await super()._auto_enter_voice_if_needed(*args, **kwargs)

    def _extract_tool_calls(self, choice: SimpleNamespace) -> List[Any]:
        return choice.message.tool_calls

    def _extract_choice_content(self, choice: SimpleNamespace) -> str:
        return choice.message.content


class UnavailableChatbot:
    def __init__(self) -> None:
        self.bot = None
        self.music_bot = None
        self.memory_manager = None

    async def generate_response(self, message: str, context: Optional[List[Dict]] = None) -> str:
        record_error("missing_key")
        return UNAVAILABLE_REPLY

    async def generate_response_with_tools(
        self, message: str, *args: Any, **kwargs: Any
    ) -> Tuple[str, List[Dict[str, Any]]]:
        record_error("missing_key")
        return UNAVAILABLE_REPLY, []
