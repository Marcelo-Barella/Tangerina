import asyncio
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

from chatbot.model_helper import BaseChatbot
from chatbot.xai_config import post_xai_json, xai_setting
from features.voice_perf import record_error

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


def _to_completion(body: Dict[str, Any]) -> SimpleNamespace:
    if body.get("error"):
        raise RuntimeError(f"xAI /responses failed: {body['error']}")
    texts: List[str] = []
    reasoning: List[Dict[str, Any]] = []
    tool_calls: List[SimpleNamespace] = []
    for item in body.get("output") or []:
        if item.get("type") == "function_call":
            tool_calls.append(
                SimpleNamespace(
                    id=item.get("call_id"),
                    function=SimpleNamespace(
                        name=item.get("name"), arguments=item.get("arguments") or "{}"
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
