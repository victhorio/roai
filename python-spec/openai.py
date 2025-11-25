import json
import os
from typing import Any, AsyncIterator, Generic, TypeVar

from attrs import define
from httpx import AsyncClient
from pydantic import BaseModel
from typing_extensions import Literal

from message import (
    Content,
    Message,
    ModelID,
    Reasoning,
    ToolCall,
    ToolResult,
    Usage,
)
from tool import Tool

ToolChoice = Literal["none", "auto", "required"]

DEFAULT_MAX_OUTPUT_TOKENS = 16_384
DEFAULT_TIMEOUT = 60

StructuredModelT = TypeVar("StructuredModelT", bound=BaseModel)


@define
class Response(Generic[StructuredModelT]):
    """
    A normalized Response object for Model's `generate` results, containing all relevant details
    of the model response.
    """

    model: "Model"
    """The model used when making the request."""

    model_api_id: str
    """The model ID returned by the API. Usually includes a date-based variant specifier."""

    usage: Usage
    """Object including token usage information."""

    # we include all the different components of the response (content, reasoning, tool calls) in
    # the exact order we received them since this will be reused repetedly throughout a given
    # conversation thread.
    messages: list[Message]
    """The (potentially multiple) messages that make up this response."""

    content: Content | None
    """The content object present in `messages`, if available."""

    structured_output: StructuredModelT | None
    """If this was a structured output request, this is the parsed PyDantic version of the content."""

    tool_calls: list[ToolCall]
    """The tool call entries present in `messages`. May be empty."""

    @property
    def dollar_cost(self) -> float:
        """The dollar cost of generating this response."""

        return self.model.dollar_cost(self.usage)


class Model:
    def __init__(
        self,
        model_id: ModelID,
        reasoning_effort: Literal["none", "low", "medium", "high"] = "low",
        api_key: str | None = None,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    ):
        if model_id not in _OPENAI_MODEL_IDS:
            raise ValueError(
                f"received model_id `{model_id}`, but expected one of {_OPENAI_MODEL_IDS}"
            )
        if reasoning_effort not in ("none", "low", "medium", "high"):
            raise ValueError(f"received invalid reasoning_effort `{reasoning_effort}`")
        if max_output_tokens < 1:
            raise ValueError(
                f"received max_output_tokens `{max_output_tokens}`, expected >= 1"
            )

        self.model_id = model_id
        self.max_output_tokens = max_output_tokens
        self.reasoning_effort = reasoning_effort
        self.api_key: str = api_key or os.getenv("OPENAI_API_KEY", "")
        if not self.api_key:
            raise ValueError("either pass api_key or set OPENAI_API_KEY in env")

    async def stream(
        self,
        messages: list[Message],
        *,
        client: AsyncClient,
        max_output_tokens: int | None = None,
        tools: list[Tool] | None = None,
        tool_choice: ToolChoice | None = None,
        parallel_tool_calls: bool = False,
        timeout: int = DEFAULT_TIMEOUT,
        debug: bool = False,
    ) -> AsyncIterator[str | ToolCall | Response]:
        """
        Yields:
        - text deltas as strings as soon as they happen
        - tool calls as soon as they are completed
        - the final parsed response as the last item
        """

        max_output_tokens = max_output_tokens or self.max_output_tokens

        payload = {
            "input": [_transform_message_to_payload(m) for m in messages],
            "model": self.model_id,
            "max_output_tokens": max_output_tokens,
            "reasoning": {"effort": self.reasoning_effort},
            # NOTE: We do not want to rely on OpenAI for storing any messages. However, since
            #       we are not allowed to have the reasoning content, and OpenAI reasoning models
            #       keep their reasoning as part of their context, we need to ask for the API to
            #       include encrypted reasoning content in their response. This means we'll be
            #       able to store it and reuse it later.
            "store": False,
            "include": [
                "reasoning.encrypted_content",
            ],
            "stream": True,
        }

        if tools:
            payload["tools"] = [_parse_tool(tool) for tool in tools]
            payload["parallel_tool_calls"] = parallel_tool_calls
            if tool_choice:
                payload["tool_choice"] = tool_choice

        if debug:
            import pprint

            print("--- Sent payload to OpenAI ---")
            pprint.pp(payload, width=110)
            print("------------------------------")

        async with client.stream(
            "POST",
            _OPENAI_GENERATION_URL,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            json=payload,
            timeout=timeout,
        ) as response:
            if not response.is_success:
                print("\033[31;1mERROR:\033[0m: API returned an error")
                try:
                    import pprint

                    pprint.pp(response.json(), width=110)
                except Exception:
                    pass
                response.raise_for_status()

            async for line in response.aiter_lines():
                if debug:
                    print("-- line --")
                    print(line)
                    print("-- ---- --")

                if not line or line.startswith("event:"):
                    continue

                if not line.startswith("data: "):
                    raise AssertionError(
                        "expected all lines to start with `data:` at this point"
                    )

                data = json.loads(line.replace("data: ", ""))
                event_type = data["type"]

                if event_type == "response.output_text.delta":
                    yield data["delta"]
                elif event_type == "response.output_item.done":
                    # we want to yield tool calls early so the caller can print them out
                    if data["item"]["type"] == "function_call":
                        yield ToolCall(
                            call_id=data["item"]["call_id"],
                            name=data["item"]["name"],
                            args=data["item"]["arguments"],
                        )
                elif event_type in _OPENAI_STREAM_EVENT_TYPES:
                    raise RuntimeError(_format_stream_error(event_type, data))
                elif event_type == "response.completed":
                    yield self._parse_response(data["response"], structure=None)

    async def generate(
        self,
        messages: list[Message],
        *,
        client: AsyncClient,
        max_output_tokens: int | None = None,
        structured_output: type[StructuredModelT] | None = None,
        tools: list[Tool] | None = None,
        tool_choice: ToolChoice | None = None,
        parallel_tool_calls: bool = False,
        timeout: int = DEFAULT_TIMEOUT,
        debug: bool = False,
    ) -> Response[StructuredModelT]:
        max_output_tokens = max_output_tokens or self.max_output_tokens

        payload = {
            "input": [_transform_message_to_payload(m) for m in messages],
            "model": self.model_id,
            "max_output_tokens": max_output_tokens,
            "reasoning": {"effort": self.reasoning_effort},
            # NOTE: We do not want to rely on OpenAI for storing any messages. However, since
            #       we are not allowed to have the reasoning content, and OpenAI reasoning models
            #       keep their reasoning as part of their context, we need to ask for the API to
            #       include encrypted reasoning content in their response. This means we'll be
            #       able to store it and reuse it later.
            "store": False,
            "include": [
                "reasoning.encrypted_content",
            ],
        }

        if structured_output:
            payload["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": structured_output.__name__,
                    "strict": True,
                    "schema": structured_output.model_json_schema(),
                }
            }

        if tools:
            payload["tools"] = [_parse_tool(tool) for tool in tools]
            payload["parallel_tool_calls"] = parallel_tool_calls
            if tool_choice:
                payload["tool_choice"] = tool_choice

        if debug:
            import pprint

            print("--- Sent payload to OpenAI ---")
            pprint.pp(payload, width=110)
            print("------------------------------")

        response = await client.post(
            _OPENAI_GENERATION_URL,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            json=payload,
            timeout=timeout,
        )

        if debug:
            import pprint

            print("--- Returned payload from OpenAI ---")
            pprint.pp(response.json(), width=110)
            print("------------------------------------")

        if not response.is_success:
            print("\033[31;1mERROR:\033[0m: API returned an error")
            try:
                import pprint

                pprint.pp(response.json(), width=110)
            except Exception:
                pass
            response.raise_for_status()

        return self._parse_response(response.json(), structure=structured_output)

    def _parse_response(
        self,
        r: dict[str, Any],
        structure: type[StructuredModelT] | None,
    ) -> Response[StructuredModelT]:
        """
        Transforms the OpenAI returned payload into an ag normalized Response object.
        """

        required_keys = ("model", "output", "usage")
        for key in required_keys:
            if key not in r:
                raise AssertionError(f"response does not contain a `{key}` key")

        usage_raw = r["usage"]
        usage = Usage(
            input_tokens=usage_raw["input_tokens"],
            output_tokens=usage_raw["output_tokens"],
            input_tokens_cached=usage_raw["input_tokens_details"]["cached_tokens"],
            output_tokens_reasoning=usage_raw["output_tokens_details"][
                "reasoning_tokens"
            ],
        )

        messages: list[Message] = list()
        messages_content: Content | None = None
        messages_tool_calls: list[ToolCall] = list()

        for output_item in r["output"]:
            if output_item["type"] == "message":
                # i only expect a single message per response, so if we've already parsed content
                # into `messages_content` this is unexpected
                if messages_content is not None:
                    raise AssertionError(
                        "unexpectedly found response with multiple messages"
                    )

                # messages will have a list of content items, but i'm only expecting them to have
                # a single item for us to parse
                content_list: list[dict[str, Any]] = output_item["content"]
                if len(content_list) > 1:
                    raise AssertionError(
                        "unexpectedly found message with multiple content blocks"
                    )

                # i'm further expecting this item to always have a valid/non-empty text field
                content_item = content_list[0]
                content_text = content_item.get("text", "")
                if not content_item.get("text", ""):
                    raise AssertionError(
                        "unexpectedly found message content without text"
                    )

                messages_content = Content(
                    role="assistant",
                    text=content_text,
                )
                messages.append(messages_content)

            elif output_item["type"] == "function_call":
                tool_call = ToolCall(
                    call_id=output_item["call_id"],
                    name=output_item["name"],
                    args=output_item["arguments"],
                )

                messages.append(tool_call)
                messages_tool_calls.append(tool_call)

            elif output_item["type"] == "reasoning":
                reasoning = Reasoning(
                    encrypted_content=output_item["encrypted_content"]
                )

                messages.append(reasoning)
            else:
                raise AssertionError(
                    f"unexpected/unhandled message type in response: {output_item}"
                )

        structured_output = None
        if structure:
            if not messages_content:
                raise AssertionError(
                    "a structured_output response generated no content"
                )

            structured_output = structure.model_validate_json(messages_content.text)

        return Response(
            model=self,
            model_api_id=r["model"],
            usage=usage,
            messages=messages,
            content=messages_content,
            tool_calls=messages_tool_calls,
            structured_output=structured_output,
        )

    def dollar_cost(self, usage: Usage) -> float:
        """Returns the dollar cost of a call given token usage information."""

        assert self.model_id in _MODEL_COSTS, f"Unknown `model`: {self.model_id}"
        in_rate, cin_rate, out_rate = _MODEL_COSTS[self.model_id]
        in_cost = (usage.input_tokens - usage.input_tokens_cached) * in_rate
        cin_cost = usage.input_tokens_cached * cin_rate
        out_cost = usage.output_tokens * out_rate
        return (in_cost + cin_cost + out_cost) / 1e6


def _parse_tool(tool: Tool) -> dict[str, object]:
    # TODO: let's have some caching not to reparse it everytime?
    spec_schema = tool.spec.model_json_schema()

    return {
        "name": spec_schema["title"],
        "description": spec_schema["description"],
        "parameters": {
            "type": "object",
            "properties": spec_schema["properties"],
            "required": spec_schema["required"],
            "additionalProperties": False,
        },
        "strict": True,
        "type": "function",
    }


def _format_stream_error(event_type: str, data: dict[str, Any]) -> str:
    assert event_type in _OPENAI_STREAM_EVENT_TYPES

    if event_type == "response.failed":
        error_message = data.get("error", {}).get("message", "ag: unknown error")
        return f"response.failed: {error_message}"
    if event_type == "response.incomplete":
        incomplete_details = data.get("incomplete_details", {}).get(
            "reason", "ag: unknown reason"
        )
        return f"response.incomplete: {incomplete_details}"
    if event_type == "response.refusal.done":
        refusal = data.get("refusal", "ag: unknown refusal")
        return f"response.refusal.done: {refusal}"
    if event_type == "error":
        message = data.get("message", "ag: unknown error")
        return f"error: {message}"

    assert False, "unreachable"


def _transform_message_to_payload(msg: Message) -> dict[str, object]:
    payload: dict[str, object]

    # make sure that we don't need to recompute the payload for this message
    if payload := msg._provider_payload_cache.get(_OPENAI_PROVIDER_ID, dict()):
        return payload

    if isinstance(msg, Content):
        # we need explicit typing here to make it clear to the parser that we do not
        # need this to be inferred as dict[str, str]
        parsed: dict[str, object] = {
            "type": "message",
            "role": msg.role,
            "content": msg.text,
        }
    elif isinstance(msg, Reasoning):
        parsed = {
            "type": "reasoning",
            "encrypted_content": msg.encrypted_content,
            # we need to include the summary field with an empty list even when we're not using
            # reasoning summaries for API compability
            "summary": list(),
        }
    elif isinstance(msg, ToolCall):
        parsed = {
            "type": "function_call",
            "call_id": msg.call_id,
            "name": msg.name,
            "arguments": msg.args,
        }
    elif isinstance(msg, ToolResult):
        parsed = {
            "type": "function_call_output",
            "call_id": msg.call_id,
            "output": msg.result,
        }
    else:
        # this branch should be greyed out by the LSP due to exhaustive match
        raise ValueError(f"received invalid message type: {type(msg)}")

    msg._provider_payload_cache[_OPENAI_PROVIDER_ID] = parsed
    return parsed


_OPENAI_PROVIDER_ID = "openai"
_OPENAI_GENERATION_URL = "https://api.openai.com/v1/responses"
_OPENAI_MODEL_IDS: list[ModelID] = [
    "gpt-4.1",
    "gpt-5-nano",
    "gpt-5-mini",
    "gpt-5",
    "gpt-5.1",
]

_OPENAI_STREAM_EVENT_TYPES: tuple[str, ...] = (
    "response.failed",
    "response.incomplete",
    "response.refusal.done",
    "error",
)


# TODO: add cache WRITE costs
# TODO: add variable cost when input tokens >= 200k (gemini/claude)
# Model ID -> (Input cost, Cached input cost, Output cost) per 1M tokens
_MODEL_COSTS: dict[ModelID, tuple[float, float, float]] = {
    "gpt-4.1": (2.00, 0.50, 8.00),
    "gpt-5-nano": (0.05, 0.005, 0.40),
    "gpt-5-mini": (0.25, 0.025, 2.00),
    "gpt-5": (1.25, 0.125, 10.00),
    "gpt-5.1": (1.25, 0.125, 10.00),
    "claude-haiku-4-5": (1.00, 0.100, 5.00),
    "claude-sonnet-4-5": (3.00, 0.300, 15.00),
    "claude-opus-4-1": (15.00, 1.500, 75.00),
    "gemini-2.5-flash": (0.30, 0.030, 1.00),
    "gemini-2.5-pro": (1.25, 0.125, 10.00),
    "gemini-3-pro-preview": (2.00, 0.020, 12.00),
}
