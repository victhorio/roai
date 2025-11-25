# Rust OpenAI Client Spec

## Goals
- Provide a small async Rust crate (Tokio + reqwest) that talks to OpenAI's `POST /v1/responses` endpoint without relying on OpenAI-managed conversation storage.
- Support both regular responses (`generate`) and streamed responses (`stream`) that emit incremental text but still return a fully parsed `Response`.
- Normalize OpenAI payloads into our own structs (content, reasoning snippets, tool call metadata, usage & cost) so callers never couple to OpenAI’s raw JSON.
- Accurately parse token usage and expose a `dollar_cost()` helper using per-model pricing.
- Prepared for future tool-call support but no actual tool invocation wiring is required right now.

## Model Configuration
- `Model` struct owns:
  - `model_id`: limited to the OpenAI IDs from `python-spec` (`gpt-4.1`, `gpt-5-nano`, `gpt-5-mini`, `gpt-5`, `gpt-5.1`).
  - `api_key`: provided explicitly or via `OPENAI_API_KEY` env var; constructor errors if empty.
  - `reasoning_effort`: enum `{None, Low, Medium, High}` (default Low) sent as `{"reasoning":{"effort":...}}`.
  - `max_output_tokens`: default `16_384`; validated to be >= 1.
  - `http_client`: callers pass a `reqwest::Client`; we do not own the transport lifecycle.
  - Optional request `timeout` (default 60 seconds).

## Message & Usage Types
- Message enum mirrors the Python shapes so conversation history is round-trippable:
  - `Content { role: System|User|Assistant, text: String }`
  - `Reasoning { encrypted_content: String, content: Option<String> }` (content stays empty; encrypted blob is what matters for context replay).
  - `ToolCall { call_id: String, name: String, args_json: String, parsed_args: Option<Value> }`
  - `ToolResult { call_id: String, output: String }`
- `Usage { input_tokens, output_tokens, input_tokens_cached, output_tokens_reasoning }`.
- Implement a lightweight cache per message (e.g., HashMap keyed by provider `"openai"`) so we do not rebuild payload fragments every time the same conversation history is reused.

## Response Struct
- `Response` captures:
  - `model_id` we asked for and `model_api_id` Echoed by OpenAI (includes version suffix).
  - `messages`: ordered list of `Message` objects returned in the response (content, reasoning, tool calls). Order must match OpenAI output order to allow chat history reuse.
  - Convenience handles: `content: Option<Content>` (the assistant text block if present) and `tool_calls: Vec<ToolCall>` gathered from `messages`.
  - `usage: Usage`.
  - `dollar_cost(&self) -> f64` uses `self.model_id` and the parsed usage.
- Structured output parsing from the Python sample is intentionally **not** implemented; regular JSON/text responses only.

## Building Requests
- `input` field is a Vec of provider payload dictionaries produced by `_transform_message_to_payload` logic:
  - Content → `{"type":"message","role":role,"content":text}`
  - Reasoning → `{"type":"reasoning","encrypted_content":..., "summary":[]}`
  - ToolCall → `{"type":"function_call",...}`
  - ToolResult → `{"type":"function_call_output",...}`
- Static payload scaffolding:
  ```json
  {
    "model": "<model_id>",
    "input": [...],
    "max_output_tokens": <limit>,
    "reasoning": {"effort": "<effort>"},
    "store": false,
    "include": ["reasoning.encrypted_content"]
  }
  ```
- Tools/tool-choice flags exist but can stay unimplemented (future work).

## `generate` (non-streaming)
- Sends a regular JSON POST with the payload above.
- On non-2xx: log the response body (if JSON) for debugging and bubble up the HTTP error.
- On success:
  1. Validate that `model`, `output`, and `usage` keys exist.
  2. Convert `usage` into our struct, taking nested `input_tokens_details.cached_tokens` and `output_tokens_details.reasoning_tokens`.
  3. Iterate `output` array:
     - `type=="message"`: expect a single content block containing `text`. Build a `Content { role:"assistant", text }`.
     - `type=="function_call"`: create a `ToolCall`.
     - `type=="reasoning"`: capture encrypted content.
     - Any other type ⇒ error.
  4. Package everything into `Response`.
- Caller appends `response.messages` back into their running message history when they want threaded conversations (matching `_test_script` flow).

## `stream`
- Use `reqwest::Client::post` + `.send()` with `.bytes_stream()` (or SSE helper) to consume the streaming response.
- Payload equals the non-streaming version with `"stream": true`.
- Parse Server-Sent Event lines:
  - Ignore keep-alive blanks and lines starting with `event:`.
  - Expect `data: ...` JSON payloads; parse into `type` + payload.
  - Handle events:
    - `response.output_text.delta`: yield text delta slices (`String`).
    - `response.output_item.done`: ignore for now unless we later support early tool call emission.
    - `response.completed`: contains a final `response` object; parse it like `generate()` and yield the full `Response`.
    - `response.failed`, `response.incomplete`, `response.refusal.done`, `error`: stop and return an error formatted like the Python helper.
- Streaming API should therefore return an async stream (`impl Stream<Item = StreamEvent>`) where `StreamEvent` can be:
  - `Delta(String)`
  - `Finished(Response)`
  - (Optional placeholder for future tool-call notifications)
- Callers can render text as it arrives while still receiving the canonical `Response` at the end to compute usage and dollars.

## Usage & Cost Computation
- Pricing table (USD per 1M tokens):  
  - `gpt-4.1`: in 2.00, cached 0.50, out 8.00  
  - `gpt-5-nano`: in 0.05, cached 0.005, out 0.40  
  - `gpt-5-mini`: in 0.25, cached 0.025, out 2.00  
  - `gpt-5`: in 1.25, cached 0.125, out 10.00  
  - `gpt-5.1`: in 1.25, cached 0.125, out 10.00
- `dollar_cost = ((input_tokens - cached)*in_rate + cached*cached_rate + output_tokens*out_rate)/1_000_000`.
- Expose both raw usage numbers and the computed float so CLI/tests can print per-call and cumulative costs (mirrors `_test_script.py`).

## Debug Support
- Optional `debug` boolean prints the outgoing payload and parsed response using `serde_json::to_string_pretty`. Only active when requested.
- On HTTP errors print the error payload (best-effort) before returning the error upstream.

## Out of Scope / Future Work
- Structured output schema enforcement (the Python demo uses Pydantic; we purposely omit it).
- Tool calling execution / parallel tool calls (spec only requires the plumbing to keep conversation history consistent).
- Multi-provider abstractions or payload cache invalidation beyond OpenAI.

## Reference Flows (from `_test_script.py`)
- Simple single-shot reply with custom system prompt.
- Threaded conversation: append `Response.messages` to history and continue asking follow-up questions.
- Tool-calling demo shows how future work would feed `ToolResult` back into the model; helpful to ensure message transformation supports those variants even though execution is not implemented yet.
- Aggregating `Response.dollar_cost()` across multiple runs to print total spend.
