"""Concentrate AI API client with retry logic and streaming support."""

import json
import time

import httpx

BASE_URL = "https://api.concentrate.ai/v1"

# Pricing estimates (per 1K tokens) for cost tracking
MODEL_PRICING = {
    "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
    "claude-sonnet-4-5": {"input": 0.003, "output": 0.015},
    "llama-3.3-70b-instruct": {"input": 0.00029, "output": 0.00225},
}

ORACLE_SYSTEM_PROMPT = """You are an intent classifier. Given a user query, classify it into exactly one of these categories:
- coding: Programming tasks, debugging, code generation, technical implementation
- reasoning: Complex analysis, system design, architectural decisions, deep explanations
- chat: Casual conversation, simple Q&A, greetings, jokes
- summarization: Condensing content, extracting key points, TLDRs

Respond with ONLY a JSON object in this exact format (no markdown, no explanation):
{"intent": "<category_name>", "tier": <tier_number>}

Where tier is: 1 for chat/summarization, 2 for coding/reasoning.

If the query doesn't fit any category well, pick the closest match."""


class ConcentrateClient:
    """Reliable client for the Concentrate AI API with retry and failover."""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.client = httpx.Client(
            base_url=BASE_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            timeout=60.0,
        )
        self.session_usage = {
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_cost": 0.0,
            "claude_only_cost": 0.0,
            "requests": 0,
        }

    def _retry_request(self, method: str, url: str, **kwargs) -> httpx.Response:
        """Execute a request with exponential backoff retry on 429/5xx errors."""
        max_retries = 3
        response = None
        for attempt in range(max_retries + 1):
            try:
                response = self.client.request(method, url, **kwargs)
                if response.status_code in (429, 503) and attempt < max_retries:
                    time.sleep(2 ** attempt)
                    continue
                response.raise_for_status()
                return response
            except httpx.HTTPStatusError:
                if attempt < max_retries and response is not None and response.status_code >= 500:
                    time.sleep(2 ** attempt)
                    continue
                raise
            except httpx.ConnectError:
                if attempt < max_retries:
                    time.sleep(2 ** attempt)
                    continue
                raise

    def chat(self, model: str, messages: list[dict], stream: bool = True):
        """Send a response request via the Concentrate /v1/responses/ endpoint."""
        # Convert messages list to the input format expected by the Responses API
        input_value = self._messages_to_input(messages)

        payload = {
            "model": model,
            "input": input_value,
            "stream": stream,
        }

        if stream:
            return self._stream_chat(model, payload)
        else:
            return self._sync_chat(model, payload)

    @staticmethod
    def _messages_to_input(messages: list[dict]):
        """Convert OpenAI-style messages to Concentrate input format."""
        # Single user message -> use string input
        if len(messages) == 1 and messages[0]["role"] == "user":
            return messages[0]["content"]
        # Multiple messages -> pass as array
        return messages

    def _sync_chat(self, model: str, payload: dict) -> dict:
        """Non-streaming response request."""
        response = self._retry_request("POST", "/responses/", json=payload)
        data = response.json()

        usage = data.get("usage", {})
        self._track_usage(model, usage)

        content = self._extract_output_text(data)
        return {"content": content, "usage": usage}

    @staticmethod
    def _extract_output_text(data: dict) -> str:
        """Extract text content from the Concentrate Responses API output."""
        output = data.get("output", [])
        parts = []
        for item in output:
            if item.get("type") == "message":
                for block in item.get("content", []):
                    if block.get("type") == "output_text":
                        parts.append(block.get("text", ""))
                    elif isinstance(block, str):
                        parts.append(block)
            elif isinstance(item, str):
                parts.append(item)
        if parts:
            return "\n".join(parts)
        # Fallback: try common alternative shapes
        if isinstance(output, str):
            return output
        return data.get("output_text", str(output))

    def _stream_chat(self, model: str, payload: dict):
        """Streaming response request. Yields content chunks."""
        input_tokens = 0
        output_tokens = 0
        collected = []

        with self.client.stream("POST", "/responses/", json=payload) as response:
            response.raise_for_status()
            # Parse SSE manually from raw text to avoid httpx iter_lines buffering issues
            buf = ""
            for text_chunk in response.iter_text():
                buf += text_chunk
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    line = line.rstrip("\r")

                    if not line or line.startswith("event:"):
                        continue

                    if not line.startswith("data:"):
                        continue

                    # Handle both "data: {...}" and "data:{...}"
                    data_str = line[5:].lstrip()
                    if data_str == "[DONE]":
                        break

                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    chunk_type = chunk.get("type", "")

                    # Text delta — the actual streamed content
                    if chunk_type == "response.output_text.delta":
                        delta = chunk.get("delta", "")
                        if delta:
                            collected.append(delta)
                            yield delta

                    # response.completed carries usage under response.usage
                    elif chunk_type == "response.completed":
                        resp = chunk.get("response", {})
                        usage = resp.get("usage", {})
                        input_tokens = usage.get("input_tokens", 0)
                        output_tokens = usage.get("output_tokens", 0)

        # Estimate tokens if not provided by API
        if output_tokens == 0:
            full_text = "".join(collected)
            output_tokens = len(full_text) // 4
            input_tokens = max(input_tokens, 50)

        self._track_usage(model, {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        })

    def classify_intent(self, query: str) -> dict:
        """Use the Teacher Model (Claude) to classify an ambiguous query."""
        messages = [
            {"role": "system", "content": ORACLE_SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ]
        result = self.chat(
            model="claude-sonnet-4-5",
            messages=messages,
            stream=False,
        )

        try:
            content = result["content"].strip()
            if content.startswith("```"):
                content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
            classification = json.loads(content)
            return classification
        except (json.JSONDecodeError, KeyError):
            return {"intent": "chat", "tier": 1}

    def _track_usage(self, model: str, usage: dict):
        """Track token usage and cost for the session."""
        input_tokens = usage.get("input_tokens", usage.get("prompt_tokens", 0))
        output_tokens = usage.get("output_tokens", usage.get("completion_tokens", 0))

        self.session_usage["total_input_tokens"] += input_tokens
        self.session_usage["total_output_tokens"] += output_tokens
        self.session_usage["requests"] += 1

        pricing = MODEL_PRICING.get(model, MODEL_PRICING["gpt-4o-mini"])
        cost = (input_tokens / 1000 * pricing["input"]) + (output_tokens / 1000 * pricing["output"])
        self.session_usage["total_cost"] += cost

        claude_pricing = MODEL_PRICING["claude-sonnet-4-5"]
        claude_cost = (input_tokens / 1000 * claude_pricing["input"]) + (output_tokens / 1000 * claude_pricing["output"])
        self.session_usage["claude_only_cost"] += claude_cost

    def get_session_stats(self) -> dict:
        """Return session usage statistics."""
        stats = self.session_usage.copy()
        if stats["claude_only_cost"] > 0:
            stats["savings_pct"] = (1 - stats["total_cost"] / stats["claude_only_cost"]) * 100
        else:
            stats["savings_pct"] = 0.0
        return stats

    def refresh_model_registry(self) -> dict:
        """Fetch the live model catalog from Concentrate AI and update MODEL_PRICING."""
        try:
            response = self._retry_request("GET", "/models")
            data = response.json()
            registry = {}

            for model in data.get("data", []):
                slug = model.get("slug", "")
                if not slug:
                    continue

                providers = model.get("providers", {})
                if not providers:
                    continue

                # Use the first provider's pricing
                provider = next(iter(providers.values()))
                input_pricing = provider.get("input", {})
                output_pricing = provider.get("output", {})

                input_price = input_pricing.get("price", {}).get("USD", 0)
                input_units = input_pricing.get("units", 1_000_000)
                output_price = output_pricing.get("price", {}).get("USD", 0)
                output_units = output_pricing.get("units", 1_000_000)

                # Convert from per-unit to per-1K tokens
                cost_input_1k = input_price / (input_units / 1000) if input_units else 0
                cost_output_1k = output_price / (output_units / 1000) if output_units else 0

                MODEL_PRICING[slug] = {"input": cost_input_1k, "output": cost_output_1k}

                registry[slug] = {
                    "name": model.get("name", slug),
                    "context_window": model.get("context_window"),
                    "max_output_tokens": model.get("max_output_tokens"),
                    "supports": model.get("supports", {}),
                }

            return registry
        except Exception:
            return {}

    def close(self):
        """Close the HTTP client."""
        self.client.close()
