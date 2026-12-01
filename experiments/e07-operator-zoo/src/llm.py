"""Async SGLang client with exact token/cache/wall-time accounting and logprob extraction."""
from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

DEFAULT_ENDPOINT = "http://127.0.0.1:30001/v1"
DEFAULT_MODEL = "qwen3.5-9b"

# Frozen cost weights
W_UNCACHED = 1.0
W_CACHED = 0.2
W_COMPLETION = 4.0


def weighted_token_cost(prompt_tokens: int, cached_tokens: int, completion_tokens: int) -> float:
    uncached = max(0, prompt_tokens - cached_tokens)
    return W_UNCACHED * uncached + W_CACHED * cached_tokens + W_COMPLETION * completion_tokens


@dataclass
class LLMResponse:
    content: str
    reasoning_content: str
    finish_reason: str
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    c_tok: float
    elapsed_s: float
    logprobs_content: list[dict[str, Any]] | None = None
    retries: int = 0
    error: str | None = None


def extract_label_probs_from_logprobs(
    logprobs_content: list[dict[str, Any]] | None,
    valid_labels: list[str],
    search_after_tag: str | None = None,
) -> tuple[dict[str, float], float, int]:
    """Extract normalized probabilities over valid_labels from SGLang top_logprobs.

    Returns:
      probs: dict[label -> normalized probability summing to 1.0, or uniform if mass=0]
      valid_mass: sum of raw probabilities of valid_labels at the matched token position
      pos_idx: token index where match was found (-1 if not found)
    """
    if not logprobs_content:
        u = 1.0 / len(valid_labels)
        return {k: u for k in valid_labels}, 0.0, -1

    label_norm = {lbl.strip().upper(): lbl for lbl in valid_labels}
    # Find the token position: if search_after_tag is given (e.g. "<answer>"), look after '>'
    start_idx = 0
    if search_after_tag:
        acc = ""
        for idx, tok_obj in enumerate(logprobs_content):
            acc += tok_obj.get("token", "")
            if search_after_tag in acc:
                start_idx = idx + 1
                break

    # Scan from start_idx for the first token whose top_logprobs contain any valid label
    for idx in range(start_idx, len(logprobs_content)):
        tok_obj = logprobs_content[idx]
        top_lps = tok_obj.get("top_logprobs") or []
        raw_probs: dict[str, float] = {lbl: 0.0 for lbl in valid_labels}
        found_any = False
        for item in top_lps:
            t_str = (item.get("token") or "").strip().upper()
            if t_str in label_norm:
                orig = label_norm[t_str]
                raw_probs[orig] += math.exp(float(item["logprob"]))
                found_any = True
        if found_any:
            mass = sum(raw_probs.values())
            if mass > 0:
                return {k: v / mass for k, v in raw_probs.items()}, mass, idx

    # Fallback: scan entire sequence from start
    if start_idx > 0:
        for idx in range(0, start_idx):
            tok_obj = logprobs_content[idx]
            top_lps = tok_obj.get("top_logprobs") or []
            raw_probs = {lbl: 0.0 for lbl in valid_labels}
            found_any = False
            for item in top_lps:
                t_str = (item.get("token") or "").strip().upper()
                if t_str in label_norm:
                    orig = label_norm[t_str]
                    raw_probs[orig] += math.exp(float(item["logprob"]))
                    found_any = True
            if found_any:
                mass = sum(raw_probs.values())
                if mass > 0:
                    return {k: v / mass for k, v in raw_probs.items()}, mass, idx

    u = 1.0 / len(valid_labels)
    return {k: u for k in valid_labels}, 0.0, -1


class SGLangClient:
    def __init__(
        self,
        base_url: str = DEFAULT_ENDPOINT,
        model: str = DEFAULT_MODEL,
        concurrency: int = 32,
        timeout_s: float = 120.0,
        max_retries: int = 1,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.root_url = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        self.model = model
        self.concurrency = concurrency
        self.max_retries = max_retries
        self._sem = asyncio.Semaphore(concurrency)
        limits = httpx.Limits(max_connections=concurrency + 16, max_keepalive_connections=concurrency + 8)
        self._client = httpx.AsyncClient(timeout=timeout_s, limits=limits, trust_env=False)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "SGLangClient":
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.aclose()

    async def flush_cache(self) -> bool:
        try:
            r = await self._client.post(f"{self.root_url}/flush_cache")
            return r.status_code == 200
        except Exception:
            return False

    async def chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 16,
        temperature: float = 0.0,
        enable_thinking: bool = False,
        logprobs: bool = True,
        top_logprobs: int = 20,
        extra_body: dict[str, Any] | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        if logprobs and not enable_thinking:
            payload["logprobs"] = True
            payload["top_logprobs"] = top_logprobs
        if extra_body:
            payload.update(extra_body)

        last_err: str | None = None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                async with self._sem:
                    resp = await self._client.post(f"{self.base_url}/chat/completions", json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                elapsed = time.perf_counter() - t0
                choice = data["choices"][0]
                msg = choice.get("message") or {}
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning_content") or ""
                finish_reason = choice.get("finish_reason") or ""
                usage = data.get("usage") or {}
                pt = int(usage.get("prompt_tokens") or 0)
                ct = int(usage.get("completion_tokens") or 0)
                ptd = usage.get("prompt_tokens_details") or {}
                cached = int(ptd.get("cached_tokens") or 0)
                lp_content = None
                if choice.get("logprobs") and choice["logprobs"].get("content"):
                    lp_content = choice["logprobs"]["content"]
                return LLMResponse(
                    content=content,
                    reasoning_content=reasoning,
                    finish_reason=finish_reason,
                    prompt_tokens=pt,
                    cached_tokens=cached,
                    completion_tokens=ct,
                    c_tok=weighted_token_cost(pt, cached, ct),
                    elapsed_s=elapsed,
                    logprobs_content=lp_content,
                    retries=attempt,
                    error=None,
                )
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
                if attempt < self.max_retries:
                    await asyncio.sleep(0.5 * (attempt + 1))

        return LLMResponse(
            content="",
            reasoning_content="",
            finish_reason="error",
            prompt_tokens=0,
            cached_tokens=0,
            completion_tokens=0,
            c_tok=0.0,
            elapsed_s=0.0,
            logprobs_content=None,
            retries=self.max_retries,
            error=last_err,
        )

    async def chat_batch(
        self,
        items: list[list[dict[str, str]]],
        **kwargs: Any,
    ) -> tuple[list[LLMResponse], float]:
        t0 = time.perf_counter()
        tasks = [self.chat(msgs, **kwargs) for msgs in items]
        results = await asyncio.gather(*tasks)
        wall_s = time.perf_counter() - t0
        return results, wall_s
