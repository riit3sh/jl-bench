"""Closed-loop load test against any OpenAI-compatible /chat/completions endpoint.

`users` virtual users each send a request, wait for the full streamed reply,
then send the next, until `num_requests` are done. We time every request:
  TTFT  = time to first token (what a chat user feels as "lag")
  ITL   = average gap between later tokens (streaming smoothness)
  throughput = all output tokens / wall-clock time (what you pay for)
"""

from __future__ import annotations

import asyncio
import json
import random
import statistics
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

import httpx

# While waiting for the first token, only these mean "will never work" (bad request, auth, wrong model name).
# Anything else, including 404 ("not running yet" per the Jarvislabs docs), is retried until the deadline.
FATAL_STATUS = {400, 401, 403, 422}
FIRST_TOKEN_BACKOFF_S = 3.0
WORDS = (
    "gpu memory latency token batch cache kernel tensor model serve request queue cloud "
    "price budget stream context layer weight vector cluster region worker scale metric"
).split()


def make_prompt(input_tokens: int, rng: random.Random) -> str:
    # Each word is one token in common tokenizers (Qwen2.5: 384 words -> 389 tokens before the chat
    # template); the server's own count is recorded as prompt_tokens. Random words defeat the prefix cache.
    n = max(8, input_tokens)
    return "Summarize this: " + " ".join(rng.choice(WORDS) for _ in range(n))


@dataclass
class RequestResult:
    ok: bool
    ttft_s: Optional[float] = None
    latency_s: Optional[float] = None
    output_tokens: int = 0
    prompt_tokens: Optional[int] = None  # as counted by the server (usage), chat template included
    error: Optional[str] = None
    status: Optional[int] = None  # HTTP status of a failed request
    retry_after: Optional[str] = None  # Retry-After header sent with a 429


@dataclass
class LoadResult:
    users: int
    requests: int
    ok: int
    errors: int
    wall_s: float
    output_tokens: int
    output_tok_per_s: float
    prompt_tokens_mean: Optional[float]
    req_per_s: float
    ttft_p50_s: Optional[float]
    ttft_p95_s: Optional[float]
    itl_mean_ms: Optional[float]
    latency_p95_s: Optional[float]
    sample_errors: list = field(default_factory=list)
    rate_limited: int = 0  # HTTP 429s, also counted in errors
    retry_after: list = field(default_factory=list)  # distinct Retry-After values seen on 429s

    def to_dict(self) -> dict:
        return asdict(self)


def _pct(values: list, p: float) -> Optional[float]:
    if not values:
        return None
    values = sorted(values)
    k = (len(values) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


async def one_request(client, url, headers, model, prompt, max_tokens, ignore_eos, timeout) -> RequestResult:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if ignore_eos:
        body["ignore_eos"] = True  # vLLM/SGLang extension: always generate max_tokens
    start = time.perf_counter()
    first = None
    chunks = 0
    usage_tokens = None
    prompt_tokens = None
    try:
        async with client.stream("POST", url, json=body, headers=headers, timeout=timeout) as resp:
            if resp.status_code != 200:
                text = (await resp.aread()).decode(errors="replace")[:200]
                return RequestResult(ok=False, error=f"HTTP {resp.status_code}: {text}", status=resp.status_code,
                                     retry_after=resp.headers.get("retry-after"))
            async for line in resp.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                data = json.loads(line[6:])
                if data.get("error"):  # some gateways report failures inside a 200 stream
                    err = data["error"]
                    msg = err.get("message") if isinstance(err, dict) else data.get("message")
                    return RequestResult(ok=False, error=f"stream error: {msg or err}"[:200])
                if data.get("usage") and data["usage"].get("completion_tokens") is not None:
                    usage_tokens = data["usage"]["completion_tokens"]
                    prompt_tokens = data["usage"].get("prompt_tokens")
                for choice in data.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                        if first is None:
                            first = time.perf_counter()
                        chunks += 1
    except Exception as e:  # timeouts, resets
        return RequestResult(ok=False, error=f"{type(e).__name__}: {e}"[:200])
    end = time.perf_counter()
    if first is None:
        return RequestResult(ok=False, error="no tokens streamed")
    return RequestResult(ok=True, ttft_s=first - start, latency_s=end - start,
                         output_tokens=usage_tokens if usage_tokens is not None else chunks,
                         prompt_tokens=prompt_tokens)


async def run_load(base_url: str, api_key: str, model: str, *, users: int, num_requests: int,
                   input_tokens: int = 512, output_tokens: int = 256, ignore_eos: bool = True,
                   timeout: float = 600.0, seed: int = 0) -> LoadResult:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"}
    rng = random.Random(seed)
    prompts = [make_prompt(input_tokens, rng) for _ in range(num_requests)]
    queue: asyncio.Queue = asyncio.Queue()
    for p in prompts:
        queue.put_nowait(p)
    results: list[RequestResult] = []
    limits = httpx.Limits(max_connections=users + 4, max_keepalive_connections=users + 4)

    async with httpx.AsyncClient(limits=limits) as client:
        async def user():
            while True:
                try:
                    prompt = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                results.append(await one_request(client, url, headers, model, prompt,
                                                 output_tokens, ignore_eos, timeout))

        start = time.perf_counter()
        await asyncio.gather(*(user() for _ in range(users)))
        wall = time.perf_counter() - start

    ok = [r for r in results if r.ok]
    tokens = sum(r.output_tokens for r in ok)
    prompts_seen = [r.prompt_tokens for r in ok if r.prompt_tokens is not None]
    itls = [(r.latency_s - r.ttft_s) / (r.output_tokens - 1) * 1000 for r in ok if r.output_tokens > 1]
    return LoadResult(
        users=users, requests=len(results), ok=len(ok), errors=len(results) - len(ok), wall_s=wall,
        output_tokens=tokens, output_tok_per_s=tokens / wall if wall else 0.0,
        prompt_tokens_mean=statistics.mean(prompts_seen) if prompts_seen else None,
        req_per_s=len(ok) / wall if wall else 0.0,
        ttft_p50_s=_pct([r.ttft_s for r in ok], 0.5), ttft_p95_s=_pct([r.ttft_s for r in ok], 0.95),
        itl_mean_ms=statistics.mean(itls) if itls else None,
        latency_p95_s=_pct([r.latency_s for r in ok], 0.95),
        sample_errors=sorted({r.error for r in results if r.error})[:5],
        rate_limited=sum(r.status == 429 for r in results),
        retry_after=sorted({r.retry_after for r in results if r.status == 429 and r.retry_after}),
    )


async def wait_for_first_token(base_url: str, api_key: str, model: str, deadline_s: float) -> float:
    """Send tiny requests until one streams a token (worker cold start included).
    Returns seconds until the first token arrived. Raises TimeoutError."""
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"}
    start = time.perf_counter()
    backoff = FIRST_TOKEN_BACKOFF_S
    last = "no response"
    async with httpx.AsyncClient() as client:
        while time.perf_counter() - start < deadline_s:
            r = await one_request(client, url, headers, model, "Say hi.", 4, False,
                                  timeout=max(30.0, deadline_s - (time.perf_counter() - start)))
            if r.ok:
                return time.perf_counter() - start
            last = r.error or last
            if last.startswith("HTTP ") and int(last[5:8]) in FATAL_STATUS:
                raise RuntimeError(f"endpoint rejected the request: {last}")  # e.g. wrong model name
            await asyncio.sleep(backoff)
            backoff = min(backoff * 1.5, 20.0)
    raise TimeoutError(f"no token within {deadline_s:.0f}s (last error: {last})")
