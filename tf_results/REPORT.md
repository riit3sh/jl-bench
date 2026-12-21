# jl-bench load test: qwen-4-35b-a3b

Endpoint: `https://models.jarvislabs.net/v1`. Run: 2026-12-21 11:40 IST. 16 requests per level (512-word prompts, max 64 output tokens). Measured at the client.

**Finding:** Going from 1 to 16 concurrent users, total output went from 132 to 861 tok/s (6.4x) and TTFT p95 from 0.36s to 0.84s; 0 of 48 requests were rate-limited (HTTP 429).

| users | output tok/s | TTFT p50 | TTFT p95 | errors | 429s | mean prompt / output tokens | n |
|---|---|---|---|---|---|---|---|
| 1 | 132 | 0.26s | 0.36s | 0/16 | 0 | 539 / 64.0 | 16 |
| 4 | 375 | 0.37s | 0.51s | 0/16 | 0 | 539 / 64.0 | 16 |
| 16 | 861 | 0.80s | 0.84s | 0/16 | 0 | 539 / 64.0 | 16 |

- Each users level used fresh prompts to avoid prompt-cache effects.
- qwen-4-35b-a3b is a thinking model; TTFT = time to first streamed token, including reasoning tokens.
- n = successful requests. TTFT includes network time from the client to the endpoint.
