# jl-bench

Unofficial community tool, built on the public `jarvislabs` SDK.

[![tests](https://github.com/riit3sh/jl-bench/actions/workflows/tests.yml/badge.svg)](https://github.com/riit3sh/jl-bench/actions/workflows/tests.yml)

**Measure how LLM inference on Jarvislabs behaves under load, in one command: Token Factory (pay-per-token)
today, and the right Serverless `--concurrent` setting for your own deployment.**

![demo](docs/demo.gif)

> **Finding** (Jarvislabs Token Factory, `qwen-4-35b-a3b`, 2026-12-21 IST, n=16 requests per level):
> going from 1 to 16 concurrent users, total output rose **6.4x, from 132 to 861 tokens/sec**, while p95
> time-to-first-token went from **0.36s to 0.84s**. **0 of 48 requests failed; 0 were rate-limited (HTTP 429).**
> Each user gets less on their own: 132 tok/s alone vs 53.8 tok/s each at 16 users (861 ÷ 16). With 64-token
> replies most of that gap is the wait for the first token; once streaming, a reply ran at 310 tok/s alone vs
> 171 tok/s at 16 users.
> Full numbers: [`tf_results/REPORT.md`](tf_results/REPORT.md)

## Why this exists

Before you put users on an inference endpoint you need to know what happens when many of them arrive at once:
does total throughput scale, how much slower does the first token get, and when do you get rate-limited?
For Serverless, the Jarvislabs docs say to set `--concurrent` to "as many as the model and GPU can sustain".
That number depends on your model, GPU and traffic; jl-bench measures it. (If you omit the flag, each worker
handles one request at a time.)

## Quickstart

```bash
pip install git+https://github.com/riit3sh/jl-bench
jl setup                                    # your Jarvislabs API key

# 1. Token Factory: load-test a pay-per-token model (costs paise: the run above was 48 requests)
jlbench load --model qwen-4-35b-a3b --users 1,4,16 --requests 16 --output-tokens 64

# 2. Serverless: rent one L4 per --concurrent value, measure, delete
jlbench sweep Qwen/Qwen2.5-7B-Instruct --gpu L4 --concurrent 1,4,16 --arg max-model-len=8192
jlbench report results                      # table, chart, and the exact command to deploy with
```

`jl models list` shows the Token Factory models and prices. Add `--dry-run` to `sweep` to run it free against a
local mock server (saved to `mock_results/`, labelled MOCK).

## Token Factory: `jlbench load`

Load-tests an endpoint that is already running (Token Factory by default, or any OpenAI-compatible `--base-url`).
No deployment, no GPU rental.

- **Same traffic shape at every level, fresh prompts.** Each users level sends prompts of the same length and
  vocabulary, but new ones, so the endpoint's prompt cache can't make later levels look faster.
- **Rate limits are counted separately.** HTTP 429s get their own column, with any `Retry-After` value.
- **Output length is checked.** Replies are forced to the full `--output-tokens` with `ignore_eos`. If the endpoint
  rejects that field, the level is rerun without it and the report shows the real mean output length.
- **Thinking models:** TTFT is the first streamed token, reasoning tokens included.

## Serverless: `jlbench sweep`

**Status: tested end to end against a mock server; not yet run on real Serverless GPUs.**

```mermaid
flowchart LR
    A[sweep] --> B["jl deploy create<br/>--concurrent N"]
    B --> C["wait for first token<br/>(incl. model download)"]
    C --> D[16 users send the<br/>same requests]
    D --> E[record TTFT, tokens/s,<br/>errors, billed cost]
    E --> F[delete deployment<br/>always, even on failure]
    F -->|next N| B
    F --> G[report: pick highest tokens/s<br/>that meets the TTFT target]
```

- **One worker, same traffic, only `--concurrent` changes**, so the comparison is fair.
- **Deployments are deleted** in a `finally` block, with retries. A final check deletes anything the run left and
  exits non-zero if something is still alive. `jlbench cleanup` removes stragglers. Tests prove this with a fake
  client, including Ctrl-C mid-run.
- **Fails fast and explains failures.** The model is checked on Hugging Face before any GPU is rented. If a deployment
  fails, the API's error and the worker logs are turned into a cause and ordered fixes as `jl` flags:

```console
$ jlbench doctor --file examples/oom.log --model Qwen/Qwen2.5-32B-Instruct
Cause: Qwen/Qwen2.5-32B-Instruct ran out of GPU memory at startup: most likely the model weights are too big for this GPU (this GPU has 22.03 GiB).
Try, in order:
  1. Quantized checkpoint   an AWQ or FP8 version of the model (about 2-4x less memory)
  2. Bigger GPU             --gpu H100 (80 GB) / RTX-PRO6000 (96 GB) / H200 (141 GB)
```

## How it measures

| Metric | Meaning |
|---|---|
| **TTFT p95** | Time to first token for 95% of requests: the lag a chat user feels (includes queueing and network) |
| **Output tokens/sec** | All tokens generated across users per second. On a fixed GPU, cost per token = $/hr ÷ tokens per hour |
| **429s** | Requests the endpoint rate-limited (also counted in errors) |
| **ITL** | Average gap between streamed tokens (smoothness; `sweep` only) |
| **create → first token** | `sweep` only: seconds from `jl deploy create` until the first token streams back, for a fresh deployment including model download (not a scale-from-zero cold start) |

Prompts are random one-token words (512 by default); reports show the server-counted prompt tokens and `n`, the
number of successful requests. `load` defaults: 16 requests per level, 64 output tokens. `sweep` defaults: 16 users,
32 requests per setting, 128 output tokens; add `--price <serverless $/hr from your dashboard>` for $ per 1M tokens
columns. The deployment's billed cost (`total_cost` from the API) is saved in each result file.

## Limitations

- The Token Factory finding is one run, at one time of day, on a shared endpoint, with n=16 per level. TTFT includes
  network time from the client that ran it.
- One traffic shape per run. Change `--users`, `--input-tokens`, `--output-tokens` to match yours.
- `sweep`: one worker per setting. Cost per token assumes the worker stays busy; idle time, storage and cold starts
  are excluded.
- Tested against `jarvislabs` SDK 0.2.20.

## Acknowledgements

Built on the official [`jarvislabs`](https://pypi.org/project/jarvislabs/) SDK. The crash classifier
(`jlbench/startup_errors.py`) and its 73 tests are from RunPod's
[worker-vllm](https://github.com/runpod-workers/worker-vllm) (MIT), adapted to Jarvislabs flags.
See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). MIT licensed.
