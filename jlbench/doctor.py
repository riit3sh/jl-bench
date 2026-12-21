"""Explain a failed deployment in one actionable sentence.

The classifier (startup_errors.classify) is RunPod's, ported unchanged with its
tests. RunPod configures vLLM through env vars; on Jarvislabs the same vLLM
flags go through `jl deploy create --arg <flag>=<value>`, so we add the
Jarvislabs spelling for every knob the advice mentions.
"""

from __future__ import annotations

import re
from typing import Optional

from jlbench import startup_errors

# RunPod env var -> how to set the same thing on Jarvislabs serverless
JL_EQUIVALENTS = [
    ("MAX_MODEL_LEN", "--arg max-model-len=<n>"),
    ("MAX_NUM_BATCHED_TOKENS", "--arg max-num-batched-tokens=<n>"),
    ("MAX_NUM_SEQS", "--arg max-num-seqs=<n>"),
    ("GPU_MEMORY_UTILIZATION", "--arg gpu-memory-utilization=<0.x>"),
    ("KV_CACHE_DTYPE", "--arg kv-cache-dtype=<fp8|auto>"),
    ("ENFORCE_EAGER", "--arg enforce-eager=true (check `jl deploy create --help` for boolean flags)"),
    ("TRUST_REMOTE_CODE", "--arg trust-remote-code=true (check `jl deploy create --help` for boolean flags)"),
    ("TENSOR_PARALLEL_SIZE", "--gpus-per-worker <n> --arg tensor-parallel-size=<n>"),
    ("HF_TOKEN", "--env HF_TOKEN=<token>"),
    ("MODEL_REVISION", "--arg revision=<branch|tag|commit>"),
    ("MODEL_NAME", "--model <org/repo>"),
]

_ERRORISH = re.compile(r"error|exception|traceback|failed|killed", re.I)
# Errors the Jarvislabs API reports itself (no worker ever ran, so the logs are empty).
_NO_CREDITS = re.compile(r"not enough credits", re.I)


def jarvislabs_hints(message: str) -> list[str]:
    return [f"  {env} -> jl deploy create {flag}" for env, flag in JL_EQUIVALENTS if env in message]


def _memory_fix(log_text: str, model: Optional[str]) -> str:
    """The most common failure, written for a customer: cause, then fixes cheapest-first."""
    cap = startup_errors._OOM_CAPACITY.search(log_text)
    est = startup_errors._KV_ESTIMATED_LEN.search(log_text)
    gpu = f" (this GPU has {cap.group(1)} GiB)" if cap else ""
    context = f"  Shorter context        --arg max-model-len={est.group(1) if est else '8192'}"
    seqs = "  Fewer parallel seqs    --arg max-num-seqs=64"
    quant = "  Quantized checkpoint   an AWQ or FP8 version of the model (about 2-4x less memory)"
    bigger = "  Bigger GPU             --gpu H100 (80 GB) / RTX-PRO6000 (96 GB) / H200 (141 GB)"
    kv_problem = any(p.search(log_text) for p in (startup_errors._NO_KV_MEMORY, startup_errors._KV_TOO_SMALL,
                                                   startup_errors._CANNOT_AUTOFIT_LEN))
    if kv_problem:  # weights loaded; the context (KV cache) is what doesn't fit
        cause, fixes = "the weights fit, but there is no room left for the context (KV cache)", [context, seqs, quant, bigger]
    else:  # torch OOM while loading: the weights themselves are too big for this card
        cause, fixes = "most likely the model weights are too big for this GPU", [quant, bigger]
    numbered = [f"  {i}.{f[1:]}" for i, f in enumerate(fixes, 1)]
    return "\n".join([f"Cause: {model or 'the model'} ran out of GPU memory at startup: {cause}{gpu}.",
                      "Try, in order:", *numbered])


def diagnose(log_text: str, model: Optional[str] = None, api_error: Optional[str] = None) -> str:
    """`api_error`: the deployment's error message from the Jarvislabs API, read before the worker logs."""
    if api_error and _NO_CREDITS.search(api_error):
        return ("Jarvislabs refused to create the deployment because your balance is too low "
                f"(\"{api_error.strip()}\"). No GPU started. Add credits, then run it again.")
    if startup_errors.memory_shortfall(log_text):
        return _memory_fix(log_text, model)
    message = startup_errors.classify(log_text, model)
    if message:
        hints = jarvislabs_hints(message)
        return message + ("\n\nOn Jarvislabs:\n" + "\n".join(hints) if hints else "")
    # Unknown failure: show the lines most likely to hold the cause.
    suspects = [line.strip() for line in log_text.splitlines() if _ERRORISH.search(line)][-12:]
    if not suspects:
        if api_error:
            return f"Jarvislabs reported: {api_error.strip()}"
        return "No known failure pattern found, and no error lines in the logs. The deployment may still be starting."
    return ("Not a known failure pattern (it may be transient: a restart or another GPU can fix it).\n"
            "Lines most likely to show the cause:\n  " + "\n  ".join(suspects))
