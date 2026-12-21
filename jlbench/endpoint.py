"""Load-test an endpoint that is already running (e.g. Jarvislabs Token Factory): no deployment, no GPU rental.
Each users level gets fresh prompts of the same length and vocabulary (a different seed), so a shared endpoint's
prompt cache can't make later levels look faster than they are."""

from __future__ import annotations

import asyncio
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional

from jlbench import loadtest

TOKEN_FACTORY_URL = "https://models.jarvislabs.net/v1"
IST = timezone(timedelta(hours=5, minutes=30), "IST")  # India has no daylight saving


def _rejected_ignore_eos(load: loadtest.LoadResult) -> bool:
    return any(e.startswith("HTTP 400") for e in load.sample_errors)


def run_levels(base_url: str, api_key: str, model: str, users: list[int], *, requests: int, input_tokens: int,
               output_tokens: int, out_dir: str, log: Callable[[str], None] = print) -> list[dict]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    recs = []
    for seed, u in enumerate(users):
        def run(ignore_eos: bool) -> loadtest.LoadResult:  # new seed per level: fresh prompts, same shape
            return asyncio.run(loadtest.run_load(base_url, api_key, model, users=u, num_requests=requests,
                                                 input_tokens=input_tokens, output_tokens=output_tokens,
                                                 ignore_eos=ignore_eos, seed=seed))
        ignore_eos = True
        load = run(ignore_eos)
        if _rejected_ignore_eos(load):
            log(f"  users={u}: endpoint rejected ignore_eos (HTTP 400); rerunning without it")
            ignore_eos = False
            load = run(ignore_eos)
        rec = {"model": model, "base_url": base_url, "users": u, "requests": requests, "seed": seed,
               "input_tokens": input_tokens,
               "output_tokens": output_tokens, "ignore_eos": ignore_eos,
               "timestamp_ist": datetime.now(IST).strftime("%Y-%m-%d %H:%M IST"), "load": load.to_dict()}
        (out / f"users{u}.json").write_text(json.dumps(rec, indent=2))
        log(f"users={u}: {load.output_tok_per_s:.0f} tok/s, TTFT p95 {load.ttft_p95_s or 0:.2f}s, "
            f"errors {load.errors}/{load.requests} (429s: {load.rate_limited})")
        recs.append(rec)
    return recs


def _mean_out(L: dict) -> Optional[float]:
    return L["output_tokens"] / L["ok"] if L["ok"] else None


def finding(recs: list[dict]) -> Optional[str]:
    """One sentence from the data only. Ratios are rounded down."""
    lo, hi = recs[0], recs[-1]
    a, b = lo["load"], hi["load"]
    if lo is hi or not a["output_tok_per_s"] or not b["ok"]:
        return None
    ratio = math.floor(b["output_tok_per_s"] / a["output_tok_per_s"] * 10) / 10
    limited = sum(r["load"]["rate_limited"] for r in recs)
    total = sum(r["load"]["requests"] for r in recs)
    return (f"Going from {lo['users']} to {hi['users']} concurrent users, total output went from "
            f"{math.floor(a['output_tok_per_s'])} to {math.floor(b['output_tok_per_s'])} tok/s ({ratio:.1f}x) "
            f"and TTFT p95 from {a['ttft_p95_s']:.2f}s to {b['ttft_p95_s']:.2f}s; "
            f"{limited} of {total} requests were rate-limited (HTTP 429).")


def load_saved(out_dir: str) -> list[dict]:
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in Path(out_dir).glob("users*.json")]
    if not recs:
        raise SystemExit(f"no users*.json results in {out_dir}")
    return sorted(recs, key=lambda r: r["users"])


def print_summary(recs: list[dict]) -> None:
    """Terminal table, same style as `jlbench report` (this is what the demo GIF shows)."""
    from rich.console import Console
    from rich.table import Table

    first = recs[0]
    t = Table(title=f"{first['model']} · {first['timestamp_ist']} · n={first['requests']} requests per level")
    for col in ("users", "tok/s", "TTFT p50", "TTFT p95", "errors", "429s"):
        t.add_column(col, justify="right")
    for r in recs:
        L = r["load"]
        t.add_row(str(r["users"]), str(math.floor(L["output_tok_per_s"])),
                  "-" if L["ttft_p50_s"] is None else f"{L['ttft_p50_s']:.2f}s",
                  "-" if L["ttft_p95_s"] is None else f"{L['ttft_p95_s']:.2f}s",
                  f"{L['errors']}/{L['requests']}", str(L["rate_limited"]))
    console = Console()
    console.print(t)
    head = finding(recs)
    if head:
        console.print(f"[bold]Finding:[/bold] {head}")


def write_report(recs: list[dict], out_dir: str, thinking: bool = False) -> Path:
    first = recs[0]
    lines = [f"# jl-bench load test: {first['model']}", "",
             f"Endpoint: `{first['base_url']}`. Run: {first['timestamp_ist']}. {first['requests']} requests per "
             f"level ({first['input_tokens']}-word prompts, max {first['output_tokens']} output tokens). "
             f"Measured at the client.", ""]
    head = finding(recs)
    if head:
        lines += [f"**Finding:** {head}", ""]
    lines += ["| users | output tok/s | TTFT p50 | TTFT p95 | errors | 429s | mean prompt / output tokens | n |",
              "|---|---|---|---|---|---|---|---|"]
    fmt = lambda v, spec: "-" if v is None else format(v, spec)  # noqa: E731
    for r in recs:
        L = r["load"]
        eos = "" if r["ignore_eos"] else " (no ignore_eos)"
        lines.append(f"| {r['users']} | {math.floor(L['output_tok_per_s'])} | {fmt(L['ttft_p50_s'], '.2f')}s | "
                     f"{fmt(L['ttft_p95_s'], '.2f')}s | {L['errors']}/{L['requests']} | {L['rate_limited']} | "
                     f"{fmt(L['prompt_tokens_mean'], '.0f')} / {fmt(_mean_out(L), '.1f')}{eos} | {L['ok']} |")
    retry = sorted({v for r in recs for v in r["load"]["retry_after"]})
    notes = ["Each users level used fresh prompts to avoid prompt-cache effects."]
    if thinking:
        notes.append(f"{first['model']} is a thinking model; TTFT = time to first streamed token, including "
                     f"reasoning tokens.")
    if retry:
        notes.append(f"Retry-After values sent with 429s: {', '.join(retry)} s.")
    if any(not r["ignore_eos"] for r in recs):
        notes.append("Levels marked (no ignore_eos) let the model stop early, so their output lengths are the "
                     "measured means shown, not the requested maximum.")
    errors = sorted({e for r in recs for e in r["load"]["sample_errors"]})[:5]
    if errors:
        notes.append("Sample errors: " + "; ".join(f"`{e}`" for e in errors))
    notes.append("n = successful requests. TTFT includes network time from the client to the endpoint.")
    lines += [""] + [f"- {n}" for n in notes]
    path = Path(out_dir) / "REPORT.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
