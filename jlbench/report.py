"""Turn results/*.json into REPORT.md, one chart, and a terminal summary."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional


def load_results(results_dir: str) -> list[dict]:
    recs = [json.loads(p.read_text()) for p in sorted(Path(results_dir).glob("*.json"))]
    return sorted(recs, key=lambda r: (r["gpu"], r["framework"], r["concurrent"]))


def _fmt(v, spec=".2f", none="-"):
    return none if v is None else format(v, spec)


def _floor1(x: float) -> float:
    """Round down to one decimal, so a ratio is never shown bigger than measured."""
    return math.floor(x * 10) / 10


def short_outputs(r: dict) -> Optional[float]:
    """Mean output tokens per reply if replies were shorter than asked (ignore_eos not honoured), else None."""
    L = r.get("load")
    if not L or not L["ok"] or not r.get("ignore_eos", True):
        return None
    per_reply = L["output_tokens"] / L["ok"]
    return per_reply if per_reply < r["output_tokens"] else None


def recommend(recs: list[dict], ttft_target_s: float) -> tuple[Optional[dict], str]:
    """Same GPU => cost per token is proportional to 1 / throughput, so 'cheapest' = 'highest tokens/s'.
    Pick the highest-throughput config with zero errors whose TTFT p95 meets the target."""
    ok = [r for r in recs if r.get("load") and r["load"]["errors"] == 0 and r["load"]["output_tok_per_s"] > 0]
    within = [r for r in ok if (r["load"]["ttft_p95_s"] or 1e9) <= ttft_target_s]
    if within:
        return max(within, key=lambda r: r["load"]["output_tok_per_s"]), (
            f"highest throughput (= lowest cost per token) with zero errors and TTFT p95 <= {ttft_target_s:g}s")
    if ok:
        return min(ok, key=lambda r: r["load"]["ttft_p95_s"] or 1e9), (
            f"no config met TTFT p95 <= {ttft_target_s:g}s; this one had the lowest TTFT. Add workers.")
    return None, "no successful runs"


def headline(recs: list[dict], best: Optional[dict]) -> Optional[str]:
    if not best:
        return None
    base = next((r for r in recs if r["concurrent"] == 1 and r.get("load") and r["gpu"] == best["gpu"]
                 and r["framework"] == best["framework"] and r["load"]["output_tok_per_s"] > 0), None)
    if not base or base is best:
        return None
    gain = _floor1(best["load"]["output_tok_per_s"] / base["load"]["output_tok_per_s"])
    text = (f"Picking `--concurrent {best['concurrent']}` gave {gain:.1f}x the tokens/sec of `--concurrent 1` "
            f"on the same {best['gpu']} ({base['load']['output_tok_per_s']:.0f} -> "
            f"{best['load']['output_tok_per_s']:.0f} tok/s), so each token costs {gain:.1f}x less; "
            f"TTFT p95 {_fmt(base['load']['ttft_p95_s'], '.2f')}s -> {_fmt(best['load']['ttft_p95_s'], '.2f')}s "
            f"(n={best['load']['requests']} requests per setting).")
    if best.get("cost_per_1m_output_usd") and base.get("cost_per_1m_output_usd"):
        text += (f" At ${best['price_per_hour']:g}/hr: ${base['cost_per_1m_output_usd']:.3f} -> "
                 f"${best['cost_per_1m_output_usd']:.3f} per 1M output tokens.")
    return text


def deploy_command(r: dict) -> str:
    """Exactly the settings that were measured. Worker counts and timeouts are what we tested, not advice."""
    args = " ".join(f"--arg {k}={v}" for k, v in (r.get("args") or {}).items())
    return (f"jl deploy create --name my-llm --region {r['region']} --framework {r['framework']} "
            f"--gpu {r['gpu']} --gpus-per-worker 1 --min-workers 1 --max-workers 1 "
            f"--idle-timeout {r['idle_timeout']} --wait-time {r['wait_time']} --storage {r['storage']} "
            f"--model {r['model']} --concurrent {r['concurrent']} {args}").strip()


TESTED_NOTE = "Worker counts and timeouts above are what was tested (1 worker); size them for your own traffic."


def _chart(good: list[dict], out: Path, mock: bool) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [f"c={r['concurrent']}" for r in good]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.5, 3.4))
    a.bar(labels, [r["load"]["output_tok_per_s"] for r in good], color="#3b6fd4")
    a.set_title("Output tokens/sec  (higher = cheaper)")
    b.bar(labels, [r["load"]["ttft_p95_s"] or 0 for r in good], color="#d4793b")
    b.set_title("TTFT p95, seconds  (lower = snappier)")
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("--concurrent")
    g = good[0]
    fig.suptitle(f"{g['model']} on 1x {g['gpu']} ({g['framework']}), {g['users']} users, n={g['requests']}"
                 + ("  [MOCK DATA]" if mock else ""), fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "chart.png", dpi=140)
    plt.close(fig)


def build(results_dir: str, ttft_target_s: float = 3.0) -> tuple[Path, list[dict], Optional[dict], str]:
    recs = load_results(results_dir)
    if not recs:
        raise SystemExit(f"no results in {results_dir}")
    out = Path(results_dir)
    good = [r for r in recs if r.get("load")]
    mock = any(r["dry_run"] for r in recs)
    has_cost = any(r.get("cost_per_1m_output_usd") for r in recs)
    first = recs[0]
    best, why = recommend(recs, ttft_target_s)
    head = headline(recs, best)

    md = [f"# jl-bench report: {first['model']}", ""]
    if mock:
        md += ["> **MOCK DATA** from `--dry-run`: tests the pipeline, not a benchmark.", ""]
    if head:
        md += [f"**Finding:** {head}", ""]
    prompts = next((r["load"].get("prompt_tokens_mean") for r in good if r["load"].get("prompt_tokens_mean")), None)
    prompt_txt = (f"{prompts:.0f} prompt tokens (server-counted, chat template included)" if prompts
                  else f"{first['input_tokens']}-word prompts")
    md += [f"Workload: {first['users']} concurrent chat users, **n={first['requests']} requests per setting** "
           f"(the same requests for every setting), {prompt_txt} / {first['output_tokens']} output tokens per "
           f"request, one {first['gpu']} worker, {first['framework']}. Measured at the client, as a user would "
           f"feel it.", ""]
    short = [(r, short_outputs(r)) for r in good if short_outputs(r) is not None]
    for r, per_reply in short:
        md += [f"> **Warning:** `--concurrent {r['concurrent']}` averaged {per_reply:.1f} output tokens per reply, "
               f"not {r['output_tokens']}: the server did not honour `ignore_eos`, so its tokens/sec is not "
               f"comparable work.", ""]
    cols = "| --concurrent | output tok/s | TTFT p50 | TTFT p95 | ITL ms | errors | create -> first token |"
    sep = "|---|---|---|---|---|---|---|"
    if has_cost:
        cols, sep = cols + " $ / 1M out tok |", sep + "---|"
    md += [cols, sep]
    for r in recs:
        L = r.get("load")
        if not L:
            md.append(f"| {r['concurrent']} | FAILED: {r['error']} | | | | | |" + (" |" if has_cost else ""))
            continue
        row = (f"| {r['concurrent']} | {L['output_tok_per_s']:.0f} | {_fmt(L['ttft_p50_s'])}s | {_fmt(L['ttft_p95_s'])}s | "
               f"{_fmt(L['itl_mean_ms'], '.1f')} | {L['errors']}/{L['requests']} | "
               f"{_fmt(r.get('create_to_first_token_s'), '.0f')}s |")
        md.append(row + (f" {_fmt(r.get('cost_per_1m_output_usd'), '.3f')} |" if has_cost else ""))
    md += ["", "## Recommendation", ""]
    if best:
        md += [f"Use **`--concurrent {best['concurrent']}`**: {why}.", "", "```bash", deploy_command(best), "```",
               "", TESTED_NOTE]
    else:
        md += [why]
    failed = [r for r in recs if r.get("diagnosis")]
    if failed:
        md += ["", "## Failures (auto-diagnosed)", ""] + [f"- `--concurrent {r['concurrent']}`: {r['diagnosis']}" for r in failed]
    if good:
        _chart(good, out, mock)
        md += ["", "![chart](chart.png)"]
    md += ["", "_Cost per token on a fixed GPU is GPU $/hr / tokens per hour, so it falls exactly as throughput rises."
               + (" `$ / 1M` = GPU $/hr / (tokens/s x 3600) x 1e6, at the price passed with `--price`." if has_cost else "")
               + " Idle time, storage and cold starts are not included._"]
    path = out / "REPORT.md"
    path.write_text("\n".join(md) + "\n")
    return path, recs, best, head or ""


def print_summary(recs: list[dict], best: Optional[dict], head: str) -> None:
    """Terminal version of the report (this is what the demo GIF shows)."""
    from rich.console import Console
    from rich.table import Table

    console = Console()
    t = Table(title=f"{recs[0]['model']} on 1x {recs[0]['gpu']}, n={recs[0]['requests']} requests per setting"
                    + ("  [MOCK]" if any(r["dry_run"] for r in recs) else ""))
    for col in ("--concurrent", "tok/s", "TTFT p95", "errors"):
        t.add_column(col, justify="right")
    for r in recs:
        L = r.get("load")
        style = "bold green" if r is best else None
        if L:
            t.add_row(str(r["concurrent"]), f"{L['output_tok_per_s']:.0f}", f"{_fmt(L['ttft_p95_s'], '.2f')}s",
                      f"{L['errors']}/{L['requests']}", style=style)
        else:
            t.add_row(str(r["concurrent"]), "FAILED", "-", "-", style="red")
    console.print(t)
    if head:
        console.print(f"[bold]Finding:[/bold] {head}")
    for r in recs:
        if short_outputs(r) is not None:
            console.print(f"[bold red]Warning:[/bold red] --concurrent {r['concurrent']} replies were shorter than "
                          f"{r['output_tokens']} tokens (ignore_eos not honoured); its tokens/sec is not comparable.")
    if best:
        console.print(f"[bold]Use:[/bold] [cyan]{deploy_command(best)}[/cyan]")
        console.print(f"[dim]{TESTED_NOTE}[/dim]")
