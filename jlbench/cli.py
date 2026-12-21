"""jlbench: load-test LLM inference on Jarvislabs (Token Factory and Serverless)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Optional

import typer

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)


def _kv(pairs: Optional[list[str]]) -> dict:
    out = {}
    for p in pairs or []:
        k, _, v = p.partition("=")
        if not v:
            raise typer.BadParameter(f"expected key=value, got {p!r}")
        out[k.strip()] = v.strip()
    return out


@app.command()
def doctor(
    deployment: Annotated[Optional[str], typer.Option(help="Deployment id: read its recent logs.")] = None,
    region: Annotated[Optional[str], typer.Option(help="IN1 or IN2 (faster lookup).")] = None,
    file: Annotated[Optional[Path], typer.Option(help="Or: a saved log file.")] = None,
    model: Annotated[Optional[str], typer.Option(help="Model name, for nicer messages.")] = None,
):
    """Explain why a deployment failed to start, with the Jarvislabs flag to fix it."""
    from jlbench.doctor import diagnose

    api_error = None
    if file:
        text = file.read_text(errors="replace")
    elif deployment:
        from jlbench import jarvis

        c = jarvis.client()
        dep = jarvis.get(c, deployment, region)
        api_error = dep.error_message
        text = jarvis.tail_logs(c, deployment, region or dep.region, lines=400)
    else:
        raise typer.BadParameter("pass --deployment <id> or --file <log>")
    typer.echo(diagnose(text, model, api_error))


@app.command()
def sweep(
    model: str,
    gpu: str = "L4",
    region: Annotated[str, typer.Option(help="IN1 or IN2.")] = "IN2",
    framework: Annotated[str, typer.Option(help="vllm or sglang.")] = "vllm",
    concurrent: Annotated[str, typer.Option(help="Server --concurrent values to compare.")] = "1,4,16",
    users: Annotated[int, typer.Option(help="Simulated concurrent users (same for every config).")] = 16,
    requests: Annotated[int, typer.Option(help="Requests per config.")] = 32,
    input_tokens: int = 512,
    output_tokens: int = 128,
    arg: Annotated[Optional[list[str]], typer.Option(help="vLLM flag key=value, repeatable.")] = None,
    env: Annotated[Optional[list[str]], typer.Option(help="Env key=value, e.g. HF_TOKEN=...")] = None,
    price: Annotated[Optional[float], typer.Option(help="Serverless USD/hr from your dashboard. Adds $ columns.")] = None,
    ignore_eos: Annotated[bool, typer.Option(help="Force exactly --output-tokens per reply (vLLM/SGLang).")] = True,
    hf_token: Annotated[Optional[str], typer.Option(envvar="HF_TOKEN",
                                                    help="For gated models; sent to the deployment as HF_TOKEN.")] = None,
    storage: int = 50,
    max_minutes: Annotated[float, typer.Option(help="Hard cap per setting: deploy + first token + load test.")] = 20.0,
    out: str = "results",
    keep: Annotated[bool, typer.Option(help="Do not delete deployments (debugging).")] = False,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Use a local mock server. Costs nothing.")] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip the cost confirmation.")] = False,
):
    """Deploy once per --concurrent value, load-test each, delete each."""
    from jlbench import sweep as sw

    env_vars = _kv(env)
    if hf_token:  # the deployment needs it to download a gated model, not just our pre-check
        env_vars.setdefault("HF_TOKEN", hf_token)
    cfg = sw.SweepConfig(model=model, gpu=gpu, region=region, framework=framework,
                         concurrent=[int(x) for x in concurrent.split(",")], users=users, requests=requests,
                         input_tokens=input_tokens, output_tokens=output_tokens, args=_kv(arg), env=env_vars,
                         price=price, ignore_eos=ignore_eos, storage=storage, max_minutes=max_minutes,
                         out_dir=out, keep=keep)
    if dry_run:
        if out == "results":  # keep mock numbers out of the folder you publish
            cfg.out_dir = out = "mock_results"
        sw.run_dry(cfg)
    else:
        worst = len(cfg.concurrent) * max_minutes / 60
        if price is None:
            typer.secho("No --price given: the report will compare speed only (no $ columns).", fg="yellow")
        cost = f", ~${worst * price:.2f} at ${price:g}/hr" if price else ""
        typer.echo(f"This creates {len(cfg.concurrent)} serverless deployment(s) of {model} on {gpu}, one at a time, "
                   f"each capped at {max_minutes:g} min in total and deleted after. "
                   f"Worst case: {worst:.2f} GPU-hours{cost}, plus storage while each exists.")
        if not yes and not typer.confirm("Proceed?"):
            raise typer.Exit()
        sw.run_real(cfg)
    typer.echo(f"\nNext: jlbench report {out}")


@app.command()
def report(
    results: Annotated[str, typer.Argument(help="Folder with sweep JSON files.")] = "results",
    ttft_target: Annotated[float, typer.Option(help="Max acceptable TTFT p95 in seconds.")] = 3.0,
):
    """Print the comparison, write REPORT.md + chart.png, and recommend a setting."""
    from jlbench.report import build, print_summary

    path, recs, best, head = build(results, ttft_target)
    print_summary(recs, best, head)
    typer.echo(f"\nwrote {path}")


@app.command()
def load(
    model: Annotated[Optional[str], typer.Option(help="Model id on the endpoint, e.g. from `jl models list`.")] = None,
    base_url: Annotated[str, typer.Option(help="Any running OpenAI-compatible endpoint.")] =
        "https://models.jarvislabs.net/v1",
    users: Annotated[str, typer.Option(help="Concurrent users levels to compare.")] = "1,4,16",
    requests: Annotated[int, typer.Option(help="Requests per users level (fresh prompts, same shape).")] = 16,
    input_tokens: int = 512,
    output_tokens: int = 64,
    out: str = "tf_results",
    replay: Annotated[Optional[str], typer.Option(help="Re-render a saved run's table from its folder. "
                                                       "No API calls.")] = None,
):
    """Load-test an endpoint that is already running (e.g. Token Factory). No deployment, no GPU rental."""
    from jlbench import endpoint, jarvis

    if replay:
        endpoint.print_summary(endpoint.load_saved(replay))
        return
    if not model:
        raise typer.BadParameter("pass --model (or --replay <folder>)")
    recs = endpoint.run_levels(base_url, jarvis.api_key(), model, [int(x) for x in users.split(",")],
                               requests=requests, input_tokens=input_tokens, output_tokens=output_tokens,
                               out_dir=out, log=typer.echo)
    thinking = base_url.rstrip("/") == endpoint.TOKEN_FACTORY_URL and jarvis.is_thinking_model(model)
    path = endpoint.write_report(recs, out, thinking=thinking)
    endpoint.print_summary(recs)
    typer.echo(f"\nwrote {path}")


@app.command()
def cleanup(yes: Annotated[bool, typer.Option("--yes", "-y")] = False):
    """Delete any leftover jlbench-* deployments (stops billing)."""
    from jlbench import jarvis

    c = jarvis.client()
    left = jarvis.leftover_deployments(c)
    if not left:
        typer.echo("nothing to clean up")
        return
    for d in left:
        typer.echo(f"{d.deployment_id}  {d.name}  {d.status}  {d.region}")
    if yes or typer.confirm(f"Delete these {len(left)} deployment(s)?"):
        for d in left:
            jarvis.delete(c, d.deployment_id, d.region)
            typer.echo(f"deleted {d.deployment_id}")


if __name__ == "__main__":
    app()
