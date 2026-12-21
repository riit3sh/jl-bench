"""Deploy the same model once per --concurrent value, hit it with the same traffic,
measure, and always delete the deployment afterwards."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from jlbench import loadtest
from jlbench.doctor import diagnose


def cost_per_million(price_per_hour: Optional[float], tok_per_s: float) -> Optional[float]:
    """$ per 1M output tokens if the GPU is kept this busy: price/hr / tokens per hr * 1e6."""
    if not price_per_hour or tok_per_s <= 0:
        return None
    return price_per_hour / (tok_per_s * 3600) * 1e6


@dataclass
class SweepConfig:
    model: str
    gpu: str = "L4"
    region: str = "IN2"
    framework: str = "vllm"
    concurrent: list = field(default_factory=lambda: [1, 4, 16])
    users: int = 16
    requests: int = 32
    input_tokens: int = 512
    output_tokens: int = 128
    ignore_eos: bool = True
    storage: int = 50
    wait_time: int = 600
    idle_timeout: int = 120
    max_minutes: float = 20.0  # hard cap per setting: deploy + first token + load test together
    args: dict = field(default_factory=dict)
    env: dict = field(default_factory=dict)  # sent to the deployment; never saved to results
    price: Optional[float] = None  # serverless $/hr from the dashboard; no price -> no $ columns
    keep: bool = False
    out_dir: str = "results"


def _base_record(cfg: SweepConfig, c: int, dry_run: bool) -> dict:
    return {
        "model": cfg.model, "gpu": cfg.gpu, "region": cfg.region, "framework": cfg.framework,
        "concurrent": c, "users": cfg.users, "requests": cfg.requests, "input_tokens": cfg.input_tokens,
        "output_tokens": cfg.output_tokens, "ignore_eos": cfg.ignore_eos, "args": cfg.args,
        "storage": cfg.storage, "idle_timeout": cfg.idle_timeout, "wait_time": cfg.wait_time, "dry_run": dry_run,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "error": None, "diagnosis": None,
    }


def _finish(record: dict, load: loadtest.LoadResult, price: Optional[float]) -> dict:
    record["load"] = load.to_dict()
    record["price_per_hour"] = price
    record["cost_per_1m_output_usd"] = cost_per_million(price, load.output_tok_per_s)
    return record


def _save(record: dict, out_dir: str) -> Path:
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    tag = "mock" if record["dry_run"] else record["gpu"]
    f = path / f"{tag}_{record['framework']}_c{record['concurrent']}.json"
    f.write_text(json.dumps(record, indent=2))
    return f


def run_dry(cfg: SweepConfig, log: Callable[[str], None] = print) -> list[dict]:
    from jlbench.mock_server import MockServer

    records = []
    for c in cfg.concurrent:
        rec = _base_record(cfg, c, dry_run=True)
        with MockServer(concurrent=c) as srv:
            rec["create_to_first_token_s"] = asyncio.run(
                loadtest.wait_for_first_token(srv.base_url, "mock", cfg.model, 30))
            load = asyncio.run(loadtest.run_load(
                srv.base_url, "mock", cfg.model, users=cfg.users, num_requests=cfg.requests,
                input_tokens=cfg.input_tokens, output_tokens=cfg.output_tokens, ignore_eos=cfg.ignore_eos))
        rec["price_source"] = "--price" if cfg.price else None
        _finish(rec, load, cfg.price)
        log(f"[mock] concurrent={c}: {load.output_tok_per_s:.0f} tok/s, TTFT p95 {load.ttft_p95_s:.2f}s, "
            f"errors {load.errors} -> {_save(rec, cfg.out_dir)}")
        records.append(rec)
    return records


def _delete_leftovers(c_, stamp: str, deleted: set, log: Callable[[str], None]) -> list[str]:
    """Final safety net: delete anything from this run that is still alive. Returns what could not be deleted."""
    from jlbench import jarvis

    try:
        left = [d for d in jarvis.leftover_deployments(c_, stamp) if d.deployment_id not in deleted]
    except Exception as e:
        log(f"!! could not list deployments to verify cleanup ({e}). Run `jlbench cleanup` now.")
        return ["<unverified>"]
    stuck = []
    for d in left:
        try:
            jarvis.delete(c_, d.deployment_id, d.region)
            log(f"deleted leftover {d.deployment_id} ({d.name})")
        except Exception as e:
            stuck.append(d.deployment_id)
            log(f"!! STILL BILLING: could not delete {d.deployment_id} ({e}). Run `jl deploy delete {d.deployment_id}`")
    return stuck


def run_real(cfg: SweepConfig, log: Callable[[str], None] = print) -> list[dict]:
    from jlbench import jarvis
    from jlbench.model_access import check_model_access

    problem = check_model_access(cfg.model, token=cfg.env.get("HF_TOKEN"))
    if problem:  # fail in seconds, before paying for a GPU and a cold start
        raise SystemExit(problem)
    c_ = jarvis.client()
    key = jarvis.api_key()
    price, source = cfg.price, ("--price" if cfg.price else None)
    stamp = time.strftime("%m%d-%H%M%S")
    records: list[dict] = []
    deleted: set = set()
    stuck: list[str] = []
    try:
        for c in cfg.concurrent:
            records.append(_run_one(cfg, c, c_, key, price, source, stamp, deleted, log))
    finally:  # runs on errors and Ctrl-C too: catches a deployment created before its id came back
        if not cfg.keep:
            stuck = _delete_leftovers(c_, stamp, deleted, log)
    if stuck:
        raise SystemExit(f"Deployments may still be billing: {', '.join(stuck)}. Run `jlbench cleanup`.")
    return records


def _run_one(cfg: SweepConfig, c: int, c_, key: str, price, source, stamp: str, deleted: set,
             log: Callable[[str], None]) -> dict:
    from jlbench import jarvis

    rec = _base_record(cfg, c, dry_run=False)
    rec["price_source"] = source
    name = jarvis.deployment_name(cfg.model, c, stamp)
    t0 = time.perf_counter()
    deadline = time.monotonic() + cfg.max_minutes * 60  # one budget for all stages of this setting

    def left() -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"--max-minutes {cfg.max_minutes:g} reached")
        return remaining

    dep_id = None
    try:
        log(f"creating {name} (concurrent={c}) ...")
        dep_id = jarvis.create(c_, name=name, region=cfg.region, framework=cfg.framework, gpu=cfg.gpu,
                               model=cfg.model, concurrent=c, storage=cfg.storage, wait_time=cfg.wait_time,
                               idle_timeout=cfg.idle_timeout, args=cfg.args, env=cfg.env)
        rec["deployment_id"] = dep_id
        dep = jarvis.wait_running(c_, dep_id, cfg.region, timeout=left())
        rec["deploy_running_s"] = time.perf_counter() - t0
        base = jarvis.openai_base_url(c_, dep_id, cfg.region)
        served = dep.served_model or cfg.model
        asyncio.run(loadtest.wait_for_first_token(base, key, served, left()))
        rec["create_to_first_token_s"] = time.perf_counter() - t0
        log(f"  first token {rec['create_to_first_token_s']:.0f}s after create; load testing ...")
        load = asyncio.run(asyncio.wait_for(loadtest.run_load(
            base, key, served, users=cfg.users, num_requests=cfg.requests,
            input_tokens=cfg.input_tokens, output_tokens=cfg.output_tokens, ignore_eos=cfg.ignore_eos),
            timeout=left()))
        _finish(rec, load, price)
        billed = jarvis.get(c_, dep_id, cfg.region)
        rec["billed_so_far"] = billed.total_cost
        rec["currency"] = billed.currency
        log(f"  {load.output_tok_per_s:.0f} tok/s, TTFT p95 {load.ttft_p95_s or 0:.2f}s, "
            f"errors {load.errors}/{load.requests}, billed so far {billed.total_cost:.3f} {billed.currency}")
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"[:500]
        if dep_id:
            rec["diagnosis"] = diagnose(jarvis.tail_logs(c_, dep_id, cfg.region), cfg.model, api_error=str(e))
        log(f"  FAILED: {rec['error']}\n  diagnosis: {rec['diagnosis']}")
    finally:
        if dep_id and not cfg.keep:
            try:
                jarvis.delete(c_, dep_id, cfg.region)
                deleted.add(dep_id)
                log(f"  deleted {dep_id}")
            except Exception as e:  # the end-of-run check tries again
                log(f"  !! could not delete {dep_id}: {e}. Will retry at the end of the run.")
        _save(rec, cfg.out_dir)
    return rec
