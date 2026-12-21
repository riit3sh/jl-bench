"""Thin wrapper over the official `jarvislabs` SDK (pip install jarvislabs).
The only file that calls the SDK; every call maps 1:1 to a `jl deploy` CLI command."""

from __future__ import annotations

import re
import time

from jarvislabs import Client
from jarvislabs.config import resolve_token
from jarvislabs.exceptions import NotFoundError

NAME_PREFIX = "jlbench-"
DELETE_ATTEMPTS = 3
DELETE_RETRY_S = 5.0
GONE = {"deleting", "deleted"}  # already on its way out: nothing left to do


def client() -> Client:
    return Client()  # JL_API_KEY env var, else the key saved by `jl setup`


def api_key() -> str:
    """The same Jarvislabs token authorizes the deployment's OpenAI-compatible endpoint."""
    token = resolve_token(None)
    if not token:
        raise RuntimeError("No Jarvislabs API key. Run `jl setup` or set JL_API_KEY.")
    return token


def deployment_name(model: str, concurrent: int, stamp: str) -> str:
    """jlbench-<model>-c<N>-<stamp>, lowercase letters, digits and dashes only."""
    short = re.sub(r"[^a-z0-9-]+", "-", model.split("/")[-1].lower())[:20].strip("-")
    return f"{NAME_PREFIX}{short}-c{concurrent}-{stamp}"


def create(c: Client, *, name: str, region: str, framework: str, gpu: str, model: str, concurrent: int,
           storage: int, wait_time: int, idle_timeout: int, args: dict, env: dict) -> str:
    return c.deployments.create(
        name=name, region=region, framework=framework, gpu=gpu, model=model,
        gpus_per_worker=1, min_workers=1, max_workers=1,  # one worker isolates the per-worker effect
        idle_timeout=idle_timeout, wait_time=wait_time, storage=storage,
        concurrent=concurrent, args=args or None, env=env or None,
    )


def wait_running(c: Client, deployment_id: str, region: str, timeout: float):
    return c.deployments.wait_until_running(deployment_id, region=region, timeout=timeout)


def openai_base_url(c: Client, deployment_id: str, region: str) -> str:
    return c.deployments.openai_base_url(deployment_id, region=region)


def get(c: Client, deployment_id: str, region: str | None = None):
    return c.deployments.get(deployment_id, region=region)


def delete(c: Client, deployment_id: str, region: str | None) -> None:
    """Delete, retrying transient failures. Already gone counts as deleted. Raises after the last attempt."""
    for attempt in range(1, DELETE_ATTEMPTS + 1):
        try:
            c.deployments.delete(deployment_id, region=region)
            return
        except NotFoundError:
            return
        except Exception:
            if attempt == DELETE_ATTEMPTS:
                raise
            time.sleep(DELETE_RETRY_S * attempt)


def is_thinking_model(model: str) -> bool:
    """Token Factory metadata: does this model stream reasoning before its answer? False if unknown."""
    try:
        return client().models.get(model).thinking.supported
    except Exception:
        return False


def tail_logs(c: Client, deployment_id: str, region: str, lines: int = 300) -> str:
    try:
        return "\n".join(t for kind, t in c.deployments.logs(deployment_id, region=region, tail=lines, follow=False)
                         if kind == "log")
    except Exception as e:
        return f"(could not read logs: {e})"


def leftover_deployments(c: Client, stamp: str | None = None) -> list:
    """jlbench-* deployments not already being deleted; with `stamp`, only those from that run."""
    return [d for d in c.deployments.list().deployments
            if (d.name or "").startswith(NAME_PREFIX) and d.status not in GONE
            and (stamp is None or (d.name or "").endswith(f"-{stamp}"))]
