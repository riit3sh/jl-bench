"""Prove no code path in a real sweep leaves a deployment running, using a fake Jarvislabs client."""

import time
from types import SimpleNamespace

import pytest
from jarvislabs.exceptions import NotFoundError

from jlbench import jarvis, loadtest, model_access
from jlbench.mock_server import MockServer
from jlbench.sweep import SweepConfig, run_real


class FakeDeployments:
    def __init__(self, base_url="http://127.0.0.1:9/v1", fail_deletes=0, interrupt_create=False, slow_start_s=0.0):
        self.base_url, self.fail_deletes = base_url, fail_deletes
        self.interrupt_create, self.slow_start_s = interrupt_create, slow_start_s
        self.alive, self.delete_calls, self.timeouts = {}, 0, []

    def create(self, **kw):
        dep_id = f"d{len(self.alive) + self.delete_calls}"
        self.alive[dep_id] = kw["name"]  # exists server-side before the id reaches us
        if self.interrupt_create:
            raise KeyboardInterrupt
        return dep_id

    def wait_until_running(self, dep_id, *, region, timeout):
        self.timeouts.append(timeout)
        time.sleep(self.slow_start_s)
        return SimpleNamespace(served_model="m")

    def openai_base_url(self, dep_id, *, region):
        return self.base_url

    def get(self, dep_id, *, region=None):
        return SimpleNamespace(total_cost=0.01, currency="USD", region="IN2")

    def delete(self, dep_id, *, region=None):
        self.delete_calls += 1
        if self.fail_deletes:
            self.fail_deletes -= 1
            raise RuntimeError("HTTP 503")
        if dep_id not in self.alive:
            raise NotFoundError("gone")
        del self.alive[dep_id]

    def list(self):
        return SimpleNamespace(deployments=[SimpleNamespace(deployment_id=i, name=n, status="running", region="IN2")
                                            for i, n in self.alive.items()])

    def logs(self, dep_id, *, region, tail, follow):
        return iter([("log", "RuntimeError: boom")])


@pytest.fixture
def fake(monkeypatch):
    def install(**kw):
        deps = FakeDeployments(**kw)
        monkeypatch.setattr(jarvis, "client", lambda: SimpleNamespace(deployments=deps))
        monkeypatch.setattr(jarvis, "api_key", lambda: "k")
        monkeypatch.setattr(jarvis, "DELETE_RETRY_S", 0)
        monkeypatch.setattr(model_access, "check_model_access", lambda *a, **k: None)
        return deps
    return install


def _cfg(tmp_path, **kw):
    kw = {"concurrent": [1, 4], **kw}
    return SweepConfig(model="Qwen/Qwen2.5-7B-Instruct", users=2, requests=2, output_tokens=5,
                       out_dir=str(tmp_path), **kw)


def test_success_deletes_every_deployment(fake, tmp_path):
    with MockServer(concurrent=4) as srv:
        deps = fake(base_url=srv.base_url)
        recs = run_real(_cfg(tmp_path), log=lambda _: None)
    assert [r["error"] for r in recs] == [None, None] and deps.alive == {}


def test_load_test_failure_still_deletes(fake, tmp_path, monkeypatch):
    deps = fake()

    async def boom(*a, **k):
        raise RuntimeError("load test died")
    monkeypatch.setattr(loadtest, "wait_for_first_token", boom)
    recs = run_real(_cfg(tmp_path), log=lambda _: None)
    assert all("load test died" in r["error"] for r in recs) and recs[0]["diagnosis"] and deps.alive == {}


def test_ctrl_c_mid_run_still_deletes(fake, tmp_path, monkeypatch):
    deps = fake()

    def interrupt(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(loadtest, "wait_for_first_token", interrupt)
    with pytest.raises(KeyboardInterrupt):
        run_real(_cfg(tmp_path), log=lambda _: None)
    assert deps.alive == {}


def test_ctrl_c_during_create_is_caught_by_final_check(fake, tmp_path):
    deps = fake(interrupt_create=True)  # created server-side, but we never got the id
    with pytest.raises(KeyboardInterrupt):
        run_real(_cfg(tmp_path), log=lambda _: None)
    assert deps.alive == {}


def test_transient_delete_failure_is_retried(fake, tmp_path, monkeypatch):
    deps = fake(fail_deletes=2)
    monkeypatch.setattr(loadtest, "wait_for_first_token", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    run_real(_cfg(tmp_path, concurrent=[1]), log=lambda _: None)
    assert deps.alive == {} and deps.delete_calls == 3


def test_undeletable_deployment_fails_loudly(fake, tmp_path, monkeypatch):
    deps = fake(fail_deletes=100)
    monkeypatch.setattr(loadtest, "wait_for_first_token", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    lines = []
    with pytest.raises(SystemExit, match="still be billing"):
        run_real(_cfg(tmp_path, concurrent=[1]), log=lines.append)
    assert any("STILL BILLING" in line for line in lines) and deps.alive


def test_one_time_budget_covers_all_stages(fake, tmp_path):
    deps = fake(slow_start_s=0.2)
    recs = run_real(_cfg(tmp_path, concurrent=[1], max_minutes=0.1 / 60), log=lambda _: None)
    assert deps.timeouts[0] <= 0.1 + 1e-6 and "max-minutes" in recs[0]["error"] and deps.alive == {}


def test_deployment_name_is_safe():
    name = jarvis.deployment_name("Qwen/Qwen2.5-7B-Instruct", 16, "1221-031500")
    assert name == "jlbench-qwen2-5-7b-instruct-c16-1221-031500"
