import asyncio
import random

from typer.testing import CliRunner

from jlbench import loadtest
from jlbench.cli import app
from jlbench.doctor import diagnose
from jlbench.mock_server import MockServer
from jlbench.report import build, deploy_command, headline, recommend
from jlbench.sweep import SweepConfig, cost_per_million, run_dry


def test_cost_per_million():
    # $0.44/hr at 1000 tok/s = 3.6M tok/hr -> $0.1222 per 1M
    assert abs(cost_per_million(0.44, 1000) - 0.12222) < 1e-4
    assert cost_per_million(None, 1000) is None
    assert cost_per_million(0.44, 0) is None


def test_load_test_counts_every_token():
    with MockServer(concurrent=4) as srv:
        r = asyncio.run(loadtest.run_load(srv.base_url, "k", "m", users=4, num_requests=8, output_tokens=20))
    assert (r.ok, r.errors, r.output_tokens) == (8, 0, 160)
    assert r.prompt_tokens_mean == 512 + 2  # mock counts words; "Summarize this:" adds two
    assert r.ttft_p50_s is not None and r.output_tok_per_s > 0


def test_queueing_shows_up_in_ttft():
    # one slot, 4 users: later requests must wait for earlier ones -> TTFT p95 >> TTFT p50 of a free slot
    with MockServer(concurrent=1) as srv:
        r = asyncio.run(loadtest.run_load(srv.base_url, "k", "m", users=4, num_requests=8, output_tokens=20))
    assert r.ttft_p95_s > 3 * 20 * 0.004


def test_sweep_and_report_on_mock(tmp_path):
    cfg = SweepConfig(model="mock/model", concurrent=[1, 4, 16], users=16, requests=32,
                      output_tokens=30, out_dir=str(tmp_path))
    recs = run_dry(cfg, log=lambda _: None)
    tps = [r["load"]["output_tok_per_s"] for r in recs]
    assert tps[1] > 2 * tps[0] and tps[2] > tps[1]  # batching helps, with diminishing returns
    best, _ = recommend(recs, ttft_target_s=60)
    assert best["concurrent"] == 16
    path, _, _, head = build(str(tmp_path), ttft_target_s=60)
    text = path.read_text()
    assert "MOCK DATA" in text and "--concurrent 16" in text and "Finding" in text and "n=32" in text
    assert "514 prompt tokens" in text and "Warning" not in text
    assert "$ / 1M" not in text  # no --price -> no invented dollar figures
    assert (tmp_path / "chart.png").exists() and "x the tokens/sec" in head


def test_errors_disqualify_a_config():
    recs = [
        {"concurrent": 1, "gpu": "L4", "framework": "vllm", "load": {"errors": 0, "output_tok_per_s": 100, "ttft_p95_s": 1}},
        {"concurrent": 16, "gpu": "L4", "framework": "vllm", "load": {"errors": 3, "output_tok_per_s": 900, "ttft_p95_s": 1}},
    ]
    best, _ = recommend(recs, ttft_target_s=3)
    assert best["concurrent"] == 1


def test_cli_dry_run_end_to_end(tmp_path):
    runner = CliRunner()
    out = str(tmp_path / "res")
    r = runner.invoke(app, ["sweep", "mock/model", "--dry-run", "--concurrent", "1,4", "--users", "4",
                            "--requests", "8", "--output-tokens", "10", "--out", out])
    assert r.exit_code == 0, r.output
    r = runner.invoke(app, ["report", out])
    assert r.exit_code == 0, r.output
    assert "Finding" in r.output and "jl deploy create" in r.output


def test_doctor_adds_jarvislabs_flags():
    log = ("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.00 GiB. "
           "GPU 0 has a total capacity of 22.03 GiB of which 100 MiB is free.")
    msg = diagnose(log, "Qwen/Qwen2.5-7B-Instruct")
    assert "22.03 GiB" in msg and "--gpu H100" in msg and len(msg.splitlines()) <= 6


def test_doctor_unknown_failure_shows_error_lines():
    assert "RuntimeError: something odd" in diagnose("starting\nRuntimeError: something odd\nmore", None)


def test_doctor_orders_fixes_by_what_ran_out():
    weights = diagnose("torch.OutOfMemoryError: CUDA out of memory. GPU 0 has a total capacity of 22.03 GiB", "m")
    assert "Quantized" in weights and "Shorter context" not in weights  # context can't help if weights don't fit
    kv = diagnose("ValueError: To serve at least one request with the model's max seq len (131072), (16.00 GiB KV "
                  "cache is needed, which is larger than the available KV cache memory (4.21 GiB). Based on the "
                  "available memory, the estimated maximum model length is 34480.", "m")
    assert kv.index("Shorter context") < kv.index("Quantized") and "max-model-len=34480" in kv


def test_prompt_is_one_word_per_requested_token():
    assert len(loadtest.make_prompt(512, random.Random(0)).split()) == 512 + 2


def _rec(c, tps, ttft, out_tokens=128 * 32, **kw):
    return {"concurrent": c, "gpu": "L4", "framework": "vllm", "region": "IN2", "model": "m", "args": {},
            "output_tokens": 128, "ignore_eos": True, "storage": 50, "idle_timeout": 120, "wait_time": 600,
            "load": {"errors": 0, "ok": 32, "requests": 32, "output_tokens": out_tokens,
                     "output_tok_per_s": tps, "ttft_p50_s": ttft, "ttft_p95_s": ttft,
                     "itl_mean_ms": 20.0}, **kw}


def test_headline_rounds_down_and_shows_n():
    recs = [_rec(1, 100, 9.0), _rec(16, 936, 0.5)]  # 9.36x must not be shown as 9.4x
    head = headline(recs, recs[1])
    assert "9.3x the tokens/sec of `--concurrent 1`" in head and "n=32" in head and "default" not in head


def test_deploy_command_uses_tested_settings():
    cmd = deploy_command(_rec(16, 900, 0.5))
    assert "--min-workers 1 --max-workers 1 --idle-timeout 120 --wait-time 600 --storage 50" in cmd


def test_report_flags_ignored_ignore_eos(tmp_path):
    import json
    for r in (_rec(1, 100, 9.0), _rec(16, 900, 0.5, out_tokens=40 * 32)):
        r.update(users=16, requests=32, input_tokens=512, dry_run=False, error=None, diagnosis=None)
        (tmp_path / f"L4_vllm_c{r['concurrent']}.json").write_text(json.dumps(r))
    text = build(str(tmp_path))[0].read_text()
    assert "averaged 40.0 output tokens per reply, not 128" in text


def test_first_token_wait_retries_404_but_not_401(monkeypatch):
    monkeypatch.setattr(loadtest, "FIRST_TOKEN_BACKOFF_S", 0.001)
    replies = iter([loadtest.RequestResult(ok=False, error="HTTP 404: not running"),
                    loadtest.RequestResult(ok=True, ttft_s=0.1, latency_s=0.1, output_tokens=1)])

    async def fake(*a, **k):
        return next(replies)
    monkeypatch.setattr(loadtest, "one_request", fake)
    assert asyncio.run(loadtest.wait_for_first_token("http://x/v1", "k", "m", 5)) >= 0

    async def unauthorized(*a, **k):
        return loadtest.RequestResult(ok=False, error="HTTP 401: bad key")
    monkeypatch.setattr(loadtest, "one_request", unauthorized)
    try:
        asyncio.run(loadtest.wait_for_first_token("http://x/v1", "k", "m", 5))
        raise AssertionError("401 should abort")
    except RuntimeError as e:
        assert "401" in str(e)


def test_hf_token_is_sent_to_the_deployment(monkeypatch):
    from jlbench import sweep as sw
    seen = {}
    monkeypatch.setattr(sw, "run_real", lambda cfg: seen.setdefault("cfg", cfg))
    r = CliRunner().invoke(app, ["sweep", "org/gated", "--yes", "--hf-token", "hf_x", "--price", "0.5",
                                 "--concurrent", "1,4", "--max-minutes", "20"])
    assert r.exit_code == 0, r.output
    assert seen["cfg"].env["HF_TOKEN"] == "hf_x"
    assert "0.67 GPU-hours, ~$0.33 at $0.5/hr" in r.output
