from typer.testing import CliRunner

from jlbench import jarvis
from jlbench.cli import app
from jlbench.doctor import diagnose
from jlbench.endpoint import finding, run_levels, write_report
from jlbench.mock_server import MockServer

quiet = dict(log=lambda _: None)


def test_every_level_gets_the_same_prompts_and_a_report(tmp_path):
    with MockServer(concurrent=8) as srv:
        recs = run_levels(srv.base_url, "k", "m", [1, 4], requests=8, input_tokens=64, output_tokens=10,
                          out_dir=str(tmp_path), **quiet)
    loads = [r["load"] for r in recs]
    assert loads[0]["prompt_tokens_mean"] == loads[1]["prompt_tokens_mean"] == 64 + 2
    assert all(r["ignore_eos"] and r["load"]["output_tokens"] == 8 * 10 for r in recs)
    text = write_report(recs, str(tmp_path)).read_text(encoding="utf-8")
    assert "| users | output tok/s |" in text and "**Finding:**" in text and "IST" in text
    assert (tmp_path / "users4.json").exists()


def test_each_level_gets_fresh_prompts_of_the_same_shape(tmp_path, monkeypatch):
    import random

    from jlbench import loadtest
    seeds = []
    real = loadtest.run_load

    async def spy(*a, seed=0, **k):
        seeds.append(seed)
        return await real(*a, seed=seed, **k)
    monkeypatch.setattr(loadtest, "run_load", spy)
    with MockServer(concurrent=8) as srv:
        recs = run_levels(srv.base_url, "k", "m", [1, 4, 16], requests=4, input_tokens=32, output_tokens=3,
                          out_dir=str(tmp_path), **quiet)
    assert seeds == [0, 1, 2]
    p0, p1 = (loadtest.make_prompt(32, random.Random(s)) for s in (0, 1))
    assert p0 != p1 and len(p0.split()) == len(p1.split())
    text = write_report(recs, str(tmp_path), thinking=True).read_text(encoding="utf-8")
    assert "Each users level used fresh prompts to avoid prompt-cache effects." in text
    assert "m is a thinking model; TTFT = time to first streamed token, including reasoning tokens." in text


def test_429s_are_counted_separately_with_retry_after(tmp_path):
    with MockServer(concurrent=8, rate_limit_after=4) as srv:
        rec, = run_levels(srv.base_url, "k", "m", [2], requests=8, input_tokens=16, output_tokens=5,
                          out_dir=str(tmp_path), **quiet)
    L = rec["load"]
    assert (L["ok"], L["errors"], L["rate_limited"], L["retry_after"]) == (4, 4, 4, ["2"])
    text = write_report([rec], str(tmp_path)).read_text(encoding="utf-8")
    assert "| 4/8 | 4 |" in text and "Retry-After values sent with 429s: 2 s." in text


def test_rejected_ignore_eos_reruns_without_it_and_reports_real_lengths(tmp_path):
    with MockServer(concurrent=8, reject_ignore_eos=True) as srv:
        rec, = run_levels(srv.base_url, "k", "m", [2], requests=4, input_tokens=16, output_tokens=10,
                          out_dir=str(tmp_path), **quiet)
    assert rec["ignore_eos"] is False and rec["load"]["errors"] == 0
    text = write_report([rec], str(tmp_path)).read_text(encoding="utf-8")
    assert "5.0 (no ignore_eos)" in text  # the mock stops at half the maximum without ignore_eos


def test_finding_rounds_down_and_uses_only_the_data():
    def rec(u, tps, p95, limited=0):
        return {"users": u, "load": {"output_tok_per_s": tps, "ttft_p95_s": p95, "ok": 16, "requests": 16,
                                     "rate_limited": limited}}
    text = finding([rec(1, 100.9, 0.5), rec(16, 939.9, 1.25, limited=2)])
    assert "100 to 939 tok/s (9.3x)" in text and "2 of 32 requests were rate-limited" in text


def test_cli_load_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(jarvis, "api_key", lambda: "k")
    with MockServer(concurrent=4) as srv:
        r = CliRunner().invoke(app, ["load", "--model", "m", "--base-url", srv.base_url, "--users", "1,2",
                                     "--requests", "4", "--output-tokens", "5", "--out", str(tmp_path)])
    assert r.exit_code == 0, r.output
    assert (tmp_path / "REPORT.md").exists()


def test_replay_renders_saved_results_without_api_calls(tmp_path, monkeypatch):
    with MockServer(concurrent=8) as srv:
        run_levels(srv.base_url, "k", "m", [1, 4], requests=4, input_tokens=16, output_tokens=5,
                   out_dir=str(tmp_path), **quiet)

    def no_api():
        raise AssertionError("replay must not call the API")
    monkeypatch.setattr(jarvis, "api_key", no_api)
    monkeypatch.setattr(jarvis, "client", no_api)
    r = CliRunner().invoke(app, ["load", "--replay", str(tmp_path)])
    assert r.exit_code == 0, r.output
    assert "TTFT p95" in r.output and "429s" in r.output and "Finding:" in r.output and "n=4" in r.output
    assert CliRunner().invoke(app, ["load"]).exit_code != 0  # neither --model nor --replay


def test_doctor_explains_api_errors_when_logs_are_empty():
    msg = diagnose("", "m", api_error="Failed to create filesystem for deployment: Not enough credits to "
                                      "create a filesystem.")
    assert "balance is too low" in msg and "No GPU started" in msg and len(msg.splitlines()) == 1
    assert diagnose("", "m", api_error="quota exceeded") == "Jarvislabs reported: quota exceeded"
    assert "may still be starting" in diagnose("", "m")


def test_table_and_finding_agree_on_rounded_down_tok_s(tmp_path):
    def rec(u, tps):
        return {"model": "m", "base_url": "u", "users": u, "requests": 16, "input_tokens": 512, "output_tokens": 64,
                "ignore_eos": True, "timestamp_ist": "t", "load": {
                    "output_tok_per_s": tps, "ttft_p50_s": 0.1, "ttft_p95_s": 0.2, "errors": 0, "requests": 16,
                    "ok": 16, "rate_limited": 0, "retry_after": [], "prompt_tokens_mean": 539.0,
                    "output_tokens": 1024, "sample_errors": []}}
    text = write_report([rec(1, 132.6), rec(16, 861.2)], str(tmp_path)).read_text(encoding="utf-8")
    assert "| 1 | 132 |" in text and "from 132 to 861 tok/s" in text
