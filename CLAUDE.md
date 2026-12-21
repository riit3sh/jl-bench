# jl-bench: rules for Claude Code

Purpose: measure LLM inference on Jarvislabs under concurrent load, in one command each.
`jlbench load` load-tests an endpoint that is already running (Token Factory by default) across users levels;
`jlbench sweep` deploys a model once per Serverless `--concurrent` value and finds the most tokens/sec within a
latency target. Small, correct, honest > feature-rich.

## Map
- `jlbench/sweep.py`: deploy per `--concurrent`, wait for first token, load test, delete in `finally`.
- `jlbench/loadtest.py`: closed-loop streaming load test (TTFT, tokens/s, ITL, errors).
- `jlbench/report.py`: REPORT.md, chart.png, terminal summary, recommendation, headline.
- `jlbench/doctor.py`: wraps RunPod's classifier; Jarvislabs-specific memory advice.
- `jlbench/startup_errors.py`, `tests/test_startup_errors.py`: RunPod MIT code. Do not edit; wrap instead.
- `jlbench/jarvis.py`: the only file that calls the `jarvislabs` SDK.
- `jlbench/endpoint.py`: `jlbench load`, load-tests an already-running endpoint (Token Factory by default).
- `jlbench/mock_server.py`: fake OpenAI server for `--dry-run` and tests.

## Hard rules
1. Never change how anything is measured (loadtest.py, the cost formula, the recommend() rule) without saying
   why and showing before/after numbers from `--dry-run`.
2. Never remove or weaken delete-in-`finally` in sweep.py or the `cleanup` command.
3. Never invent numbers: no default prices, no estimates presented as measurements. Mock output stays labelled MOCK.
4. Use only real `jl`/SDK APIs. Check `jl deploy create --help` and the installed `jarvislabs` source before using a flag.
5. `python -m pytest -q` must pass after every change; add a test for every behaviour you add.
6. Ask the user before anything that costs money (`jlbench sweep` without `--dry-run`) or publishes (git push).
7. Pareto: do not add features. Prefer deleting code. Every line must serve the demo or correctness.
8. After each change, explain the diff in plain English in five lines or fewer.
