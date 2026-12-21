"""Dev-only: build the one-page customer PDF from the saved `jlbench load` results. No API calls.

    python scripts/make_report_pdf.py [tf_results] [docs/token-factory-load-test.pdf] [--preview page.png]

Every number on the page is read from tf_results/users*.json. Uses only matplotlib (already a dependency).
"""

from __future__ import annotations

import json
import math
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jlbench.endpoint import finding  # noqa: E402

BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
A4 = (8.27, 11.69)
FOOTER = "Ritesh S · github.com/riit3sh/jl-bench"


def load(results_dir: str) -> list[dict]:
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in Path(results_dir).glob("users*.json")]
    return sorted(recs, key=lambda r: r["users"])


def page(recs: list[dict]):
    first, last = recs[0], recs[-1]
    L = [r["load"] for r in recs]
    fig = plt.figure(figsize=A4)
    wrap = lambda s, w=98: "\n".join(textwrap.wrap(s, w))  # noqa: E731
    y = 0.95

    def text(s, size=10, color=INK, weight="normal", gap=0.0):
        nonlocal y
        fig.text(0.07, y, s, fontsize=size, color=color, weight=weight, va="top", linespacing=1.45)
        y -= gap

    text(f"Token Factory under concurrent load: {first['model']}", 16, weight="bold", gap=0.03)
    text(f"Jarvislabs Token Factory · {first['timestamp_ist']} · n={first['requests']} requests per level",
         9, MUTED, gap=0.045)
    text("Finding", 11, weight="bold", gap=0.022)
    text(wrap(finding(recs)), 10, gap=0.075)

    # Results table
    cols = ["users", "output tok/s", "TTFT p50", "TTFT p95", "errors", "429s", "n"]
    rows = [[str(r["users"]), str(math.floor(x["output_tok_per_s"])), f"{x['ttft_p50_s']:.2f}s",
             f"{x['ttft_p95_s']:.2f}s", f"{x['errors']}/{x['requests']}", str(x["rate_limited"]), str(x["ok"])]
            for r, x in zip(recs, L)]
    tax = fig.add_axes([0.07, y - 0.13, 0.86, 0.13])
    tax.axis("off")
    table = tax.table(cellText=rows, colLabels=cols, loc="upper left", cellLoc="right", colLoc="right")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.6)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_text_props(color=INK, weight="bold" if row == 0 else "normal")
    y -= 0.15

    # Chart: two small multiples, one measure each (never a dual axis)
    users = [r["users"] for r in recs]
    panels = [("Total output tokens/sec", [x["output_tok_per_s"] for x in L], "{:.0f}"),
              ("TTFT p95, seconds", [x["ttft_p95_s"] for x in L], "{:.2f}")]
    for i, (title, vals, _) in enumerate(panels):
        ax = fig.add_axes([0.07 + i * 0.47, y - 0.26, 0.39, 0.24])
        ax.plot(users, vals, color=BLUE, linewidth=2, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=2)
        ax.set_xscale("log", base=2)
        ax.set_xticks(users, [str(u) for u in users])
        ax.minorticks_off()
        ax.set_ylim(0, max(vals) * 1.15)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("concurrent users", fontsize=9, color=MUTED)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=9, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    y -= 0.32

    eos = "with ignore_eos" if all(r["ignore_eos"] for r in recs) else "(ignore_eos rejected on some levels)"
    mean_out = sum(x["output_tokens"] for x in L) / sum(x["ok"] for x in L)
    text("Method", 11, weight="bold", gap=0.022)
    text("\n".join([
        wrap(f"Each level ({', '.join(map(str, users))} users) sent {first['requests']} streaming requests with "
             f"fresh prompts (new seed per level, same length and vocabulary), so the prompt cache can't favour "
             f"later levels."),
        wrap(f"Prompts of {first['input_tokens']} random words ({L[0]['prompt_tokens_mean']:.0f} server-counted "
             f"tokens); replies capped at {first['output_tokens']} output tokens {eos} (measured mean "
             f"{math.floor(mean_out * 10) / 10:.1f})."),
        wrap("Measured at the client, from India, with jlbench load."),
    ]), 9.5, gap=0.115)
    text("Limitations", 11, weight="bold", gap=0.022)
    text("\n".join([
        wrap(f"One run on a shared endpoint at one time of day, n={first['requests']} per level; the "
             f"{last['users']}-user level lasted {last['load']['wall_s']:.1f} s, so read this as a snapshot, "
             f"not a capacity limit."),
        wrap("TTFT includes network time from the client; for a thinking model it is the first streamed token, "
             "reasoning included."),
    ]), 9.5)
    fig.text(0.07, 0.035, FOOTER, fontsize=9, color=MUTED)
    return fig


def main(argv: list[str]) -> None:
    preview = argv[argv.index("--preview") + 1] if "--preview" in argv else None
    args = [a for a in argv if a not in ("--preview", preview)]
    results_dir = args[0] if args else "tf_results"
    out = Path(args[1] if len(args) > 1 else "docs/token-factory-load-test.pdf")
    fig = page(load(results_dir))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    if preview:
        fig.savefig(preview, dpi=110)
    print(f"wrote {out}" + (f" and {preview}" if preview else ""))


if __name__ == "__main__":
    main(sys.argv[1:])
