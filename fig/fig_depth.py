"""Paper figure: probe accuracy over relative depth at a few positions, one panel per model.

    python3 fig_depth.py /tmp/hau [--cond strict] [--family h]

Lines: end of identifier, end of question, \\n between the turns, and the model's best turn-boundary token
(from compare_template.csv) where that is another token. Dashed: TF-IDF word baseline on the input; dotted: chance.
Writes fig_depth_<cond>_<family>.pdf/png.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

MODELS = [("olmo7", "Olmo-3-7B"), ("olmo32", "Olmo-3.1-32B"), ("qwen4", "Qwen3.5-4B"), ("qwen27", "Qwen3.8-27B")]
LINES = [("end_of_ident", "end of identifier", "#9e9e9e", "-"),
         ("end_of_question", "end of question", "#9e9e9e", ":"),
         ("newline", r"\n between turns", "#1f77b4", "-")]
BEST = "#d62728"
LABEL = {"assistant_header_newline": r"\n after assistant", "think_close": "</think>",
         "begin_assistant_formatting": "<|im_start|>", "newline": r"\n between turns"}
BASE = {"strict": 0.588, "ident": 0.612}
N = {"strict": "n = 18,860 test prompts, 96 held-out identifiers", "ident": "n = 94,300 test prompts, 96 held-out identifiers"}

ap = argparse.ArgumentParser()
ap.add_argument("runs", type=Path)
ap.add_argument("--cond", default="strict")
ap.add_argument("--family", default="h")
args = ap.parse_args()

fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True, gridspec_kw=dict(wspace=0.1))
for ax, (key, name) in zip(axes, MODELS):
    D = args.runs / key / "results_segments"
    if not (D / "all_results.csv").exists():
        ax.set_title(f"{name} (missing)")
        continue
    d = pd.read_csv(D / "all_results.csv").query("cond == @args.cond and family == @args.family")
    L = d["layer"].max()
    lines = list(LINES)
    if (D / "compare_template.csv").exists():
        t = pd.read_csv(D / "compare_template.csv").query("family == @args.family").sort_values("delta").iloc[-1]
        if t["coord"] != "newline":
            lines.append((t["coord"], "best turn-boundary token", BEST, "-"))
            ax.text(0.03, 0.95, LABEL.get(t["coord"], t["coord"]), transform=ax.transAxes, color=BEST, fontsize=8, va="top")
    for coord, lab, col, ls in lines:
        r = d[d["coord"] == coord].sort_values("layer")
        ax.plot(r["layer"] / L, r["acc"], color=col, ls=ls, lw=2 if col != "#9e9e9e" else 1.4, label=lab)
    ax.axhline(BASE[args.cond], color="k", ls="--", lw=1, label="TF-IDF (input)")
    ax.axhline(1 / 24, color="k", ls=":", lw=0.8, label="chance")
    ax.set_title(name, fontsize=10)
    ax.set_xlabel("relative depth (layer / L)")
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".5", ".75", "1"])
    ax.grid(alpha=0.25)
axes[0].set_ylabel("probe accuracy")
handles = {}
for ax in axes:
    for h, lab in zip(*ax.get_legend_handles_labels()):
        handles.setdefault(lab, h)
fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=len(handles), fontsize=8, frameon=False,
           bbox_to_anchor=(0.5, -0.16))
fig.suptitle(f"{args.cond}, {'hidden state h' if args.family == 'h' else 'residual delta d'}; {N[args.cond]} per point",
             fontsize=9, y=1.01)
out = Path(f"fig_depth_{args.cond}_{args.family}")
for ext in ("pdf", "png"):
    fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
print(f"-> {out}.pdf/.png")
