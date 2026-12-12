"""Paper figure: activation patching at the turn boundary, flip rate per patched layer, one panel per model.

    python3 fig_patching.py /tmp/hau/patching_summary.csv [--style lines|bars] [--runs /tmp/hau]

Reads the summary the notebook writes (section 11; flip_lo/flip_hi = 95% bootstrap over recipient clusters).
lines: flip rate over relative depth, shaded 95% intervals. bars: grouped bars per patched layer with error bars.
Controls: end_of_question and same-animal donor; the unpatched rate is a dotted line. Writes fig_patching_<style>.pdf/png.
--runs: also show the swap of the best probe position alone (red, hatched) and, per panel, where the probe reads best
(compare_template.csv, family h): readable is not the same as used. Writes fig_patching_<style>_best.pdf/png.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS = ["Olmo-3-7B", "Olmo-3.1-32B", "Qwen3.5-4B", "Qwen3.8-27B"]
KEYS = dict(zip(MODELS, ["olmo7", "olmo32", "qwen4", "qwen27"]))
TOKEN = {"newline": r"\n between turns", "assistant_header_newline": r"\n after 'assistant'", "think_close": "</think>",
         "begin_assistant_formatting": "<|im_start|>", "assistant_role": "assistant", "end_user_formatting": "<|im_end|>"}
SERIES = [  # (kind, position, label, colour, line width)
    ("cross", "span", "whole boundary span", "#6a3d9a", 2.4),
    ("cross", "last", "last prompt token only", "#ff7f00", 1.8),
    ("cross", "span_nolast", "span without last token", "#1f78b4", 1.8),
    ("cross", "eoq", "control: end of question", "#9e9e9e", 1.2),
    ("same", "span", "control: same-animal donor", "#4d4d4d", 1.2),
]

ap = argparse.ArgumentParser()
ap.add_argument("summary", type=Path)
ap.add_argument("--style", default="lines", choices=["lines", "bars"])
ap.add_argument("--runs", type=Path, default=None)
args = ap.parse_args()
S = pd.read_csv(args.summary, keep_default_na=False, na_values=[""])
if args.runs:
    SERIES.insert(3, ("cross", "best", "best probe position only", "#e31a1c", 1.8))

fig, axes = plt.subplots(1, len(MODELS), figsize=(13, 3.3), sharey=True, gridspec_kw=dict(wspace=0.08))
for ax, m in zip(axes, MODELS):
    g = S[S["model"] == m]
    if g.empty:
        ax.set_title(f"{m} (missing)")
        continue
    clean = g[g["kind"] == "clean"]["flip"]
    rows = g[g["kind"] != "clean"].assign(layer=lambda x: x["layer"].astype(int))
    layers = sorted(rows["layer"].unique())
    if args.style == "lines":
        for kind, pos, lab, col, lw in SERIES:
            r = rows[(rows["kind"] == kind) & (rows["position"] == pos)].sort_values("rel_depth")
            ax.plot(r["rel_depth"], r["flip"], color=col, lw=lw, marker="o", ms=3.5, label=lab)
            ax.fill_between(r["rel_depth"], r["flip_lo"], r["flip_hi"], color=col, alpha=0.18, lw=0)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".5", ".75", "1"])
        ax.set_xlabel("relative depth of the patched layer")
    else:
        w = 0.8 / len(SERIES)
        for i, (kind, pos, lab, col, _) in enumerate(SERIES):
            r = rows[(rows["kind"] == kind) & (rows["position"] == pos)].set_index("layer").reindex(layers)
            x = np.arange(len(layers)) + (i - (len(SERIES) - 1) / 2) * w
            ax.bar(x, r["flip"], w, color=col, label=lab, hatch="///" if pos == "best" else None, edgecolor="white", lw=0,
                   yerr=[r["flip"] - r["flip_lo"], r["flip_hi"] - r["flip"]], error_kw=dict(lw=0.8, capsize=1.5))
        ax.set_xticks(range(len(layers)), [f"L{k}" for k in layers])
        ax.set_xlabel("patched layer")
    if len(clean):
        ax.axhline(clean.iloc[0], color="k", ls=":", lw=0.9, label="no patch")
    if args.runs and (f := args.runs / KEYS[m] / "results_segments" / "compare_template.csv").exists():
        t = pd.read_csv(f).query("family == 'h'").sort_values("delta").iloc[-1]
        last = " (= last)" if m.startswith("Olmo-3.1") else ""
        ax.text(0.03, 0.97, f"probe reads best at {TOKEN.get(t['coord'], t['coord'])}{last}\n"
                f"{t['layer']}: acc {t['acc_probe']:.2f}, {t['delta']:+.2f} vs TF-IDF",
                transform=ax.transAxes, va="top", fontsize=7, color="#e31a1c")
    ax.set_title(m, fontsize=10)
    ax.set_ylim(0, 0.95 if args.runs else 0.85)
    ax.grid(axis="y", alpha=0.25)
axes[0].set_ylabel("flip rate\n(answer moves to donor's animal)")
handles = {}
for ax in axes:
    for h, lab in zip(*ax.get_legend_handles_labels()):
        handles.setdefault(lab, h)
fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=len(handles), fontsize=8, frameon=False,
           bbox_to_anchor=(0.5, -0.17))
fig.suptitle("Activation patching of the turn boundary; n = 200 pairs per model, 95% intervals over recipient clusters",
             fontsize=9, y=1.01)
out = Path(f"fig_patching_{args.style}{'_best' if args.runs else ''}")
for ext in ("pdf", "png"):
    fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
print(f"-> {out}.pdf/.png")