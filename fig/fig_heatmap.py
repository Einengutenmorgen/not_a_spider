"""Paper figure: probe accuracy per named position x layer, one panel per model (strict, family h).

    python3 fig_heatmap.py /tmp/hau [--cond strict] [--family h] [--delta [--baseline word|char_wb|bge|own|glove]]

Only positions every model has (Qwen's think tokens are NaN for Olmo), each segment named by its last token, so
there is one counting direction and no sparse cells. --delta: accuracy minus a baseline
(input for prompt positions, input + answer for answer positions), read from text_baseline.csv /
embedding_baseline.csv, mean test accuracy over folds. Writes fig_heatmap_<cond>_<family>[_delta_<baseline>].pdf/png.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

MODELS = [("olmo7", "Olmo-3-7B"), ("olmo32", "Olmo-3.1-32B"), ("qwen4", "Qwen3.5-4B"), ("qwen27", "Qwen3.8-27B")]
ROWS = [  # (coord, label, group)
    ("end_of_ident", "end of identifier", "content"),
    ("end_of_question", "end of question", "content"),
    ("end_user_formatting", "<|im_end|>", "turn boundary"),
    ("newline", r"\n", "turn boundary"),
    ("begin_assistant_formatting", "<|im_start|>", "turn boundary"),
    ("assistant_role", "assistant", "turn boundary"),
    ("assistant_header_newline", r"\n", "turn boundary"),
    ("think_open", "<think>", "turn boundary"),
    ("think_open_newline", r"\n\n", "turn boundary"),
    ("think_close", "</think>", "turn boundary"),
    ("think_close_newline", r"\n\n", "turn boundary"),
    ("end_of_answer", "end of answer", "answer"),
    ("end_assistant_formatting", "<|im_end|>", "answer"),
]
NAMES = {"word": "TF-IDF word", "char_wb": "TF-IDF char", "bge": "bge", "own": "own input embeddings", "glove": "GloVe"}


def baseline(D, cond, field, name):
    """Mean test accuracy over the folds of `cond` (tfidf-<name> or emb-<name>)."""
    files = [d / f for f in ("text_baseline.csv", "embedding_baseline.csv") for d in (D, D.parent) if (d / f).exists()]
    b = pd.concat(pd.read_csv(f) for f in files)
    b = b[(b["split"] == "test") & (b["condition"].str.split("/").str[0] == cond) & (b["field"] == field)
          & (b["feature"].str.split("-", n=1).str[1] == name)]
    assert len(b), f"no {field} {name} baseline for {cond} in {D}"
    return b["acc"].mean()

N = {"strict": "n = 18,860 test prompts (96 held-out identifiers) per cell",
     "ident": "n = 94,300 test prompts (96 held-out identifiers) per cell"}

ap = argparse.ArgumentParser()
ap.add_argument("runs", type=Path)
ap.add_argument("--cond", default="strict")
ap.add_argument("--family", default="h")
ap.add_argument("--delta", action="store_true")
ap.add_argument("--baseline", default="word", choices=list(NAMES))
args = ap.parse_args()

panels = []
for key, name in MODELS:
    D = args.runs / key / "results_segments"
    f = D / "all_results.csv"
    if not f.exists():
        print(f"{name}: {f} missing, skipped")
        continue
    d = pd.read_csv(f).query("cond == @args.cond and family == @args.family")
    M = d.pivot_table(index="coord", columns="layer", values="acc").reindex([r[0] for r in ROWS])
    if args.delta:
        b_in, b_full = (baseline(D, args.cond, fld, args.baseline) for fld in ("input", "full"))
        print(f"{name}: {args.baseline} baseline input {b_in:.3f}, input + answer {b_full:.3f}")
        base = np.array([b_full if g == "answer" else b_in for _, _, g in ROWS])
        M = M.sub(base, axis=0)
    panels.append((name, M))

if args.delta:
    lo = min(np.nanmin(M.to_numpy()) for _, M in panels)
    hi = max(np.nanmax(M.to_numpy()) for _, M in panels)
    # zero = white; each side gets its own scale, so the few positive cells are not washed out by the many negative ones
    cmap, norm, clab = "RdBu_r", TwoSlopeNorm(0, min(lo, -0.01), max(hi, 0.01)), f"accuracy − {NAMES[args.baseline]} baseline"
else:
    norm = plt.Normalize(1 / 24, max(np.nanmax(M.to_numpy()) for _, M in panels))
    cmap, clab = "viridis", "probe accuracy (chance = 1/24)"
cm = plt.get_cmap(cmap).copy()
cm.set_bad("#e6e6e6")

fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels) + 1.2, 4.6), sharey=True,
                         gridspec_kw=dict(wspace=0.08))
axes = np.atleast_1d(axes)
for ax, (name, M) in zip(axes, panels):
    L = M.shape[1]
    im = ax.imshow(M.to_numpy(), aspect="auto", cmap=cm, norm=norm, interpolation="nearest")
    ticks = [0, L // 4, L // 2, 3 * L // 4, L - 1]
    ax.set_xticks(ticks, [M.columns[t] for t in ticks])
    ax.set_title(name, fontsize=10)
    ax.set_xlabel("layer")
    for y in (1.5, 10.5):                                   # content | turn boundary | answer
        ax.axhline(y, color="white", lw=1.5)
    if "Olmo" in name:
        ax.text(L / 2, 8.5, "no think block", ha="center", va="center", fontsize=8, color="#666")
axes[0].set_yticks(range(len(ROWS)), [r[1] for r in ROWS], fontsize=8)
for y, g in ((0.5, "content"), (6, "turn boundary"), (11.5, "answer")):
    axes[0].annotate(g, xy=(-0.62, y), xycoords=("axes fraction", "data"), rotation=90, ha="center",
                     va="center", fontsize=8, color="#444")
cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
cb.set_label(clab)
fig.suptitle(f"{args.cond}, {'hidden state h' if args.family == 'h' else 'residual delta d'}; {N[args.cond]}", fontsize=9, y=0.995)
out = Path(f"fig_heatmap_{args.cond}_{args.family}{'_delta_' + args.baseline if args.delta else ''}")
for ext in ("pdf", "png"):
    fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
print(f"-> {out}.pdf/.png")