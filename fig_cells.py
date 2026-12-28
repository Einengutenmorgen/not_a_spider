"""Fig. 1: probe accuracy minus the main baseline per position x layer, all four models (strict, pooled over folds).

    python3 fig_cells.py --data results_segments            # collapsed rows (main text)
    python3 fig_cells.py --data results_segments --full     # every position its own row (appendix)
    python3 fig_cells.py --data results_segments --flip     # positions on x, depth on y
    python3 fig_cells.py --data results_segments --stack    # models stacked vertically (single column: --width 3.3)

Input per model: compare_cells_all_stepdown_<model>.csv (compare_cells.py --coords all --studentize --stepdown):
one row per (position, feature) with acc_probe, acc_base, delta and p_hd (studentized step-down max-T over all
positions x layers x {h, d}). Answer positions and positions with < 30 test pairs are not in these files.

Colour = delta of the hidden state h (diverging, 0 = baseline). Thin outline = h above the baseline (uncorrected).
Thick outline = h significant after correction. Dot = significant only in the update d at that layer.
Star = the model's strongest significant cell (h or d). Collapsed rows show the maximum over their positions and
are outlined if any of their positions is.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D

MODELS = [("olmo7", "Olmo-3-7B", 32), ("olmo32", "Olmo-3.1-32B", 64),
          ("qwen4", "Qwen3.5-4B", 32), ("qwen27", "Qwen3.8-27B", 64)]
SKIP = ("end_assistant_formatting",)      # after the answer: needs the prompt+answer baseline, not shown here
TURN = [("end_user_formatting", "<|im_end|>", "end of user turn"),
        ("newline", "\\n", "turn separator"),
        ("begin_assistant_formatting", "<|im_start|>", "start of assistant turn"),
        ("assistant_role", "assistant", "role"),
        ("assistant_header_newline", "\\n", "header newline"),
        ("think_open", "<think>", "think open (Qwen)"),
        ("think_open_newline", "\\n\\n", ""),
        ("think_close", "</think>", "think close"),
        ("think_close_newline", "\\n\\n", "last prompt token (Qwen)")]
QWEN_ONLY = {"think_open", "think_open_newline", "think_close", "think_close_newline"}
CMAP = LinearSegmentedColormap.from_list("div", ["#a3292a", "#ec4647", "#f4a3a3", "#efefef",
                                                 "#84b9f3", "#257de0", "#0f4a96"])
TXT, TXT2, NA = "#191919", "#666666", "#d9d9d9"


def is_ident(c):
    return c == "start_of_ident" or c.startswith("intermediate_ident")


def is_question(c):
    return c.startswith("intermediate_question")


def rows(full, coords):
    """[(row label, token text, members)] in prompt order; group boundaries after identifier and question rows."""
    def mid(prefix):
        ks = [int(c.rsplit("_", 1)[1]) for c in coords if c.startswith(prefix)]
        return [f"{prefix}_{k}" for k in sorted(k for k in ks if k > 0)] + \
               [f"{prefix}_{k}" for k in sorted(k for k in ks if k < 0)]
    if full:
        ident = ["start_of_ident"] + mid("intermediate_ident") + ["end_of_ident"]
        quest = ["after_ident"] + mid("intermediate_question") + ["end_of_question"]
        content = [(c.replace("intermediate_", "").replace("_", " "), "", [c]) for c in ident + quest]
        split = [len(ident), len(ident) + len(quest)]
    else:
        content = [("other identifier tokens", "", [c for c in coords if is_ident(c)]),
                   ("end of identifier", "", ["end_of_ident"]),
                   ("first question token", "", ["after_ident"]),
                   ("other question tokens", "", [c for c in coords if is_question(c)]),
                   ("end of question", "", ["end_of_question"])]
        split = [2, 5]
    return content + [(d, t, [c]) for c, t, d in TURN], split


def grids(d, layout, L):
    """Per row x layer: delta (h, max over members), above (h), significant (h), significant in d only."""
    n = len(layout)
    D, sig_h, sig_d = (np.full((n, L), np.nan), np.zeros((n, L), bool), np.zeros((n, L), bool))
    for i, (_, _, members) in enumerate(layout):
        g = d[d["coord"].isin(members)]
        h, dd = g[g["family"] == "h"], g[g["family"] == "d"]
        if len(h):
            D[i, :] = h.groupby("k")["delta"].max().reindex(range(L)).to_numpy()
            sig_h[i, sorted(set(h.loc[h["p_hd"] < ARGS.alpha, "k"]))] = True
        sig_d[i, sorted(set(dd.loc[dd["p_hd"] < ARGS.alpha, "k"]))] = True
    return D, D > 0, sig_h, sig_d & ~sig_h


def outline(ax, M, L, lw, color):
    """Draw the border of the True region of M (rows x layers) on the cell grid (positions x depth if --flip)."""
    n = M.shape[0]
    P = np.pad(M, 1)
    for i in range(n):
        for k in range(L):
            if not M[i, k]:
                continue
            x0, x1, y0, y1 = k / L, (k + 1) / L, i - .5, i + .5
            if ARGS.flip:                      # same borders, axes swapped: x = position, y = depth
                for a, b in edges(P, i, k, x0, x1, y0, y1):
                    ax.plot([a[1], b[1]], [a[0], b[0]], color=color, lw=lw, solid_capstyle="butt")
                continue
            if not P[i, k + 1]:
                ax.plot([x0, x1], [y0, y0], color=color, lw=lw, solid_capstyle="butt")
            if not P[i + 2, k + 1]:
                ax.plot([x0, x1], [y1, y1], color=color, lw=lw, solid_capstyle="butt")
            if not P[i + 1, k]:
                ax.plot([x0, x0], [y0, y1], color=color, lw=lw, solid_capstyle="butt")
            if not P[i + 1, k + 2]:
                ax.plot([x1, x1], [y0, y1], color=color, lw=lw, solid_capstyle="butt")


def edges(P, i, k, x0, x1, y0, y1):
    """Border segments of cell (i, k) as ((x, y), (x, y)) pairs."""
    out = []
    if not P[i, k + 1]:
        out.append(((x0, y0), (x1, y0)))
    if not P[i + 2, k + 1]:
        out.append(((x0, y1), (x1, y1)))
    if not P[i + 1, k]:
        out.append(((x0, y0), (x0, y1)))
    if not P[i + 1, k + 2]:
        out.append(((x1, y0), (x1, y1)))
    return out


SHORT = {"other identifier tokens": "other ident.", "end of identifier": "end ident.",
         "first question token": "1st question", "other question tokens": "other question",
         "end of question": "end question"}


STACK_LABEL = {"end of user turn": "<|im_end|>", "turn separator": "\\n  (separator)",
               "start of assistant turn": "<|im_start|>", "role": "assistant", "header newline": "\\n  (header)",
               "think open (Qwen)": "<think>", "think close": "</think>",
               "last prompt token (Qwen)": "\\n\\n  (last token)"}


def main():
    data = {}
    for key, name, L in MODELS:
        d = pd.read_csv(Path(ARGS.data) / ARGS.pattern.format(key))
        d = d[~d["coord"].isin(SKIP)].copy()
        d["k"] = d["layer"].str[1:].astype(int)
        data[key] = d
    coords = sorted(set().union(*(set(d["coord"]) for d in data.values())))
    layout, split = rows(ARGS.full, coords)
    n = len(layout)
    chance = 1 / 24 - next(iter(data.values()))["acc_base"].iloc[0]
    norm = TwoSlopeNorm(vmin=ARGS.vmin, vcenter=0, vmax=ARGS.vmax)

    F = ARGS.flip
    xy = (lambda depth, pos: (pos, depth)) if F else (lambda depth, pos: (depth, pos))
    S = ARGS.stack
    # per model: its rows. Stacked panels do not share rows, so the Olmo panels leave out the Qwen-only tokens;
    # side by side (shared y-axis) every panel keeps all rows and the Olmo ones are hatched.
    lay = {key: [r for r in layout if not (S and key.startswith("olmo") and r[2] and r[2][0] in QWEN_ONLY)]
           for key, _, _ in MODELS}
    if S:                                   # models stacked top to bottom, depth on x, positions as rows
        nr = [len(lay[key]) for key, _, _ in MODELS]
        fig, axes = plt.subplots(4, 1, figsize=(ARGS.width, sum(0.105 * k + 0.2 for k in nr) + 1.1), sharex=True,
                                 gridspec_kw=dict(hspace=0.08, height_ratios=nr), constrained_layout=True)
    else:
        h_in = (3.0 if F else 0.115 * n + 0.9) if not ARGS.full else 0.1 * n + 0.9
        fig, axes = plt.subplots(1, 4, figsize=(ARGS.width, h_in), sharey=True,
                                 gridspec_kw=dict(wspace=0.06), constrained_layout=True)
    plt.rcParams.update({"font.size": 7})
    for ax, (key, name, L) in zip(axes, MODELS):
        d = data[key]
        layout = lay[key]
        n = len(layout)
        ext = (-.5, n - .5, 0, 1) if F else (0, 1, n - .5, -.5)
        D, above, sig_h, sig_d = grids(d, layout, L)
        img = (lambda M: M.T) if F else (lambda M: M)
        ax.imshow(np.zeros((1, n)) if F else np.zeros((n, 1)), cmap=LinearSegmentedColormap.from_list("na", [NA, NA]),
                  extent=ext, aspect="auto", origin="lower" if F else "upper")
        im = ax.imshow(np.ma.masked_invalid(img(D)), cmap=CMAP, norm=norm, aspect="auto", extent=ext,
                       interpolation="nearest", origin="lower" if F else "upper")
        if key.startswith("olmo"):
            for i, (_, _, m) in enumerate(layout):
                if m and m[0] in QWEN_ONLY:
                    ax.add_patch(plt.Rectangle(xy(0, i - .5), *((1, 1)), fc="white", ec=NA, hatch="////", lw=0))
        outline(ax, above, L, 0.5, TXT2)
        outline(ax, sig_h, L, 1.4, TXT)
        yi, xk = np.nonzero(sig_d)
        ax.scatter(*xy((xk + .5) / L, yi), s=3, c=TXT, linewidths=0, zorder=3)
        s = d[d["p_hd"] < ARGS.alpha]
        if len(s):
            b = s.sort_values("stat").iloc[-1]
            row = next(i for i, (_, _, m) in enumerate(layout) if b["coord"] in m)
            ax.scatter(*xy((b["k"] + .5) / L, row), marker="*", s=40, c="white", edgecolors=TXT, linewidths=0.6,
                       zorder=4, clip_on=False)
        for y in split:
            (ax.axvline if F else ax.axhline)(y - .5, color="white", lw=1.5)
        if S:
            ax.set_title(name, fontsize=7, color=TXT, loc="left", pad=2)
            ax.set_yticks(range(n), [STACK_LABEL.get(lab, SHORT.get(lab, tok)) for lab, tok, _ in layout],
                          fontsize=5.5, color=TXT)
        else:
            ax.set_title(name, fontsize=7, color=TXT)
        depth = ([0, .25, .5, .75, 1], ["0", "¼", "½", "¾", "1"])
        if F:
            ax.set_yticks(*depth)
            ax.set_xticks(range(n), [SHORT.get(lab, tok or lab) for lab, tok, _ in layout], rotation=90, fontsize=5.5)
        else:
            ax.set_xticks(*depth)
        ax.tick_params(length=0, labelsize=6, colors=TXT2)
        for sp in ax.spines.values():
            sp.set_visible(False)
    if S:
        axes[-1].set_xlabel("relative depth (layer / number of layers)", fontsize=6.5, color=TXT2)
    else:
        (fig.supylabel if F else fig.supxlabel)("relative depth (layer / number of layers)", fontsize=7, color=TXT2)
    if not F and not S:
        labels = [f"{lab}  {tok}" if tok else lab for lab, tok, _ in layout]
        axes[0].set_yticks(range(n), labels, fontsize=6 if not ARGS.full else 4.5, color=TXT)
    cb = fig.colorbar(im, ax=list(axes), pad=0.01, **(dict(location="bottom", shrink=0.6, aspect=40) if S
                                                     else dict(shrink=0.9, aspect=25)))
    if S:
        cb.set_ticks([chance, 0, ARGS.vmax], labels=["chance", "baseline", f"+{ARGS.vmax:.2f}"])
    else:
        cb.set_ticks([chance, -0.25, 0, ARGS.vmax], labels=["chance", "−0.25", "baseline", f"+{ARGS.vmax:.2f}"])
    cb.ax.tick_params(labelsize=6, colors=TXT2, length=0)
    cb.outline.set_visible(False)
    cb.set_label("Δ accuracy vs. TF-IDF (h)", fontsize=6, color=TXT2)
    handles = [Line2D([], [], color=TXT2, lw=0.5, label="above baseline (uncorrected)"),
               Line2D([], [], color=TXT, lw=1.4, label=f"significant, corrected (p < {ARGS.alpha:g})"),
               Line2D([], [], marker="o", ms=2.5, color=TXT, lw=0, label="significant in update d only"),
               Line2D([], [], marker="*", ms=6, mfc="white", mec=TXT, mew=0.6, lw=0, label="strongest cell")]
    fig.legend(handles=handles, loc="outside upper center", ncol=2 if S else 4, frameon=False, fontsize=6)
    out = Path(ARGS.out + ("_full" if ARGS.full else "") + ("_flip" if ARGS.flip else "") + ("_stack" if ARGS.stack else ""))
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    print(f"-> {out}.pdf / .png  ({n} rows)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="results_segments", help="folder with the four compare_cells files")
    ap.add_argument("--pattern", default="compare_cells_all_stepdown_{}.csv")
    ap.add_argument("--full", action="store_true", help="every position its own row (appendix version)")
    ap.add_argument("--flip", action="store_true", help="positions on the x-axis, depth on the y-axis")
    ap.add_argument("--stack", action="store_true", help="models stacked top to bottom (positions as rows, depth on x)")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--vmin", type=float, default=-0.6, help="colour floor (chance is about -0.55)")
    ap.add_argument("--vmax", type=float, default=0.2)
    ap.add_argument("--width", type=float, default=6.3, help="inches; 6.3 = ACL two-column width")
    ap.add_argument("--out", default="results_segments/figs/fig_cells")
    ARGS = ap.parse_args()
    main()