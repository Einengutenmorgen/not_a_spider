"""Probe vs text baseline at the turn boundary, corrected for the choice of position AND layer.

    SEG_DIR=<run>/results_segments python3 compare_template.py [--coords c1 c2 ...] [--perm 10000]

compare_errors.py corrects for the layer only, so picking the best of several positions afterwards is not covered.
Here one max-T null runs over every (position, layer) of a region at once:
  - unit: the (animal, identifier) cluster; one random sign per cluster, shared by all positions (they hold the
    same strict test cases), applied to the cluster's summed probe-minus-baseline difference
  - statistic: the largest difference over all positions x layers of the family
  - p_region of a position: share of null maxima >= its observed best difference (single-step max-T, family-wise
    over the whole region); p_layer: the same null restricted to the position's own layers (= compare_errors.py)
Region (default): the tokens between the user turn and the answer -- end_user_formatting, newline and the assistant
header (Qwen: with the think block). They all read the same text, so all are compared with input_word.
Families h, d, and hd (both pooled, the strictest). Writes compare_template.csv into SEG_DIR.
Other baselines: --pred-file embedding_baseline_predictions.csv --baseline input_bge (name = field_feature without
the tfidf-/emb- prefix) -> compare_template_input_bge.csv.
"""
import argparse

import numpy as np
import pandas as pd

import segments_common as sc

REGION = ["end_user_formatting", "newline", "begin_assistant_formatting", "assistant_role", "assistant_header_newline",
          "think_open", "think_open_newline", "think_close", "think_close_newline"]
ap = argparse.ArgumentParser()
ap.add_argument("--coords", nargs="+", default=REGION)
ap.add_argument("--baseline", default="input_word")
ap.add_argument("--pred-file", default="text_baseline_predictions.csv")
ap.add_argument("--perm", type=int, default=10000)
args = ap.parse_args()
rng = np.random.default_rng(0)

done = {f.stem for f in (sc.D / "results").glob("*.csv")}
bp = pd.read_csv(sc.D / args.pred_file)
bp = bp[bp["condition"].str.startswith("strict")]
bp = bp[bp["field"] + "_" + bp["feature"].str.split("-", n=1).str[1] == args.baseline]
assert len(bp), f"{args.baseline} not in {args.pred_file}"
base = pd.Series((bp["y_true"] == bp["y_pred"]).to_numpy(), index=pd.MultiIndex.from_arrays([bp["condition"], bp["uid"]]))
coords = [c for c in args.coords if c in done]
kid = {k: i for i, k in enumerate(sorted(set(zip(sc.animal, sc.ident))))}           # global cluster ids
cases, cols = {}, []                                    # cols: (coord, feature index, feature name) per column of T
blocks = []
for c in coords:
    cs = sc.load_cases(c)
    if cs is None:
        continue
    cl = np.array([kid[k] for k in zip(sc.animal[cs["rows"]], sc.ident[cs["rows"]])])
    cb = base.reindex(pd.MultiIndex.from_arrays([cs["fold"], sc.uids[cs["rows"]]]))
    assert cb.notna().all(), f"{c}: test cases without a {args.baseline} prediction"
    cb = cb.to_numpy(bool)
    n = len(cl)
    S = np.zeros((len(kid), len(cs["feats"])))
    np.add.at(S, cl, (cs["ok"].astype(np.int8) - cb[None, :]).T)                  # summed difference per cluster
    blocks.append(S / n)                                                            # column sums = delta
    cols += [(c, j, f) for j, f in enumerate(cs["feats"])]
    cases[c] = dict(n=n, nc=len(set(cl)), ok=cs["ok"], cb=cb)
T = np.hstack(blocks)                                                               # [clusters, positions x layers]
delta = T.sum(0)
null = rng.choice([-1, 1], size=(args.perm, len(kid))) @ T                          # [perm, columns]
p = lambda obs, nm: (1 + (nm >= obs).sum()) / (args.perm + 1)

out = []
for fam in ("h", "d", "hd"):
    in_fam = np.array([f[0] in fam for _, _, f in cols])
    region_max = null[:, in_fam].max(1)
    for c in cases:
        own = np.array([cc == c for cc, _, _ in cols]) & in_fam
        b = np.flatnonzero(own)[delta[own].argmax()]
        _, j, f = cols[b]
        r = cases[c]
        out.append(dict(coord=c, family=fam, layer=f, n_test=r["n"], n_clusters=r["nc"], acc_probe=r["ok"][j].mean(),
                        acc_base=r["cb"].mean(), delta=delta[b], p_layer=p(delta[b], null[:, own].max(1)),
                        p_region=p(delta[b], region_max)))
t = pd.DataFrame(out).round(4)
name = "compare_template.csv" if args.baseline == "input_word" else f"compare_template_{args.baseline}.csv"
t.to_csv(sc.D / name, index=False)
print(f"region: {', '.join(cases)} | baseline {args.baseline} | {args.perm} sign flips over clusters")
print(t.to_string(index=False))
print(f"-> {sc.D / name}")
