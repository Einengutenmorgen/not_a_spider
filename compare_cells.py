"""Probe vs text baseline for EVERY (position, layer) cell, single-step max-T over all of them.

    SEG_DIR=<run>/results_segments python3 compare_cells.py [--coords all | c1 c2 ...] [--perm 10000]
    SEG_DIR=<run>/results_segments python3 compare_cells.py --studentize --subset correct

Same test as compare_template.py (cluster sign flips, unit = (animal, identifier)), but it writes one row per cell
instead of the best layer per position. Single-step max-T gives every cell a family-wise adjusted p:
  p_cell = share of null maxima (over all cells of the correction family) >= the cell's observed difference.
Correction families: h, d, and hd (both pooled, as Tab. 1). Answer positions are left out: they are compared with
the prompt+answer baseline elsewhere, and a wrong baseline here would distort the region maximum.
--subset restricts the test prompts to one answer subset from case_subsets.csv (correct / wrong / noncompliant);
probe and baseline are then compared on exactly these prompts, and the correction runs over all cells as before.
Writes compare_cells.csv (or compare_cells_<subset>.csv) into SEG_DIR.
"""
import argparse

import numpy as np
import pandas as pd

import segments_common as sc

ap = argparse.ArgumentParser()
ap.add_argument("--coords", nargs="+", default=["all"])
ap.add_argument("--baseline", default="input_word")
ap.add_argument("--pred-file", default="text_baseline_predictions.csv")
ap.add_argument("--perm", type=int, default=10000)
ap.add_argument("--chunk", type=int, default=2000, help="columns per null chunk (memory)")
ap.add_argument("--studentize", action="store_true",
                help="max-T over delta / sign-flip SD per cell (Westfall-Young maxT) instead of raw delta")
ap.add_argument("--out", default="compare_cells.csv")
ap.add_argument("--stepdown", action="store_true",
                help="step-down max-T (Westfall & Young 1993, Alg. 2.8) instead of single-step; needs --studentize")
ap.add_argument("--min-clusters", type=int, default=30,
                help="skip positions with fewer (animal, identifier) test pairs, as in the reported results")
ap.add_argument("--subset", default=None,
                help="keep only test prompts of this answer subset (value of --subset-col in --subset-file)")
ap.add_argument("--subset-file", default="case_subsets.csv")
ap.add_argument("--subset-col", default="subset")
args = ap.parse_args()
rng = np.random.default_rng(0)

keep = None
if args.subset:
    sub = pd.read_csv(sc.D / args.subset_file)
    assert {"uid", args.subset_col} <= set(sub.columns), f"{args.subset_file} has columns {list(sub.columns)}"
    keep = set(sub.loc[sub[args.subset_col] == args.subset, "uid"].astype(str))
    assert keep, f"no prompts with {args.subset_col} == {args.subset}; values: {sorted(sub[args.subset_col].unique())}"
    if args.out == "compare_cells.csv":
        args.out = f"compare_cells_{args.subset}.csv"

done = {f.stem for f in (sc.D / "results").glob("*.csv")}
coords = list(pd.read_csv(sc.D / "plan.csv")["coord"]) if args.coords == ["all"] else args.coords
coords = [c for c in coords if c in done and "answer" not in c]
bp = pd.read_csv(sc.D / args.pred_file)
bp = bp[bp["condition"].str.startswith("strict")]
bp = bp[bp["field"] + "_" + bp["feature"].str.split("-", n=1).str[1] == args.baseline]
assert len(bp), f"{args.baseline} not in {args.pred_file}"
base = pd.Series((bp["y_true"] == bp["y_pred"]).to_numpy(), index=pd.MultiIndex.from_arrays([bp["condition"], bp["uid"]]))
kid = {k: i for i, k in enumerate(sorted(set(zip(sc.animal, sc.ident))))}           # global cluster ids

cols, blocks, skipped = [], [], []                                   # cols: (coord, feature name, acc_probe, acc_base)
for c in coords:
    cs = sc.load_cases(c)
    if cs is None:
        continue
    if keep is not None:                                             # restrict to the answer subset
        m = np.isin(sc.uids[cs["rows"]].astype(str), list(keep))
        cs = dict(cs, rows=cs["rows"][m], fold=np.asarray(cs["fold"])[m], ok=cs["ok"][:, m])
    cl = np.array([kid[k] for k in zip(sc.animal[cs["rows"]], sc.ident[cs["rows"]])])
    if len(set(cl)) < args.min_clusters:
        skipped.append(c)
        continue
    cb = base.reindex(pd.MultiIndex.from_arrays([cs["fold"], sc.uids[cs["rows"]]]))
    assert cb.notna().all(), f"{c}: test cases without a {args.baseline} prediction"
    cb = cb.to_numpy(bool)
    S = np.zeros((len(kid), len(cs["feats"])))
    np.add.at(S, cl, (cs["ok"].astype(np.int8) - cb[None, :]).T)
    blocks.append(S / len(cl))
    cols += [(c, str(f), cs["ok"][j].mean(), cb.mean()) for j, f in enumerate(cs["feats"])]
print(f"skipped (< {args.min_clusters} test pairs): {len(skipped)} positions")
T = np.hstack(blocks)                                                               # [clusters, cells]
delta = T.sum(0)
sd = np.sqrt((T ** 2).sum(0))                           # SD of a cell's sign-flip null (exact, given the data)
if args.studentize:                                     # the SD does not change under sign flips: t = delta / sd
    T = T / np.where(sd > 0, sd, np.inf)
stat = T.sum(0)
signs = rng.choice([-1, 1], size=(args.perm, len(kid))).astype(np.float32)
T32 = T.astype(np.float32)
fam_of = np.array([f[0] for _, f, _, _ in cols])

out = pd.DataFrame(cols, columns=["coord", "layer", "acc_probe", "acc_base"])
out["family"], out["delta"], out["null_sd"], out["stat"] = fam_of, delta, sd, stat
for fam in ("h", "d", "hd"):
    idx = np.flatnonzero(np.isin(fam_of, list(fam)))
    region_max = np.full(args.perm, -np.inf, np.float32)
    for s in range(0, len(idx), args.chunk):                                        # null max without the full matrix
        region_max = np.maximum(region_max, (signs @ T32[:, idx[s:s + args.chunk]]).max(1))
    p = np.full(len(cols), np.nan)
    p[idx] = (1 + (region_max[None, :] >= stat[idx, None] - 1e-9).sum(1)) / (args.perm + 1)
    out[f"p_{fam}"] = p
    if args.stepdown:                                   # successive maxima over the cells ranked below each cell
        o = idx[np.argsort(-stat[idx])]
        cnt = np.zeros(len(o))
        for s0 in range(0, args.perm, 250):
            u = signs[s0:s0 + 250] @ T32[:, o]
            u = np.maximum.accumulate(u[:, ::-1], axis=1)[:, ::-1]
            cnt += (u >= stat[o][None, :] - 1e-9).sum(0)
        ps = np.maximum.accumulate((1 + cnt) / (args.perm + 1))          # monotone in the rank
        p[o] = ps
        out[f"p_{fam}"] = p
    q = np.quantile(region_max, [0.5, 0.95])
    top = np.argsort(-stat[idx])[:1]
    print(f"[{fam}] null max: median {q[0]:.4f}, 95% {q[1]:.4f} | best observed {stat[idx][top][0]:.4f} "
          f"({cols[idx[top[0]]][0]} {cols[idx[top[0]]][1]})")
out = out.round(4)
out.to_csv(sc.D / args.out, index=False)
w = out.sort_values("null_sd", ascending=False).head(5)
print("cells with the widest sign-flip null (they set the null maximum when not studentized):")
print(w[["coord", "layer", "acc_probe", "acc_base", "delta", "null_sd"]].to_string(index=False))
sig = out[out["p_hd"] < 0.05]
print(f"{len(coords) - len(skipped)} positions, {len(out)} cells | baseline {args.baseline} | {args.perm} sign flips"
      f" | {'studentized' if args.studentize else 'raw delta'} | subset {args.subset or 'all'}")
print(f"cells with p_hd < .05: {len(sig)}")
print(sig.sort_values("delta", ascending=False).to_string(index=False))