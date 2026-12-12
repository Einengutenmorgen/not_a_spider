"""95% intervals for the patching rates, resampling recipient clusters (animal, identifier).

    python3 patching_ci.py /tmp/hau/qwen4 /tmp/hau/qwen27 /tmp/hau/olmo32 > patching_ci.txt
    python3 patching_ci.py /tmp/hau/qwen4/patching_cells          # runs of patch_cells.py

flip = answer moves to the donor's animal (ok_donor and not ok_recipient), kept = still the recipient's animal.
Pairs that share a recipient identifier are not independent, so whole clusters are resampled.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

B, rng = 10000, np.random.default_rng(0)

for run in sys.argv[1:]:
    p = Path(run)                                     # run dir, its patching_cells/ dir, or a csv
    f = p if p.suffix == ".csv" else (p / "patching.csv" if (p / "patching.csv").exists() else p / "patching" / "patching.csv")
    d = pd.read_csv(f, keep_default_na=False)
    d["layer"] = pd.to_numeric(d["layer"], errors="coerce").fillna(-1).astype(int)   # clean rows: "-"
    d["cluster"] = d["recipient"].str.split("|").str[0] + "|" + d["recipient"].str.split("|").str[2]
    d["flip"] = d["ok_donor"].astype(bool) & ~d["ok_recipient"].astype(bool)
    d["kept"] = d["ok_recipient"].astype(bool)
    cl = d["cluster"].unique()
    W = np.stack([np.bincount(rng.integers(0, len(cl), len(cl)), minlength=len(cl)) for _ in range(B)])
    print(f"== {Path(run).name}: {d['pair'].nunique()} pairs, {len(cl)} recipient clusters")
    print(f"{'kind':5s} {'position':12s} {'layer':>5s} {'flip':>6s} {'95% CI':>15s} {'kept':>6s}")
    for (kind, pos, k), g in d.groupby(["kind", "position", "layer"], dropna=False):
        s = g.groupby("cluster")["flip"].agg(["sum", "count"]).reindex(cl, fill_value=0)
        boot = (W @ s["sum"].to_numpy()) / np.maximum(W @ s["count"].to_numpy(), 1)
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        print(f"{kind:5s} {str(pos):12s} {k:5d} {g['flip'].mean():6.3f}   [{lo:.3f}, {hi:.3f}] {g['kept'].mean():6.3f}")
