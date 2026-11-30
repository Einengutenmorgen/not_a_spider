"""Exact split sizes, as run_segments.py builds them. No activations needed.

    cd ~/not_a_spider && python3 split_stats.py > split_stats.txt
"""
from collections import Counter

import numpy as np

import cases
import data

animals = cases.load_animals("animals.json")
full = cases.canonical_rows(animals)
_, tab = data.analysis_rows(full)
k = data.keys(tab)
conds = data.conditions(tab, seed=0)

print(f"rows: {len(full)} canonical, {len(tab)} after drops")
for a in ("ident", "wording", "frame", "slot"):
    print(f"distinct {a}: {len(set(k[a]))}")
print("animals:", len(set(r["animal"] for r in tab)))

per = Counter(r["animal"] for r in tab)
ids = {}
for r in tab:
    ids.setdefault(r["animal"], set()).add(r["ident"])
print("\nper animal: rows, identifiers")
for a in sorted(per):
    print(f"  {a:12s} {per[a]:6d} {len(ids[a]):3d}")

# held-out values, read back from the ident/frame/slot splits
id_test = set(k["ident"][conds[0][2]["test"]])
print(f"\nheld-out identifiers: {len(id_test)}  per animal:",
      sorted(Counter(c.split("|")[0] for c in id_test).values()))
fr = {name: set(k["frame"][idx["test"]]) for name, _, idx in conds if name == "frame"}
print("held-out frames:", fr)
for name, _, idx in conds:
    if name.startswith("slot/"):
        print(f"{name} held-out slots:", sorted(set(k['slot'][idx['test']])))

n_match = min(len(idx["train"]) for _, _, idx in conds)
print(f"\nn_train matched (min over all conditions): {n_match}")
print(f"{'condition':10s} {'train':>7s} {'test':>7s} {'clusters':>8s} {'test/animal min-max':>20s}")
for name, _, idx in conds:
    te = idx["test"]
    cl = set(k["ident"][te])
    pa = Counter(tab[i]["animal"] for i in te)
    print(f"{name:10s} {len(idx['train']):7d} {len(te):7d} {len(cl):8d} "
          f"{min(pa.values()):>9d}-{max(pa.values())}")
