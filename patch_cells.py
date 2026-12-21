
"""Activation patching at the cells where the probe beats the text baseline after correction (compare_cells.py).

    MODEL_KEY=qwen4 RUN_DIR=/tmp/hau/qwen4 CUDA_VISIBLE_DEVICES=0 python3 -u patch_cells.py [--windows 0,1]

Selection: every (position, layer) with p < --alpha in RUN_DIR/results_segments/compare_cells_all_stud.csv
(studentized max-T over all positions x layers). h and d cells of the same layer are one patch site: the patch
replaces h_k, which contains the update d_k. Answer positions are not patchable in the prompt and are skipped.
--layer-step thins the significant layers of each position, but its first, best (highest delta) and last
significant layer are always kept.

Pairs: drawn exactly as in patch_boundary.py (same seed, same rules), so the two runs share recipients and donors.
Per pair and site, greedy generation of the recipient with h_k replaced by the donor's h_k on a window of the
position +- w tokens (w from --windows; offsets are aligned on the position, and tokens outside the prompt are
dropped, so a window at the last prompt token is one token shorter):
  clean   no patch
  cross   donor of another animal, every selected (position, layer) and window
          plus position "layerset": all significant positions of one layer patched together (window 0),
          for every selected layer with at least two significant positions
  same    donor of the same animal, at the best layer of each position (control)
Writes RUN_DIR/patching_cells/patching.csv (resumable); patching_ci.py reads it with the run dir + "/patching_cells".
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

import cases
import models
from run_segments import ANCHORS, coordinates

ap = argparse.ArgumentParser()
ap.add_argument("--pairs", type=int, default=200)
ap.add_argument("--windows", default="0,1", help="half-widths of the patched window, comma-separated")
ap.add_argument("--cells", default=None, help="default: RUN_DIR/results_segments/compare_cells_all_stud.csv")
ap.add_argument("--alpha", type=float, default=0.05)
ap.add_argument("--pcol", default="p_hd")
ap.add_argument("--layer-step", type=int, default=1, help="keep every k-th selected layer per position (cost)")
ap.add_argument("--dtype", default=None, help="override the model dtype, e.g. float32 on GPUs without bf16")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--data", default="animals.json")
args = ap.parse_args()
key = os.environ["MODEL_KEY"]
cfg = models.MODELS[key]
run = Path(os.environ["RUN_DIR"])
out = run / "patching_cells"
out.mkdir(exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
animals = cases.load_animals(args.data)
rng = np.random.default_rng(args.seed)
windows = [int(w) for w in args.windows.split(",")]


def ok(animal, slot, answer):
    return bool(cases.score(animals, dict(animal=animal, slot=slot, answer=answer)))


# ---------- pairs: identical to patch_boundary.py ----------
P = {}
for line in open(run / "positions.jsonl"):
    r = json.loads(line)
    a, slot, ident, wording, frame = r["uid"].split("|")
    r.update(animal=a, slot=slot, ident=ident, frame=frame)
    P[r["uid"]] = r
good = [r for r in P.values() if r["correct"] and r.get("answer_complete", True) and r["answer"]]
groups = {}
for r in good:
    groups.setdefault((r["slot"], r["frame"]), []).append(r)
pairs, tries = [], 0
keys = sorted(groups)
while len(pairs) < args.pairs and tries < 200 * args.pairs:
    tries += 1
    g = groups[keys[rng.integers(len(keys))]]
    R = g[rng.integers(len(g))]
    others = [d for d in g if d["animal"] != R["animal"]
              and not ok(R["animal"], R["slot"], d["answer"]) and not ok(d["animal"], d["slot"], R["answer"])]
    same = [d for d in g if d["animal"] == R["animal"] and d["ident"] != R["ident"]]
    if others and same:
        pairs.append((R, others[rng.integers(len(others))], same[rng.integers(len(same))]))
assert pairs, "no usable pairs"

# ---------- selected cells ----------
cf = Path(args.cells) if args.cells else run / "results_segments" / "compare_cells_all_stud.csv"
c = pd.read_csv(cf)
c = c[(c[args.pcol] < args.alpha) & ~c["coord"].str.contains("answer")].copy()
c["k"] = c["layer"].str[1:].astype(int)
best = {coord: int(g.sort_values("delta").iloc[-1]["k"]) for coord, g in c.groupby("coord")}   # as Tab. baselines
sites = {}                                                       # coord -> sorted layers
for coord, g in c.groupby("coord"):
    ks = sorted(set(g["k"]))
    sites[coord] = sorted(set(ks[::args.layer_step]) | {ks[0], best[coord], ks[-1]})   # first, best, last always in
assert sites, f"no cells with {args.pcol} < {args.alpha} in {cf}"
# layer sets: all significant positions of a layer (from the full selection), at the selected layers
sig_at = c.groupby("k")["coord"].apply(lambda s: sorted(set(s))).to_dict()
layer_sets = {k: sig_at[k] for k in sorted({k for ks in sites.values() for k in ks}) if len(sig_at[k]) >= 2}


def index(r, name):
    """Token index of a coordinate in one case (as run_segments.coordinates), or -1."""
    T = coordinates({a: np.array([r[a]]) for a in ANCHORS}, cfg)
    return int(T[name][0]) if name in T else -1


def window(r, d, name, w):
    """Aligned token indices (recipient, donor) of the window name +- w, inside both prompts."""
    i, j = index(r, name), index(d, name)
    if i < 0 or j < 0:
        return None
    off = [o for o in range(-w, w + 1) if 0 <= i + o <= r["prompt_last"] and 0 <= j + o <= d["prompt_last"]]
    return [i + o for o in off], [j + o for o in off]


# ---------- model and hook (as patch_boundary.py) ----------
tok = AutoTokenizer.from_pretrained(cfg.id)
dtype = getattr(torch, args.dtype or cfg.dtype)
try:
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(cfg.id, dtype=dtype)
except ValueError:
    from transformers import AutoModelForImageTextToText
    model = AutoModelForImageTextToText.from_pretrained(cfg.id, dtype=dtype)
model = model.to(dev).eval()
L = model.config.get_text_config().num_hidden_layers
blocks = next(m for n, m in model.named_modules()
              if isinstance(m, torch.nn.ModuleList) and len(m) == L and n.endswith("layers") and "visual" not in n)
assert all(1 <= k < L for ks in sites.values() for k in ks), "h-layers must be in 1..L-1"
# keep a stop token only if it really is in the vocab (Olmo's unk IS <|endoftext|>)
stop = [i for t, i in zip(cfg.stop_tokens, tok.convert_tokens_to_ids(list(cfg.stop_tokens)))
        if i is not None and tok.convert_ids_to_tokens(i) == t]
pad = tok.pad_token_id if tok.pad_token_id is not None else stop[0]


class Patch:
    spec = None

    def __call__(self, module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        if self.spec is not None and h.shape[1] > max(self.spec[0]):          # prefill pass only
            h[0, self.spec[0]] = self.spec[1].to(h.dtype)
        return output


hook, handles = Patch(), []


def hidden(d):
    x = torch.tensor([d["input_ids"][:d["prompt_last"] + 1]], device=dev)
    with torch.inference_mode():
        return model(input_ids=x, attention_mask=torch.ones_like(x), output_hidden_states=True).hidden_states


def generate(r, k=None, idx=None, vec=None):
    for h in handles:
        h.remove()
    handles.clear()
    hook.spec = None
    if k is not None:
        hook.spec = (idx, vec)
        handles.append(blocks[k - 1].register_forward_hook(hook))
    x = torch.tensor([r["input_ids"][:r["prompt_last"] + 1]], device=dev)
    with torch.inference_mode():
        y = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=cfg.max_new_tokens,
                           do_sample=False, eos_token_id=stop, pad_token_id=pad)
    return tok.decode(y[0, x.shape[1]:], skip_special_tokens=True).strip()


# ---------- run (resumable) ----------
path = out / "patching.csv"
done = set()
if path.exists():
    d0 = pd.read_csv(path, keep_default_na=False)
    done = set(zip(d0["pair"], d0["kind"], d0["position"], d0["layer"].astype(str)))
n_sites = sum(len(v) for v in sites.values())
(out / "config.json").write_text(json.dumps(dict(model=cfg.id, pairs=len(pairs), windows=windows, sites=sites, best=best,
                                                 layer_sets={str(k): v for k, v in layer_sets.items()},
                                                 cells=str(cf), alpha=args.alpha, pcol=args.pcol, dtype=str(dtype),
                                                 layer_step=args.layer_step, L=L, seed=args.seed), indent=2))
print(f"{cfg.id}: {len(pairs)} pairs | {len(sites)} positions, {n_sites} sites x windows {windows} "
      f"+ {len(layer_sets)} layer sets = {n_sites * len(windows) + len(layer_sets)} patched generations per pair "
      f"(+ clean, same) | {dtype}", flush=True)
new = not path.exists()
with open(path, "a", newline="") as fh:
    w = csv.writer(fh)
    if new:
        w.writerow(["pair", "recipient", "donor", "kind", "position", "layer", "n_tok", "answer",
                    "ok_recipient", "ok_donor"])
    for i, (R, D, S) in enumerate(pairs):
        jobs = [("clean", "-", "-", None, None)]
        for kind, donor in (("cross", D), ("same", S)):
            hs = None
            for coord, ks in sites.items():
                for wd in windows:
                    win = window(R, donor, coord, wd)
                    if win is None:
                        continue
                    for k in (ks if kind == "cross" else [best[coord]]):
                        pos = f"{coord}+-{wd}"
                        if (i, kind, pos, str(k)) in done:
                            continue
                        hs = hs if hs is not None else hidden(donor)
                        jobs.append((kind, pos, k, win[0], hs[k][0, win[1]]))
            if kind == "cross":                                  # all significant positions of a layer at once
                for k, coords in layer_sets.items():
                    if (i, kind, "layerset", str(k)) in done:
                        continue
                    wins = [x for x in (window(R, donor, co, 0) for co in coords) if x is not None]
                    if len(wins) < 2:
                        continue
                    idx = {}                                     # recipient index -> donor index, no duplicates
                    for ri, di in wins:
                        for a, b in zip(ri, di):
                            idx.setdefault(a, b)
                    hs = hs if hs is not None else hidden(donor)
                    jobs.append((kind, "layerset", k, list(idx), hs[k][0, list(idx.values())]))
        for kind, pos, k, idx, vec in jobs:
            if (i, kind, pos, str(k)) in done:
                continue
            ans = generate(R, None if kind == "clean" else k, idx, vec)
            dn = {"clean": "", "cross": D["uid"], "same": S["uid"]}[kind]
            w.writerow([i, R["uid"], dn, kind, pos, k, 0 if idx is None else len(idx), ans,
                        int(ok(R["animal"], R["slot"], ans)), int(ok(D["animal"], D["slot"], ans))])
        fh.flush()
        if i % 10 == 0:
            print(f"pair {i + 1}/{len(pairs)}", flush=True)

d = pd.read_csv(path, keep_default_na=False)
cl = d[d["kind"] == "clean"]
same = (cl["answer"].str.strip() == cl["recipient"].map(lambda u: P[u]["answer"].strip())).mean()
print(f"clean answers identical to the main run: {same:.3f}  (check this first when the dtype differs)")
print(f"-> {path}")
