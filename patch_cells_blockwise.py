"""Blockwise activation patching over the probing heatmap. patch_cells.py stays as it is.

    MODEL_KEY=qwen4 RUN_DIR=/tmp/hau/qwen4 CUDA_VISIBLE_DEVICES=0 python3 -u patch_cells_blockwise.py [--dtype float32]
    ... --dry      selection + pairs only (no GPU, no model): check selection.csv before the long run
    ... --grid     full grid instead of the block sample: every h cell, and every segment as a span on every
                   layer; same pairs (same seed), writes to RUN_DIR/patching_grid

Blocks = token segment x layer segment, on the h cells of RUN_DIR/results_segments/compare_cells_all_stud.csv:
  token segments  identifier | question | template (turn boundary without the last token) | last_token
  layer segments  first (h_0) | early (<= L/3) | mid (<= 2L/3) | late | last (h_L), L = highest h layer in the file
  first x {question, template, last_token} is left out: equal-length pairs have the same tokens there, so a patch
  changes nothing. first x identifier stays (swaps the input: positive control).
Strata per block: sig (pcol < alpha), above (probe > baseline, not sig), below.
Cells: per block n = #sig, at least --min, at most the cap (default: largest #sig of any block); from every stratum
min(n, available) cells, drawn with a fixed seed and spread over coordinates (one cell per coordinate first).
Written to selection.csv before any patching and reused on restart.
Spans: per block every token of the segment at one layer (lower middle layer of the layer segment).
Pairs: as patch_cells.py (same slot and frame, other animal, both correct and complete, neither answer correct for
the other animal), plus the same anchors in recipient and donor: every segment has the same number of tokens, so
every patched index is the same position in both prompts. Each recipient at most once.
Per pair: clean + every cell + every span, greedy as in the main run, in batches of copies of the recipient prompt
(one length, nothing padded), each row with its own patch (h_k of the recipient replaced by the donor's).
Outcome: flip (correct for donor only), kept (recipient only), collapsed (neither), both.
Writes RUN_DIR/patching_blocks/{selection.csv, patching.csv, config.json}; patching.csv is resumable.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import cases
import models
from run_segments import ANCHORS, coordinates

ap = argparse.ArgumentParser()
ap.add_argument("--pairs", type=int, default=200)
ap.add_argument("--alpha", type=float, default=0.05)
ap.add_argument("--pcol", default="p_hd")
ap.add_argument("--min", type=int, default=2, help="cells per stratum and block at least (if available)")
ap.add_argument("--cap", type=int, default=None, help="cells per stratum and block at most; default: max #sig")
ap.add_argument("--cells", default=None, help="default: RUN_DIR/results_segments/compare_cells_all_stud.csv")
ap.add_argument("--dtype", default=None, help="override the model dtype, e.g. float32 on GPUs without bf16")
ap.add_argument("--batch", type=int, default=None, help="rows per generate() call; default: cfg.gen_batch")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--data", default="animals.json")
ap.add_argument("--grid", action="store_true", help="every cell + every segment span on every layer")
ap.add_argument("--dry", action="store_true", help="write selection.csv, draw the pairs, stop before the model")
args = ap.parse_args()
key = os.environ["MODEL_KEY"]
cfg = models.MODELS[key]
run = Path(os.environ["RUN_DIR"])
out = run / ("patching_grid" if args.grid else "patching_blocks")
out.mkdir(exist_ok=True)
animals = cases.load_animals(args.data)
LAST = cfg.header[-1][0]                                         # coordinate name of the last prompt token


def ok(animal, slot, answer):
    return bool(cases.score(animals, dict(animal=animal, slot=slot, answer=answer)))


# ---------- cells and blocks ----------
def token_segment(coord):
    if coord == LAST:
        return "last_token"
    if coord == "after_ident" or "question" in coord:
        return "question"
    if "ident" in coord:
        return "identifier"
    return "template"


cf = Path(args.cells) if args.cells else run / "results_segments" / "compare_cells_all_stud.csv"
c = pd.read_csv(cf)
c = c[(c["family"] == "h") & ~c["coord"].str.contains("answer|end_assistant_formatting")].copy()
c["k"] = c["layer"].str[1:].astype(int)
LTOP = int(c["k"].max())


def layer_segment(k):
    if k == 0:
        return "first"
    if k == LTOP:
        return "last"
    return "early" if k <= LTOP / 3 else "mid" if k <= 2 * LTOP / 3 else "late"


c["tseg"] = c["coord"].map(token_segment)
c["lseg"] = c["k"].map(layer_segment)
c["stratum"] = np.select([c[args.pcol] < args.alpha, c["acc_probe"] > c["acc_base"]], ["sig", "above"], "below")
c = c[(c["lseg"] != "first") | (c["tseg"] == "identifier")]     # no-op blocks

sel_path = out / "selection.csv"
n_sig = c[c["stratum"] == "sig"].groupby(["tseg", "lseg"]).size()
cap = max(args.cap or (int(n_sig.max()) if len(n_sig) else 0), args.min)
if args.grid:
    sel = c[["tseg", "lseg", "stratum", "coord", "k", "acc_probe", "acc_base", args.pcol]]
    sel.to_csv(sel_path, index=False)
elif sel_path.exists():
    sel = pd.read_csv(sel_path)
    print(f"reusing {sel_path} ({len(sel)} cells)")
else:
    rs = np.random.default_rng([args.seed, 1])
    picks = []
    for (ts, ls), g in c.groupby(["tseg", "lseg"]):
        n = min(max(int((g["stratum"] == "sig").sum()), args.min), cap)
        for s, gs in g.groupby("stratum"):
            gs = gs.iloc[rs.permutation(len(gs))]
            gs = gs.assign(rank=gs.groupby("coord").cumcount()).sort_values("rank", kind="stable")
            picks.append(gs.head(n))
    sel = pd.concat(picks)[["tseg", "lseg", "stratum", "coord", "k", "acc_probe", "acc_base", args.pcol]]
    sel.to_csv(sel_path, index=False)
span_layer = {ls: int(sorted(ks)[(len(ks) - 1) // 2]) for ls, ks in c.groupby("lseg")["k"].unique().items()}
spans = [(ts, ls, span_layer[ls]) for ts, ls in sorted(set(zip(c["tseg"], c["lseg"])))]
if args.grid:                                                     # every segment on every layer (no-op ones left out)
    spans = sorted({(ts, layer_segment(k), int(k)) for ts, k in zip(c["tseg"], c["k"])})
print(sel.groupby(["tseg", "lseg", "stratum"]).size().unstack("stratum", fill_value=0).to_string())
print(f"{'grid' if args.grid else f'cap {cap}, min {args.min}'}: {len(sel)} cells + {len(spans)} spans + clean per pair")


# ---------- pairs ----------
SHAPE = ["start_of_ident", "end_of_ident", "end_user_formatting", "prompt_last"]   # same anchors = same positions
P = {}
for line in open(run / "positions.jsonl"):
    r = json.loads(line)
    r["animal"], r["slot"], r["ident"], _, r["frame"] = r["uid"].split("|")
    P[r["uid"]] = r
good = [r for r in P.values() if r["correct"] and r.get("answer_complete", True) and r["answer"]]
groups = {}
for r in good:
    groups.setdefault((r["slot"], r["frame"], *[r[a] for a in SHAPE]), []).append(r)
rp = np.random.default_rng([args.seed, 0])
pairs = []
for i in rp.permutation(len(good)):
    R = good[i]
    others = [d for d in groups[(R["slot"], R["frame"], *[R[a] for a in SHAPE])] if d["animal"] != R["animal"]
              and not ok(R["animal"], R["slot"], d["answer"]) and not ok(d["animal"], d["slot"], R["answer"])]
    if others:
        pairs.append((R, others[rp.integers(len(others))]))
    if len(pairs) == args.pairs:
        break
assert len(pairs) == args.pairs, f"only {len(pairs)} pairs"
print(f"{len(pairs)} pairs, {len({(R['animal'], R['ident']) for R, _ in pairs})} recipient clusters")


_coords = {}


def index(r, name):
    """Token index of a coordinate in one case (as run_segments.coordinates), or -1. Cached per anchor set."""
    a = tuple(r[x] for x in ANCHORS)
    if a not in _coords:
        _coords[a] = {n: int(v[0]) for n, v in coordinates({x: np.array([r[x]]) for x in ANCHORS}, cfg).items()}
    return _coords[a].get(name, -1)


def segment(r, ts):
    a, b = {"identifier": (r["start_of_ident"], r["end_of_ident"] + 1),
            "question": (r["end_of_ident"] + 1, r["end_user_formatting"]),
            "template": (r["end_user_formatting"], r["prompt_last"]),
            "last_token": (r["prompt_last"], r["prompt_last"] + 1)}[ts]
    return list(range(a, b))


def jobs(R, D):
    """(kind, tseg, lseg, stratum, coord, k, idx) for one pair; idx = patched token indices (same in R and D)."""
    js = [("clean", "-", "-", "-", "-", "-", [])]
    for s in sel.itertuples():
        i = index(R, s.coord)
        if i < 0:
            continue                                               # coordinate absent in this case
        assert index(D, s.coord) == i
        js.append(("cell", s.tseg, s.lseg, s.stratum, s.coord, int(s.k), [i]))
    for ts, ls, k in spans:
        js.append(("span", ts, ls, "-", ts, k, segment(R, ts)))
    return js


(out / "config.json").write_text(json.dumps(dict(model=cfg.id, pairs=len(pairs), cap=cap, min=args.min,
                                                 alpha=args.alpha, pcol=args.pcol, cells=str(cf), LTOP=LTOP,
                                                 span_layer=span_layer, seed=args.seed, dtype=args.dtype or cfg.dtype),
                                            indent=2))
def unique(js):
    """Jobs with the same layer and tokens are the same intervention (e.g. a coordinate counted from both ends, or
    a one-token span): generated once, written once per job."""
    g = {}
    for j in js:
        g.setdefault((j[5], tuple(j[6])), []).append(j)
    return list(g.values())


all_jobs = [jobs(R, D) for R, D in pairs]
n_gen = [len(unique(js)) for js in all_jobs]
print(f"generations: {sum(n_gen)} ({np.mean(n_gen):.0f} per pair, rows: {sum(map(len, all_jobs))})", flush=True)
if args.dry:
    raise SystemExit(f"dry run: {sel_path}")

# ---------- model and hooks ----------
import torch
from transformers import AutoTokenizer

dev = "cuda" if torch.cuda.is_available() else "cpu"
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
layers = next(m for n, m in model.named_modules()
              if isinstance(m, torch.nn.ModuleList) and len(m) == L and n.endswith("layers") and "visual" not in n)
assert LTOP < L, "h_L is after the final norm in hidden_states: not the output of a block"
emb = model.get_input_embeddings()
stop = [i for t, i in zip(cfg.stop_tokens, tok.convert_tokens_to_ids(list(cfg.stop_tokens)))
        if i is not None and tok.convert_ids_to_tokens(i) == t]
pad = tok.pad_token_id if tok.pad_token_id is not None else stop[0]
B = args.batch or cfg.gen_batch


class Patch:
    """Forward hook of one layer: writes the donor vectors into the given rows, in the prefill pass only."""
    def __init__(self):
        self.items = []                                            # (row, token indices, vectors)

    def __call__(self, module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        if h.shape[1] > 1:
            for row, idx, vec in self.items:
                h[row, idx] = vec.to(h.dtype)
        return output


def hidden(d):
    x = torch.tensor([d["input_ids"][:d["prompt_last"] + 1]], device=dev)
    with torch.inference_mode():
        return model(input_ids=x, attention_mask=torch.ones_like(x), output_hidden_states=True).hidden_states


def generate(R, patches):
    """One row per entry of patches: None (clean) or (k, idx, vec). All rows are the recipient prompt."""
    x = torch.tensor([R["input_ids"][:R["prompt_last"] + 1]] * len(patches), device=dev)
    hooks = {}
    for row, p in enumerate(patches):
        if p is not None:
            hooks.setdefault(p[0], Patch()).items.append((row, p[1], p[2]))
    handles = [(emb if k == 0 else layers[k - 1]).register_forward_hook(h) for k, h in hooks.items()]
    try:
        with torch.inference_mode():
            y = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=cfg.max_new_tokens,
                               do_sample=False, eos_token_id=stop, pad_token_id=pad)
    finally:
        for h in handles:
            h.remove()
    answers = []
    for row in y[:, x.shape[1]:].tolist():
        cut = next((j for j, t in enumerate(row) if t in stop), len(row))
        answers.append(tok.decode(row[:cut], skip_special_tokens=True).strip())
    return answers


def outcome(okr, okd):
    return {(0, 1): "flip", (1, 0): "kept", (0, 0): "collapsed", (1, 1): "both"}[(okr, okd)]


# ---------- run (resumable) ----------
path = out / "patching.csv"
done = set()
if path.exists():
    d0 = pd.read_csv(path, keep_default_na=False)
    done = set(zip(d0["pair"], d0["kind"], d0["tseg"], d0["lseg"], d0["coord"], d0["layer"].astype(str)))
print(f"{cfg.id}: {dtype}, batch {B}", flush=True)
new = not path.exists()
with open(path, "a", newline="") as fh:
    w = csv.writer(fh)
    if new:
        w.writerow(["pair", "recipient", "donor", "kind", "tseg", "lseg", "stratum", "coord", "layer", "n_tok",
                    "answer", "ok_recipient", "ok_donor", "outcome"])
    for i, (R, D) in enumerate(pairs):
        todo = [j for j in jobs(R, D) if (i, j[0], j[1], j[2], j[4], str(j[5])) not in done]
        if not todo:
            continue
        hs = hidden(D)
        uq = unique(todo)
        for s in range(0, len(uq), B):
            chunk = uq[s:s + B]
            answers = generate(R, [None if g[0][0] == "clean" else (g[0][5], g[0][6], hs[g[0][5]][0, g[0][6]])
                                   for g in chunk])
            for g, ans in zip(chunk, answers):
                okr, okd = int(ok(R["animal"], R["slot"], ans)), int(ok(D["animal"], D["slot"], ans))
                for kind, ts, ls, st, coord, k, idx in g:
                    w.writerow([i, R["uid"], D["uid"], kind, ts, ls, st, coord, k, len(idx), ans, okr, okd,
                                outcome(okr, okd)])
        fh.flush()
        if i % 10 == 0:
            print(f"pair {i + 1}/{len(pairs)}", flush=True)

d = pd.read_csv(path, keep_default_na=False)
cl = d[d["kind"] == "clean"]
same = (cl["answer"] == cl["recipient"].map(lambda u: P[u]["answer"].strip())).mean()
print(f"clean answers identical to the main run: {same:.3f}  (batched generation, dtype: check this first)")
flip = d[d["kind"] != "clean"].assign(flip=lambda x: x["outcome"] == "flip")
print(flip.groupby(["kind", "tseg", "stratum", "lseg"])["flip"].mean().unstack("lseg").round(3).to_string())
print(f"-> {path}")