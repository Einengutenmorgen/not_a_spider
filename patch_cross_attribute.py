"""Cross-attribute patching: does the turn boundary carry the animal or the answer to this question?

    MODEL_KEY=qwen4 RUN_DIR=/tmp/hau/qwen4 CUDA_VISIBLE_DEVICES=0 python3 -u patch_cross_attribute.py [--dtype float32]
    ... --dry      draw the pairs only (no GPU, no model)
    ... --cells    single cells instead of spans: every identifier and turn-boundary token on every layer
                   (coordinate names as in the grid run), same pairs; writes RUN_DIR/patching_cross_cells

Recipients: the 200 recipients of the grid run (RUN_DIR/patching_grid/patching.csv), so the curves can be laid over
the same-attribute curves. Each gets one new donor:
  recipient  animal A, attribute X (correct)      donor  animal B != A, attribute Y != X (correct)
  - X and Y cannot be confused: not both numeric, no shared accepted terms
  - B is resolvable under X: the donor's exact identifier wording is answered correctly under X (some X frame)
  - the recipient's answer is wrong for (B, X), (A, Y), (B, Y); the donor's answer is wrong for (A, X), (B, X)
  - same identifier length (for the identifier span); the turn boundary is the same template in both prompts
Frames differ between attributes, so positions are aligned per segment, not by absolute index:
  last_token, template (turn boundary without the last token), boundary (both): counted from the end
  identifier: token by token (same length), the positive control for "animal" at early layers
Spans on every layer (boundary spans not on layer 0: identical tokens there). Per pair also one clean generation.
Outcome of the recipient's answer: animal (correct for B under X, not for A) | kept (A under X only) |
answer (correct under Y, for A or B: the donor's question/answer came along) | both | collapsed.
Writes RUN_DIR/patching_cross/{pairs.csv, patching.csv, config.json}; patching.csv is resumable.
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
ap.add_argument("--dtype", default=None, help="override the model dtype, e.g. float32 on GPUs without bf16")
ap.add_argument("--batch", type=int, default=None, help="rows per generate() call; default: cfg.gen_batch")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--data", default="animals.json")
ap.add_argument("--cells", action="store_true", help="single identifier and turn-boundary cells, not spans")
ap.add_argument("--dry", action="store_true", help="draw the pairs, stop before the model")
args = ap.parse_args()
key = os.environ["MODEL_KEY"]
cfg = models.MODELS[key]
run = Path(os.environ["RUN_DIR"])
out = run / ("patching_cross_cells" if args.cells else "patching_cross")
out.mkdir(exist_ok=True)
(run / "patching_cross").mkdir(exist_ok=True)
animals = cases.load_animals(args.data)
SLOTS = list(next(iter(animals.values()))["attributes"])


def ok(animal, slot, answer):
    return bool(cases.score(animals, dict(animal=animal, slot=slot, answer=answer)))


def terms(s):
    return {t.lower() for a in animals.values() for t in a["attributes"][s].get("accepted", [])}


def numeric(s):
    return any(a["attributes"][s]["type"] == "range" for a in animals.values()) or any(t[0].isdigit() for t in terms(s))


CONFLICT = {(x, y) for x in SLOTS for y in SLOTS if x != y and ((numeric(x) and numeric(y)) or terms(x) & terms(y))}

# ---------- cases ----------
P = {}
for line in open(run / "positions.jsonl"):
    r = json.loads(line)
    r["animal"], r["slot"], r["ident"], r["wording"], r["frame"] = r["uid"].split("|")
    r["n_ident"] = r["end_of_ident"] - r["start_of_ident"] + 1
    P[r["uid"]] = r
good = [r for r in P.values() if r["correct"] and r.get("answer_complete", True) and r["answer"]]
resolvable = {(r["animal"], r["ident"], r["wording"], r["slot"]) for r in good}
pool = {}
for r in good:
    pool.setdefault((r["slot"], r["n_ident"]), []).append(r)

# ---------- pairs (resumable: pairs.csv is reused) ----------
pairs_path = run / "patching_cross" / "pairs.csv"                 # shared by spans and cells
if pairs_path.exists():
    pp = pd.read_csv(pairs_path)
    pairs = [(int(i), P[a], P[b]) for i, a, b in zip(pp["pair"], pp["recipient"], pp["donor"])]
    print(f"reusing {pairs_path}")
else:
    grid = pd.read_csv(run / "patching_grid" / "patching.csv", usecols=["pair", "recipient"]).drop_duplicates()
    rng = np.random.default_rng([args.seed, 2])
    pairs, missing = [], []
    for i, uid in zip(grid["pair"], grid["recipient"]):
        R = P[uid]
        A, X = R["animal"], R["slot"]
        cand = [d for Y in SLOTS if Y != X and (X, Y) not in CONFLICT for d in pool.get((Y, R["n_ident"]), [])
                if d["animal"] != A and (d["animal"], d["ident"], d["wording"], X) in resolvable]
        D = None
        for j in rng.permutation(len(cand)):                    # first candidate that passes the answer checks
            d = cand[j]
            B, Y = d["animal"], d["slot"]
            if not any([ok(B, X, R["answer"]), ok(A, Y, R["answer"]), ok(B, Y, R["answer"]),
                        ok(A, X, d["answer"]), ok(B, X, d["answer"])]):
                D = d
                break
        if D is None:
            missing.append(uid)
        else:
            pairs.append((int(i), R, D))
    pd.DataFrame([dict(pair=i, recipient=R["uid"], donor=D["uid"]) for i, R, D in pairs]).to_csv(pairs_path,
                                                                                                    index=False)
    if missing:
        print(f"no donor for {len(missing)} recipients: {missing[:5]}")
print(f"{len(pairs)} pairs, {len({(R['animal'], R['ident']) for _, R, _ in pairs})} recipient clusters, "
      f"attribute pairs: {len({(R['slot'], D['slot']) for _, R, D in pairs})}")


def segment(r, name):
    eu, pl, s, e = r["end_user_formatting"], r["prompt_last"], r["start_of_ident"], r["end_of_ident"]
    return {"last_token": [pl], "template": list(range(eu, pl)), "boundary": list(range(eu, pl + 1)),
            "identifier": list(range(s, e + 1))}[name]


SPANS = ["identifier", "template", "last_token", "boundary"]
L = None                                                         # set after loading the model (or from --dry)


LAST = cfg.header[-1][0]
TEMPLATE = {"end_user_formatting", "newline", "begin_assistant_formatting", *[n for n, _ in cfg.header[:-1]]}
_coords = {}


def coords(r):
    """Token index of every coordinate (as run_segments.coordinates), cached per anchor set."""
    a = tuple(r[x] for x in ANCHORS)
    if a not in _coords:
        _coords[a] = {n: int(v[0]) for n, v in coordinates({x: np.array([r[x]]) for x in ANCHORS}, cfg).items()}
    return _coords[a]


def segment_of(name):
    if name == LAST:
        return "last_token"
    if name in TEMPLATE:
        return "template"
    if "ident" in name and name != "after_ident":
        return "identifier"
    return None                                                  # question text (not aligned), answer


def jobs(R, D):
    """(span, coord, k, idx_recipient, idx_donor); clean first. Spans, or with --cells single coordinates."""
    js = [("clean", "-", "-", [], [])]
    if args.cells:
        TR, TD = coords(R), coords(D)
        for name, i in TR.items():
            seg = segment_of(name)
            if seg is None or i < 0 or TD.get(name, -1) < 0:
                continue
            for k in range(0 if seg == "identifier" else 1, L):
                js.append((seg, name, k, [i], [TD[name]]))
        return js
    for name in SPANS:
        iR, iD = segment(R, name), segment(D, name)
        assert len(iR) == len(iD), (name, R["uid"], D["uid"])
        for k in range(0 if name == "identifier" else 1, L):
            js.append((name, name, k, iR, iD))
    return js


def unique(js):
    """Jobs with the same layer and tokens are one intervention (a coordinate counted from both ends):
    generated once, written once per job."""
    g = {}
    for j in js:
        g.setdefault((j[2], tuple(j[3]), tuple(j[4])), []).append(j)
    return list(g.values())


(out / "config.json").write_text(json.dumps(dict(model=cfg.id, pairs=len(pairs), seed=args.seed, spans=SPANS,
                                                 conflict=sorted(map(list, CONFLICT)),
                                                 dtype=args.dtype or cfg.dtype), indent=2))
if args.dry:
    L = 64 if key in ("olmo32", "qwen27") else 32
    js = [jobs(R, D) for _, R, D in pairs]
    print(f"generations: {sum(len(unique(j)) for j in js)}, rows: {sum(map(len, js))} (assuming {L} layers)")
    raise SystemExit(f"dry run: {pairs_path}")

# ---------- model and hooks (as patch_cells_blockwise.py) ----------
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
L = model.config.get_text_config().num_hidden_layers           # h_0 .. h_{L-1}: outputs of embedding / blocks
layers = next(m for n, m in model.named_modules()
              if isinstance(m, torch.nn.ModuleList) and len(m) == L and n.endswith("layers") and "visual" not in n)
emb = model.get_input_embeddings()
stop = [i for t, i in zip(cfg.stop_tokens, tok.convert_tokens_to_ids(list(cfg.stop_tokens)))
        if i is not None and tok.convert_ids_to_tokens(i) == t]
pad = tok.pad_token_id if tok.pad_token_id is not None else stop[0]
B = args.batch or cfg.gen_batch


class Patch:
    """Forward hook of one layer: writes the donor vectors into the given rows, in the prefill pass only."""
    def __init__(self):
        self.items = []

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


def outcome(aX, bX, aY, bY):
    if bX and not aX:
        return "animal"
    if aX and not bX:
        return "kept"
    if aY or bY:
        return "answer"
    return "both" if aX and bX else "collapsed"


# ---------- run (resumable) ----------
path = out / "patching.csv"
done = set()
if path.exists():
    d0 = pd.read_csv(path, keep_default_na=False)
    done = set(zip(d0["pair"], d0["span"], d0.get("coord", d0["span"]), d0["layer"].astype(str)))
print(f"{cfg.id}: {dtype}, batch {B}, {L} layers", flush=True)
new = not path.exists()
with open(path, "a", newline="") as fh:
    w = csv.writer(fh)
    if new:
        w.writerow(["pair", "recipient", "donor", "span", "coord", "layer", "n_tok", "answer",
                    "ok_AX", "ok_BX", "ok_AY", "ok_BY", "outcome"])
    for n, (i, R, D) in enumerate(pairs):
        todo = [j for j in jobs(R, D) if (i, j[0], j[1], str(j[2])) not in done]
        if not todo:
            continue
        hs = hidden(D)
        A, X, Bn, Y = R["animal"], R["slot"], D["animal"], D["slot"]
        uq = unique(todo)
        for s in range(0, len(uq), B):
            chunk = uq[s:s + B]
            answers = generate(R, [None if g[0][0] == "clean" else (g[0][2], g[0][3], hs[g[0][2]][0, g[0][4]])
                                   for g in chunk])
            for g, ans in zip(chunk, answers):
                flags = [int(ok(A, X, ans)), int(ok(Bn, X, ans)), int(ok(A, Y, ans)), int(ok(Bn, Y, ans))]
                for span, coord, k, iR, _ in g:
                    w.writerow([i, R["uid"], D["uid"], span, coord, k, len(iR), ans, *flags, outcome(*flags)])
        fh.flush()
        if n % 10 == 0:
            print(f"pair {n + 1}/{len(pairs)}", flush=True)

d = pd.read_csv(path, keep_default_na=False)
cl = d[d["span"] == "clean"]
print(f"clean answers identical to the main run: "
      f"{(cl['answer'] == cl['recipient'].map(lambda u: P[u]['answer'].strip())).mean():.3f}")
d = d[d["span"] != "clean"].assign(depth=lambda x: (x["layer"].astype(int) / (L - 1) * 4).round() / 4)
print(d.groupby(["span", "depth"])["outcome"].value_counts(normalize=True).unstack(fill_value=0).round(3).to_string())
print(f"-> {path}")