
"""Activation patching at the turn boundary: is the animal information that the probes read there USED for the answer?

    MODEL_KEY=qwen4 RUN_DIR=/tmp/hau/qwen4 CUDA_VISIBLE_DEVICES=0 python3 -u patch_boundary.py [--pairs 200]

Pairs: a recipient case (animal A) and a donor case (animal B != A) with the same slot and the same frame, so the two
prompts differ only in the identifier. Both were answered correctly unpatched (positions.jsonl), and each answer is wrong
for the other animal, so a shift is measurable. A same-animal donor (A, another identifier, same slot and frame) is the
control for "any foreign vector breaks the answer".

Per pair, greedy generation (as in the main run) of the recipient prompt with the residual stream h_k (= hidden_states[k],
the probes' h-feature k) replaced at the given positions by the donor's h_k there:
  clean     no patch (reference: the recipient's own answer)
  cross     donor of another animal at   best   the best turn-boundary position (compare_template.csv, family h)
                                         span   all template tokens end_user_formatting .. last prompt token
                                         eoq    end_of_question (control position: probes are weak there)
                                         last   only the last prompt token (it predicts the first answer token)
                                         span_nolast  span without the last prompt token: does the boundary itself
                                                carry the information, or only the last token?
  same      donor of the same animal at  span
Layers: about 1/4, 1/2, 3/4 of the depth plus the best probe layer at `best` (or --layers).
Scored with cases.score against both animals: ok_recipient, ok_donor. A patch that moves the information flips the
answer to the donor's animal (ok_donor and not ok_recipient).

Writes RUN_DIR/patching/patching.csv (one row per generation; resumable: rerun the same command) and config.json.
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

ap = argparse.ArgumentParser()
ap.add_argument("--pairs", type=int, default=200)
ap.add_argument("--best", default=None, help="best boundary coordinate (default: from compare_template.csv)")
ap.add_argument("--layers", default=None, help="comma-separated h-layers (default: L/4, L/2, 3L/4 + best probe layer)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--data", default="animals.json")
ap.add_argument("--model-path", default=None, help="load from here instead of the model id (tests)")
args = ap.parse_args()
key = os.environ["MODEL_KEY"]
cfg = models.MODELS[key]
run = Path(os.environ["RUN_DIR"])
out = run / "patching"
out.mkdir(exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
animals = cases.load_animals(args.data)
rng = np.random.default_rng(args.seed)


def ok(animal, slot, answer):
    return bool(cases.score(animals, dict(animal=animal, slot=slot, answer=answer)))


# ---------- cases and pairs ----------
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
assert pairs, "no usable pairs (are there correct, distinguishable answers in positions.jsonl?)"


def positions(r):
    """Token indices of the patch sites in one case (as run_segments.coordinates)."""
    eu, fa = r["end_user_formatting"], r["first_assistant_temp"]
    named = {"end_of_question": eu - 1, "end_user_formatting": eu, "newline": r["newline"],
             "begin_assistant_formatting": fa, **{n: fa + 1 + k for k, (n, _) in enumerate(cfg.header)}}
    return named, list(range(eu, r["prompt_last"] + 1))


ct = run / "results_segments" / "compare_template.csv"
best = args.best
best_layer = None
if best is None:
    assert ct.exists(), f"{ct} missing: run compare_template.py first, or pass --best"
    t = pd.read_csv(ct).query("family == 'h'").sort_values("delta").iloc[-1]
    best, best_layer = t["coord"], int(t["layer"][1:])
assert best in positions(pairs[0][0])[0], f"unknown coordinate {best}"

# ---------- model and patching hook ----------
tok = AutoTokenizer.from_pretrained(args.model_path or cfg.id)
try:
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(args.model_path or cfg.id, dtype=getattr(torch, cfg.dtype))
except ValueError:                                                       # multimodal wrapper
    from transformers import AutoModelForImageTextToText
    model = AutoModelForImageTextToText.from_pretrained(args.model_path or cfg.id, dtype=getattr(torch, cfg.dtype))
model = model.to(dev).eval()
L = model.config.get_text_config().num_hidden_layers
blocks = next(m for n, m in model.named_modules()
              if isinstance(m, torch.nn.ModuleList) and len(m) == L and n.endswith("layers") and "visual" not in n)
layers = sorted({int(x) for x in args.layers.split(",")} if args.layers else
                {max(1, round(L * f)) for f in (0.25, 0.5, 0.75)} | ({best_layer} if best_layer else set()))
assert all(1 <= k < L for k in layers), f"h-layers must be in 1..{L - 1}: {layers}"
stop = [i for t, i in zip(cfg.stop_tokens, tok.convert_tokens_to_ids(list(cfg.stop_tokens)))
        if i is not None and tok.convert_ids_to_tokens(i) == t]
pad = tok.pad_token_id if tok.pad_token_id is not None else stop[0]


class Patch:
    """Forward hook on block k-1: its output is h_k. Overwrites the prompt positions once, on the prefill pass."""
    spec = None                                                         # (positions, vectors [n, D])

    def __call__(self, module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        if self.spec is not None and h.shape[1] > max(self.spec[0]):
            h[0, self.spec[0]] = self.spec[1].to(h.dtype)
        return output


hook = Patch()
handles = []


def donor_states(d, sites):
    """h_k of the donor at its sites, for all layers: {k: [n, D]}."""
    x = torch.tensor([d["input_ids"][:d["prompt_last"] + 1]], device=dev)
    with torch.inference_mode():
        hs = model(input_ids=x, attention_mask=torch.ones_like(x), output_hidden_states=True).hidden_states
    return {k: hs[k][0, sites] for k in layers}


def generate(r, k=None, sites=None, vec=None):
    for h in handles:
        h.remove()
    handles.clear()
    hook.spec = None
    if k is not None:
        hook.spec = (sites, vec)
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
    d = pd.read_csv(path, keep_default_na=False)
    done = set(zip(d["pair"], d["kind"], d["position"], d["layer"].astype(str)))
(out / "config.json").write_text(json.dumps(dict(model=cfg.id, pairs=len(pairs), best=best, best_layer=best_layer,
                                                 layers=layers, L=L, seed=args.seed), indent=2))
new = not path.exists()
with open(path, "a", newline="") as fh:
    w = csv.writer(fh)
    if new:
        w.writerow(["pair", "recipient", "donor", "kind", "position", "layer", "answer", "ok_recipient", "ok_donor"])
    print(f"{cfg.id}: {len(pairs)} pairs | best {best} (probe layer {best_layer}) | h-layers {layers} | L={L}", flush=True)
    for i, (R, D, S) in enumerate(pairs):
        nR, spanR = positions(R)
        jobs = [("clean", "-", "-", None, None, None)]
        for kind, donor in (("cross", D), ("same", S)):
            nD, spanD = positions(donor)
            assert len(spanD) == len(spanR), "template span differs in length"
            sites = {"best": (nR[best], [nD[best]]), "span": (spanR, spanD),
                     "eoq": (nR["end_of_question"], [nD["end_of_question"]]),
                     "last": (spanR[-1], [spanD[-1]]), "span_nolast": (spanR[:-1], spanD[:-1])}
            for pos, (sr, sd) in sites.items():
                if kind == "same" and pos != "span":
                    continue
                sr = sr if isinstance(sr, list) else [sr]
                if all((i, kind, pos, str(k)) in done for k in layers):
                    continue
                st = donor_states(donor, sd)
                jobs += [(kind, pos, k, donor, sr, st[k]) for k in layers]
        for kind, pos, k, donor, sr, vec in jobs:
            if (i, kind, pos, str(k)) in done:
                continue
            ans = generate(R, None if kind == "clean" else k, sr, vec)
            dn = D if kind != "same" else S
            w.writerow([i, R["uid"], dn["uid"] if kind != "clean" else "", kind, pos, k, ans,
                        int(ok(R["animal"], R["slot"], ans)), int(ok(D["animal"], D["slot"], ans))])
        fh.flush()
        if i % 10 == 0:
            print(f"pair {i + 1}/{len(pairs)}", flush=True)
print(f"-> {path}")
