"""Per-layer statistics of the hidden states: is a step in the probe accuracy that hits all positions at the same
layer a change in the representation, or a change of activation scale (one dimension turning huge, etc.)?

    MODEL_KEY=qwen27 RUN_DIR=/tmp/hau/qwen27 CUDA_VISIBLE_DEVICES=5 python3 layer_stats.py [--n 200]

Runs the prompt (teacher-forced input_ids of positions.jsonl, up to the last prompt token) of --n random cases
through the model, one case per forward pass (no padding), and summarises h00..h{L-1} at three sites --
end_of_ident, newline, prompt_last (the last header token) -- and over all prompt tokens from the identifier on (all):
  norm          mean L2 norm of the hidden state
  max_abs       largest |value| of any dimension
  top_share     mean share of the squared norm in the single largest dimension (~1/D when spread evenly,
                near 1 when one massive dimension dominates)
  top_dim       the dimension that is the largest most often; top_dim_freq: how often
  cos_prev      mean cosine between h_k and h_k-1 of the same token (a drop marks a layer that rewrites the stream)
Writes RUN_DIR/layer_stats.csv. A few minutes for 200 cases, also for the 27B/32B.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel

import models

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--model-path", default=None, help="load from here instead of the model id (tests)")
args = ap.parse_args()
cfg = models.MODELS[os.environ["MODEL_KEY"]]
run = Path(os.environ["RUN_DIR"])
dev = "cuda" if torch.cuda.is_available() else "cpu"

lines = open(run / "positions.jsonl").readlines()
pick = np.random.default_rng(args.seed).choice(len(lines), min(args.n, len(lines)), replace=False)
cases = [json.loads(lines[i]) for i in sorted(pick)]
del lines

model = AutoModel.from_pretrained(args.model_path or cfg.id, dtype=getattr(torch, cfg.dtype)).to(dev).eval()
L = model.config.get_text_config().num_hidden_layers
SITES = ["end_of_ident", "newline", "prompt_last", "all"]
acc = {s: dict(n=0, norm=np.zeros(L), share=np.zeros(L), cos=np.zeros(L), max_abs=np.zeros(L), top=None) for s in SITES}

for r in cases:
    end = r["prompt_last"] + 1
    x = torch.tensor([r["input_ids"][:end]], device=dev)
    with torch.inference_mode():
        hs = model(input_ids=x, attention_mask=torch.ones_like(x), output_hidden_states=True).hidden_states[:L]
    H = torch.stack([h[0] for h in hs]).float()                                 # [L, tokens, D]
    toks = {"end_of_ident": [r["end_of_ident"]], "newline": [r["newline"]], "prompt_last": [r["prompt_last"]],
            "all": list(range(r["start_of_ident"], end))}
    for s, t in toks.items():
        h = H[:, t]                                                             # [L, t, D]
        sq = h ** 2
        norm2 = sq.sum(-1)
        top = sq.max(-1)
        prev = torch.cat([h[:1], h[:-1]])                                       # h_k-1 (layer 0: itself)
        cos = torch.nn.functional.cosine_similarity(h, prev, dim=-1)
        a = acc[s]
        a["n"] += len(t)
        a["norm"] += norm2.sqrt().sum(1).cpu().numpy()
        a["share"] += (top.values / norm2).sum(1).cpu().numpy()
        a["cos"] += cos.sum(1).cpu().numpy()
        a["max_abs"] = np.maximum(a["max_abs"], h.abs().amax((1, 2)).cpu().numpy())
        counts = torch.stack([torch.bincount(top.indices[k], minlength=h.shape[-1]) for k in range(L)]).cpu().numpy()
        a["top"] = counts if a["top"] is None else a["top"] + counts

rows = []
for s, a in acc.items():
    for k in range(L):
        rows.append(dict(site=s, layer=k, norm=a["norm"][k] / a["n"], max_abs=a["max_abs"][k],
                         top_share=a["share"][k] / a["n"], top_dim=int(a["top"][k].argmax()),
                         top_dim_freq=a["top"][k].max() / a["n"], cos_prev=a["cos"][k] / a["n"] if k else np.nan))
t = pd.DataFrame(rows)
t.to_csv(run / "layer_stats.csv", index=False)
print(t[t["site"] == "all"].round(3).to_string(index=False))
print(f"{len(cases)} cases, L={L} -> {run / 'layer_stats.csv'}")
