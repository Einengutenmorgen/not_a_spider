"""Embedding baselines: the same text as text_baseline.py, read by embedding models instead of TF-IDF.

    cd <RUN_DIR> && ACTS=<folder with index_*.jsonl> MODEL_KEY=<model> CUDA_VISIBLE_DEVICES=5 \\
        python3 ~/not_a_spider/embedding_baseline.py [--features glove bge own] [--conds ident strict]

Features (one vector per text):
  glove   GloVe 6B 300d, mean over the words (static, external; sentence-transformers/average_word_embeddings_glove.6B.300d)
  bge     BAAI/bge-large-en-v1.5, CLS vector (contextual sentence embedding, external)
  own     the input embedding matrix of MODEL_KEY's own model, mean over its tokens (static, model-specific)
glove and bge are the same for every model on `input`; `full` (question + the model's answer) differs per model.
Fields, rows, splits and n_train are those of text_baseline.py (same table, data.conditions, data.match_size), so the
input rows line up with the TF-IDF baseline. The classifier is the probes' (run_segments.fit: standardised on train,
logistic regression C=1, L-BFGS, on the GPU), so an embedding baseline and a probe differ only in the features.
Writes into results_segments/: embedding_baseline.csv, embedding_baseline_predictions.csv (same columns as the
text_baseline files; feature = emb-<name>) and embedding_baseline_config.json. Needs sentence-transformers for glove/bge.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

import data
import models
from run_segments import fit
from text_baseline import FIELDS, texts

SEED = 0
EXTERNAL = {"glove": "sentence-transformers/average_word_embeddings_glove.6B.300d", "bge": "BAAI/bge-large-en-v1.5"}


def own_matrix(model_id):
    """The input embedding matrix, read from the checkpoint shard that holds it (the model is never loaded)."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    try:
        index = json.loads(Path(hf_hub_download(model_id, "model.safetensors.index.json")).read_text())["weight_map"]
    except Exception:
        index = None
    if index:
        key = next(k for k in index if k.endswith("embed_tokens.weight"))
        shard = hf_hub_download(model_id, index[key])
    else:
        shard = hf_hub_download(model_id, "model.safetensors")
    with safe_open(shard, "pt") as f:
        key = key if index else next(k for k in f.keys() if k.endswith("embed_tokens.weight"))
        return f.get_tensor(key)


def encode(name, txt, model_key, dev):
    """[n, d] float32 vectors of the texts."""
    if name in EXTERNAL:
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer(EXTERNAL[name], device=dev)
        return st.encode(list(txt), batch_size=256, normalize_embeddings=(name == "bge"), convert_to_numpy=True,
                         show_progress_bar=False).astype(np.float32)
    from transformers import AutoTokenizer
    model_id = models.MODELS[model_key].id
    ids = AutoTokenizer.from_pretrained(model_id)(list(txt), add_special_tokens=False)["input_ids"]
    W = own_matrix(model_id).to(dev)
    out = []
    for s in range(0, len(ids), 4096):                                  # mean of the token embeddings per text
        b = ids[s:s + 4096]
        flat = torch.tensor([t for q in b for t in q], device=dev)
        offsets = torch.tensor(np.cumsum([0] + [len(q) for q in b[:-1]]), device=dev)
        out.append(torch.nn.functional.embedding_bag(flat, W, offsets, mode="mean").float().cpu().numpy())
    return np.concatenate(out)


def classify(X, y, tr, te, n_classes, dev):
    """The probes' classifier on one split: standardise on train, logistic regression via run_segments.fit."""
    Z = torch.from_numpy(X[np.concatenate([tr, te])]).to(dev)
    mu, sd = Z[:len(tr)].mean(0), Z[:len(tr)].std(0, unbiased=False)
    sd[sd == 0] = 1
    Z = ((Z - mu) / sd)[None]
    W, b, _ = fit(Z[:, :len(tr)], torch.as_tensor(y[tr], device=dev), n_classes, dev)
    return torch.baddbmm(b, Z, W).argmax(-1)[0].cpu().numpy()          # predictions for tr then te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", nargs="+", default=["glove", "bge", "own"], choices=["glove", "bge", "own"])
    ap.add_argument("--conds", nargs="+", default=["ident", "strict"])
    ap.add_argument("--base", default="results_segments")
    a = ap.parse_args()
    model_key = os.environ.get("MODEL_KEY")
    assert "own" not in a.features or model_key in models.MODELS, f"set MODEL_KEY to one of {list(models.MODELS)}"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.base)
    out.mkdir(exist_ok=True)

    _, tab = data.analysis_rows(data.build_table())
    assert len(tab), f"no cases in {data.RUN_DIR}: set ACTS to the folder with index_*.jsonl"
    ans = {}
    for line in open("positions.jsonl"):
        r = json.loads(line)
        ans[r["uid"]] = r["answer"]
    classes, y = np.unique([r["animal"] for r in tab], return_inverse=True)
    uid = np.array([r["uid"] for r in tab])
    conds = data.conditions(tab, seed=SEED)
    n_match = min(len(idx["train"]) for _, _, idx in conds)            # over all conditions, as text_baseline.py
    conds = [c for c in conds if c[0].split("/")[0] in a.conds]
    print(f"{len(tab)} rows, n_train matched to {n_match}, conditions {[c[0] for c in conds]}, device {dev}", flush=True)
    (out / "embedding_baseline_config.json").write_text(json.dumps(dict(
        script="embedding_baseline", features=a.features, external=EXTERNAL, model_key=model_key, conds=a.conds,
        n_rows=len(tab), n_match=n_match, seed=SEED, classifier="run_segments.fit, standardised, C=1"), indent=2))

    with open(out / "embedding_baseline.csv", "w", newline="") as fh, \
            open(out / "embedding_baseline_predictions.csv", "w", newline="") as pf:
        w, pw = csv.writer(fh), csv.writer(pf)
        w.writerow(["field", "feature", "condition", "split", "n_train", "n_eval", "acc", "f1"])
        pw.writerow(["field", "feature", "condition", "uid", "y_true", "y_pred"])
        for name in a.features:
            for field in FIELDS:
                X = encode(name, texts(tab, field, ans), model_key, dev)
                for cond, _, idx in conds:
                    tr = np.asarray(data.match_size(idx["train"], y, n_match, seed=SEED))
                    te = idx["test"]
                    p = classify(X, y, tr, te, len(classes), dev)
                    for part, ev, pe in [("train", tr, p[:len(tr)]), ("test", te, p[len(tr):])]:
                        w.writerow([field, f"emb-{name}", cond, part, len(tr), len(ev),
                                    f"{accuracy_score(y[ev], pe):.4f}", f"{f1_score(y[ev], pe, average='macro'):.4f}"])
                    pw.writerows([field, f"emb-{name}", cond, u, classes[t], classes[q]]
                                 for u, t, q in zip(uid[te], y[te], p[len(tr):]))
                    print(f"{field:<6} emb-{name:<6} {cond:<9} test acc {accuracy_score(y[te], p[len(tr):]):.3f}",
                          flush=True)
                    fh.flush()
    print(f"-> {out}/embedding_baseline.csv, embedding_baseline_predictions.csv")


if __name__ == "__main__":
    main()
