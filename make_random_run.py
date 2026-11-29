"""Random-word-substitution control (Ma et al., ACL 2023; tokens matched in frequency and length as in recent
matched-random controls): a copy of a run whose user content is replaced by random tokens.

    python3 make_random_run.py /tmp/hau/qwen4 /tmp/hau/qwen4_random [--seed 0]

For every case, the identifier (start_of_ident..end_of_ident) and the question text after it (up to the token before
end_user_formatting) are replaced token by token with tokens drawn from the unigram distribution of that same segment
over all cases (fresh draw per case, same length per segment). Everything else -- question text before the identifier,
system turn, chat template, answer, all anchors, uid, labels -- is copied unchanged, so every coordinate sits at the same
position, the length distribution is the real one, and run_segments.py runs on the copy with the same splits, n_train
and classifier. Only coordinates up to the last prompt token are meaningful (the answer was not generated for this text).
"""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("dst")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
src, dst = Path(a.src) / "positions.jsonl", Path(a.dst)
dst.mkdir(parents=True, exist_ok=True)


def spans(r):
    """(identifier, question-after-identifier) as half-open token ranges."""
    return (r["start_of_ident"], r["end_of_ident"] + 1), (r["end_of_ident"] + 1, r["end_user_formatting"])


pools = [[], []]                                         # pass 1: the tokens of each segment over all cases
for line in open(src):
    r = json.loads(line)
    for p, (s, e) in zip(pools, spans(r)):
        p.extend(r["input_ids"][s:e])
pools = [np.asarray(p) for p in pools]                   # drawing from the list = drawing by unigram frequency

rng = np.random.default_rng(a.seed)
n = 0
with open(dst / "positions.jsonl", "w") as out:          # pass 2: substitute and write
    for line in open(src):
        r = json.loads(line)
        ids = list(r["input_ids"])
        for p, (s, e) in zip(pools, spans(r)):
            ids[s:e] = rng.choice(p, e - s).tolist()
        r["input_ids"] = ids
        out.write(json.dumps(r) + "\n")
        n += 1
(dst / "random_control.json").write_text(json.dumps(dict(
    method="random-word substitution, unigram-matched per segment, same segment lengths",
    src=str(src), seed=a.seed, cases=n, pool_sizes=[len(p) for p in pools]), indent=2))
print(f"{n} cases -> {dst / 'positions.jsonl'} (pools: identifier {len(pools[0])}, question {len(pools[1])} tokens)")
