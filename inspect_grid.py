import numpy as np, pandas as pd, matplotlib.pyplot as plt
import models

BASE = "/tmp/hau"
MODELS = ["olmo7", "qwen4", "olmo32", "qwen27"]
TSEG = ["identifier", "question", "template", "last_token"]
MIN_N = 50                                   # cells with fewer pairs (rare coordinates) are not shown


def load(m):
    d = pd.read_csv(f"{BASE}/{m}/patching_grid/patching.csv", keep_default_na=False)
    d = d[d["kind"] != "clean"].copy()
    d["layer"] = d["layer"].astype(int)
    d["flip"] = d["outcome"] == "flip"
    d["cluster"] = d["recipient"].str.split("|").str[:3:2].str.join("|")       # animal|identifier
    sel = pd.read_csv(f"{BASE}/{m}/patching_grid/selection.csv").rename(columns={"k": "layer"})
    c = d[d["kind"] == "cell"].groupby(["coord", "layer"])["flip"].agg(flip="mean", n="size").reset_index()
    c = c.merge(sel[["coord", "layer", "tseg", "lseg", "stratum", "acc_probe", "acc_base"]], on=["coord", "layer"])
    return c, d[d["kind"] == "span"]


def coord_key(m):
    """Prompt order of the coordinates: identifier, question (from the start, then from the end), template."""
    tmpl = ["end_user_formatting", "newline", "begin_assistant_formatting"] + [n for n, _ in models.MODELS[m].header]
    segs = [("start_of_ident", "intermediate_ident_", "end_of_ident"),
            ("after_ident", "intermediate_question_", "end_of_question")]

    def key(coord):
        for s, (a, mid, b) in enumerate(segs):
            if coord == a:
                return (s, 0)
            if coord == b:
                return (s, 2000)
            if coord.startswith(mid):
                k = int(coord[len(mid):])
                return (s, k if k > 0 else 1000 + k)
        return (2, tmpl.index(coord))
    return key


def span_curves(s, B=1000, seed=0):
    """Flip rate per segment and layer, 95% bootstrap interval over recipient clusters."""
    rng = np.random.default_rng(seed)
    g = s.groupby(["tseg", "layer", "cluster"])["flip"].agg(["sum", "size"]).reset_index()
    cl = g["cluster"].unique()
    out = []
    for (ts, k), gg in g.groupby(["tseg", "layer"]):
        S = gg.set_index("cluster").reindex(cl).fillna(0)
        idx = rng.integers(len(cl), size=(B, len(cl)))
        boot = S["sum"].to_numpy()[idx].sum(1) / np.maximum(S["size"].to_numpy()[idx].sum(1), 1)
        out.append((ts, k, S["sum"].sum() / S["size"].sum(), *np.percentile(boot, [2.5, 97.5])))
    return pd.DataFrame(out, columns=["tseg", "layer", "flip", "lo", "hi"])


R = {m: load(m) for m in MODELS}

# 1. Heatmap: flip rate per cell (coordinate x layer); red dots = significantly decodable (p_hd < .05)
fig, axes = plt.subplots(1, len(MODELS), figsize=(5 * len(MODELS), 12))
for ax, m in zip(np.atleast_1d(axes), MODELS):
    c = R[m][0]
    c = c[c["n"] >= MIN_N]
    rows = sorted(c["coord"].unique(), key=coord_key(m))
    H = c.pivot(index="coord", columns="layer", values="flip").reindex(rows)
    im = ax.imshow(H, aspect="auto", cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    sig = c[c["stratum"] == "sig"]
    ax.scatter([list(H.columns).index(k) for k in sig["layer"]], [rows.index(x) for x in sig["coord"]],
               s=8, c="red")
    ax.set_yticks(range(len(rows)), rows, fontsize=5)
    ax.set_xlabel("layer")
    ax.set_title(m)
fig.colorbar(im, ax=axes, shrink=.5, label="flip rate")
plt.show()

# 2. Spans: flip rate over relative depth, one line per segment, 95% CI over recipient clusters
fig, axes = plt.subplots(1, len(MODELS), figsize=(5 * len(MODELS), 3.5), sharey=True)
for ax, m in zip(np.atleast_1d(axes), MODELS):
    sc = span_curves(R[m][1])
    L = sc["layer"].max()
    for ts in TSEG:
        t = sc[sc["tseg"] == ts]
        ax.plot(t["layer"] / L, t["flip"], label=ts)
        ax.fill_between(t["layer"] / L, t["lo"], t["hi"], alpha=.2)
    ax.set_title(m)
    ax.set_xlabel("relative depth")
np.atleast_1d(axes)[0].set_ylabel("flip rate (span)")
np.atleast_1d(axes)[0].legend(fontsize=8)
plt.tight_layout()
plt.show()

# 3. Decodable vs used: mean flip rate of the cells per block and stratum (count in brackets)
for m in MODELS:
    c = R[m][0]
    c = c[(c["n"] >= MIN_N) & c["tseg"].isin(["template", "last_token"])]
    t = c.groupby(["tseg", "lseg", "stratum"])["flip"].agg(["mean", "size"])
    t = t.apply(lambda r: f"{r['mean']:.3f} ({int(r['size'])})", axis=1).unstack("stratum").fillna("–")
    rho = c.assign(adv=c["acc_probe"] - c["acc_base"]).groupby(["tseg", "lseg"])[["adv", "flip"]] \
           .corr(method="spearman").xs("adv", level=2)["flip"].round(2)
    print(f"\n=== {m}  (turn boundary; rho = Spearman, probe advantage vs flip rate, per block)")
    print(t.join(rho.rename("rho")).to_string())

# 4. The strongest single cells
for m in MODELS:
    c = R[m][0]
    print(f"\n=== {m}: top 10 cells")
    print(c[c["n"] >= MIN_N].nlargest(10, "flip")[["coord", "layer", "flip", "n", "stratum", "acc_probe"]]
          .to_string(index=False))
