import os, re, sys
from functools import lru_cache
sys.path.insert(0, os.path.expanduser("~/not_a_spider"))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import cases, models

ANIMALS = cases.load_animals(os.path.expanduser("~/not_a_spider/animals.json"))
NAME_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, ANIMALS), key=len, reverse=True)) + r")\b", re.I)

BASE = "/tmp/hau"
MODELS = ["olmo7", "qwen4", "olmo32", "qwen27"]
MODEL_NAME = {"olmo7": "OLMo-3 7B", "qwen4": "Qwen3.5 4B", "olmo32": "OLMo-3.1 32B", "qwen27": "Qwen3.8 27B"}
SPANS = ["identifier", "template", "last_token", "boundary"]
# segment names and colors as in the method figure (identifier, question, turn boundary)
SPAN_NAME = {"identifier": "identifier", "question": "question", "template": "turn boundary without last token",
             "last_token": "turn boundary, last token only", "boundary": "turn boundary, all tokens"}
STYLE = {"identifier": dict(color="#6FA3DC", ls="-"), "question": dict(color="#E39A6F", ls="-"),
         "template": dict(color="#5FBF9F", ls="--"), "last_token": dict(color="#2F9474", ls=":"),
         "boundary": dict(color="#5FBF9F", ls="-")}
MIN_N = 50
YLAB = "share of patched runs"
# Pairs: the recipient prompt asks for one attribute of one animal (e.g. weight of the giraffe), the donor prompt for a
# different attribute of a different animal (e.g. diet of the panda). Each measure: the patched recipient's answer is
# correct for this animal and this attribute. Internally A/B = recipient's/donor's animal, X/Y = their attributes.
OTHER = "third animal, recipient's attribute"
MEASURES = {   # title -> flag (None: same-attribute grid run, "flip")
    "same attribute in both prompts:\ndonor's animal": None,
    "donor's animal,\nrecipient's attribute": lambda d: d["outcome"] == "animal",
    "donor's or a third animal,\nrecipient's attribute": lambda d: (d["outcome"] == "animal") | (d["ctype"] == OTHER),
    "donor's animal, donor's attribute\n(the donor's answer)":
        lambda d: (d["outcome"] == "answer") & (d["ok_BY"] == 1) & (d["ok_AY"] == 0),
    "recipient's animal,\ndonor's attribute": lambda d: (d["outcome"] == "answer") & (d["ok_AY"] == 1) & (d["ok_BY"] == 0),
    "unmatched answer\n(none of the four combinations)": lambda d: d["outcome"] == "collapsed",
}
SHORT = dict(zip(MEASURES, ["grid: donor animal", "donor animal, rec. attr.", "donor/third animal, rec. attr.",
                            "donor's answer", "rec. animal, donor attr.", "unmatched"]))
# Unmatched (outcome "collapsed" in the CSV) = correct for neither animal under either attribute; by what the answer
# is instead, first match wins:
CUT = 60                                           # longer answers: reasoning cut off by max_new_tokens, no value given
UNMATCHED = {
    "cut off before a value": "#8E8E8E",           # longer than CUT characters
    "names an animal": "#CC79A7",                  # an animal name instead of a value ("Peacock")
    OTHER: "#8C510A",                              # right value for the recipient's attribute, but for another animal
    "third animal, donor's attribute": "#D8B365",
    "value of another attribute": "#5E3C99",       # a valid value of some third attribute
    "no valid value": "#D9D2E9",                   # matches no accepted value at all ("Mamalia", "Armpit")
}
SLOTS = list(next(iter(ANIMALS.values()))["attributes"])


@lru_cache(maxsize=None)
def correct_for(answer):
    """All (animal, attribute) pairs `answer` is scored correct for (cases.score, lenient as in the runs)."""
    return frozenset((a, s) for a in ANIMALS for s in SLOTS
                     if cases.score(ANIMALS, dict(animal=a, slot=s, answer=answer)))


def collapse_type(answer, A, B, X, Y):
    a = answer.strip()
    if len(a) > CUT:
        return "cut off before a value"
    if NAME_RE.search(a):
        return "names an animal"
    hits = correct_for(a)
    if any(s == X for _, s in hits):               # A, B under X cannot be in hits: otherwise not unmatched
        return OTHER
    if any(s == Y for _, s in hits):
        return "third animal, donor's attribute"
    return "value of another attribute" if hits else "no valid value"


def add_collapse(d):
    """Column ctype: type of an unmatched answer (outcome "collapsed"), "" otherwise."""
    c = d["outcome"] == "collapsed"
    rp, dp = d.loc[c, "recipient"].str.split("|"), d.loc[c, "donor"].str.split("|")
    key = pd.DataFrame({"ans": d.loc[c, "answer"], "A": rp.str[0], "X": rp.str[1], "B": dp.str[0], "Y": dp.str[1]})
    u = key.drop_duplicates().copy()
    u["ctype"] = [collapse_type(*t) for t in u[["ans", "A", "B", "X", "Y"]].itertuples(index=False)]
    d["ctype"] = ""
    d.loc[c, "ctype"] = key.merge(u, how="left", on=list(key.columns))["ctype"].to_numpy()
    return d


def read(path, **kw):
    d = pd.read_csv(path, keep_default_na=False, **kw)
    d = d[d.get("span", d.get("kind")) != "clean"].copy()
    d["layer"] = d["layer"].astype(int)
    d["cluster"] = d["recipient"].str.split("|").str[:3:2].str.join("|")            # animal|identifier
    return d


def load(m):
    x = add_collapse(read(f"{BASE}/{m}/patching_cross/patching.csv"))
    g = read(f"{BASE}/{m}/patching_grid/patching.csv", usecols=["recipient", "kind", "tseg", "coord", "layer", "outcome"])
    g = g.rename(columns={"tseg": "span"})
    sel = pd.read_csv(f"{BASE}/{m}/patching_grid/selection.csv")
    ltop = int(sel["k"].max())                       # highest h layer: relative depth = layer / ltop, any layer subset
    f = f"{BASE}/{m}/patching_cross_cells/patching.csv"
    xc = add_collapse(read(f)) if os.path.exists(f) else None
    return dict(x=x, g=g, sel=sel, ltop=ltop, xc=xc)


def curves(d, flag, by="span", B=1000, seed=0):
    """Share of `flag` per `by` and layer, 95% bootstrap interval over recipient clusters."""
    rng = np.random.default_rng(seed)
    g = d.assign(f=flag).groupby([by, "layer", "cluster"])["f"].agg(["sum", "size"]).reset_index()
    cl = g["cluster"].unique()
    idx = rng.integers(len(cl), size=(B, len(cl)))
    out = []
    for (s, k), gg in g.groupby([by, "layer"]):
        S = gg.set_index("cluster").reindex(cl).fillna(0)
        boot = S["sum"].to_numpy()[idx].sum(1) / np.maximum(S["size"].to_numpy()[idx].sum(1), 1)
        out.append((s, k, S["sum"].sum() / S["size"].sum(), *np.percentile(boot, [2.5, 97.5])))
    return pd.DataFrame(out, columns=[by, "layer", "share", "lo", "hi"])


R = {m: load(m) for m in MODELS}
SUP = ("Cross-attribute patching: the recipient prompt asks for one attribute of one animal, the donor prompt for a "
       "different attribute of a different animal.\nThe activations of one segment are copied from the donor into the "
       "recipient at one layer. Each panel: share of patched runs whose answer is correct for the named animal and attribute.")


def span_legend(fig, spans):
    h = [plt.Line2D([], [], lw=1.6, **STYLE[s]) for s in spans]
    fig.legend(h, [SPAN_NAME[s] for s in spans], fontsize=8, loc="lower center", ncol=len(spans),
               title="patched segment (question: same-attribute pairs only)", title_fontsize=8)


# 1. Span curves: rows = models, columns = measures, one line per segment
fig, axes = plt.subplots(len(MODELS), len(MEASURES), figsize=(3.6 * len(MEASURES), 2.7 * len(MODELS)), sharey=True)
axes = np.atleast_2d(axes)
for i, m in enumerate(MODELS):
    r = R[m]
    for j, (name, fn) in enumerate(MEASURES.items()):
        d = r["g"][r["g"]["kind"] == "span"] if fn is None else r["x"]
        c = curves(d, d["outcome"] == "flip" if fn is None else fn(d))
        ax = axes[i, j]
        for s, t in c.groupby("span"):
            ax.plot(t["layer"] / r["ltop"], t["share"], lw=1.6, **STYLE[s])
            ax.fill_between(t["layer"] / r["ltop"], t["lo"], t["hi"], color=STYLE[s]["color"], alpha=.15, lw=0)
        if i == 0:
            ax.set_title(name, fontsize=8)
        if j == 0:
            ax.set_ylabel(f"{MODEL_NAME[m]}\n{YLAB}", fontsize=8)
        if i == len(MODELS) - 1:
            ax.set_xlabel("relative depth (layer / last layer)", fontsize=8)
span_legend(fig, ["identifier", "question", "template", "last_token", "boundary"])
fig.suptitle(SUP, fontsize=9)
plt.tight_layout(rect=(0, .05, 1, 1))
plt.show()

# 1b. Unmatched answers by type: rows = models, columns = segments, stacked shares of all patched runs
#     (top edge of each stack = the "unmatched answer" curve of figure 1)
fig, axes = plt.subplots(len(MODELS), len(SPANS), figsize=(3.6 * len(SPANS), 2.7 * len(MODELS)), sharey=True)
axes = np.atleast_2d(axes)
for i, m in enumerate(MODELS):
    r = R[m]
    x = r["x"]
    for j, s in enumerate(SPANS):
        t = pd.crosstab(x.loc[x["span"] == s, "layer"], x.loc[x["span"] == s, "ctype"], normalize="index")
        t = t.reindex(columns=list(UNMATCHED), fill_value=0)
        ax = axes[i, j]
        ax.stackplot(t.index / r["ltop"], t.T.to_numpy(), colors=list(UNMATCHED.values()), labels=list(UNMATCHED))
        if i == 0:
            ax.set_title(f"patched: {SPAN_NAME[s]}", fontsize=8)
        if j == 0:
            ax.set_ylabel(f"{MODEL_NAME[m]}\n{YLAB}", fontsize=8)
        if i == len(MODELS) - 1:
            ax.set_xlabel("relative depth (layer / last layer)", fontsize=8)
fig.legend(*axes[0, 0].get_legend_handles_labels(), fontsize=8, loc="lower center", ncol=len(UNMATCHED),
           title="unmatched answer: what it is instead", title_fontsize=8)
fig.suptitle("Unmatched answers (correct for neither animal under either attribute), by what the answer is instead; "
             "the stack height is the 'unmatched answer' curve of the previous figure", fontsize=9)
plt.tight_layout(rect=(0, .05, 1, 1))
plt.show()

# 2. Table: per segment the layer with the highest share of the donor's answer (identifier: of the donor's animal under
#    the recipient's attribute), all measures there
rows, urows = [], []
for m in MODELS:
    r = R[m]
    x = r["x"]
    sh = pd.DataFrame({SHORT[n]: fn(x) for n, fn in MEASURES.items() if fn is not None}) \
        .assign(span=x["span"], layer=x["layer"]).groupby(["span", "layer"]).mean()
    for s in SPANS:
        t = sh.loc[s]
        k = t["donor animal, rec. attr."].idxmax() if s == "identifier" else t["donor's answer"].idxmax()
        rows.append(dict(model=MODEL_NAME[m], segment=SPAN_NAME[s], layer=k, depth=round(k / r["ltop"], 2),
                         **{n: round(v, 3) for n, v in t.loc[k].items()}))
        here = x[(x["span"] == s) & (x["layer"] == k)]
        urows.append(dict(model=MODEL_NAME[m], segment=SPAN_NAME[s], layer=k,
                          unmatched=round((here["outcome"] == "collapsed").mean(), 3),
                          **{c: round((here["ctype"] == c).mean(), 3) for c in UNMATCHED}))
print("Layer per segment: identifier = most 'donor's animal, recipient's attribute'; others = most 'donor's answer'")
print(pd.DataFrame(rows).to_string(index=False))
print("\nSame layers: unmatched answers by type, as shares of all patched runs (they add up to 'unmatched')")
print(pd.DataFrame(urows).to_string(index=False))

# 3. Single cells (only if the --cells run exists): heatmaps; red dots = cells where a linear probe decodes the animal
#    significantly better than the text baseline (family-wise adjusted p < .05; selection.csv, stratum "sig")
BOUNDARY_TOK = {"end_user_formatting": "<|im_end|>", "newline": "\\n", "begin_assistant_formatting": "<|im_start|>",
                "assistant_role": "assistant", "assistant_header_newline": "\\n", "think_open": "<think>",
                "think_open_newline": "\\n\\n", "think_close": "</think>", "think_close_newline": "\\n\\n"}


def coord_key(m):
    tmpl = ["end_user_formatting", "newline", "begin_assistant_formatting"] + [n for n, _ in models.MODELS[m].header]

    def key(coord):
        for a, mid, b in [("start_of_ident", "intermediate_ident_", "end_of_ident")]:
            if coord == a:
                return (0, 0)
            if coord == b:
                return (0, 2000)
            if coord.startswith(mid):
                k = int(coord[len(mid):])
                return (0, k if k > 0 else 1000 + k)
        return (1, tmpl.index(coord))
    return key


def coord_label(m, coord):
    if coord == "start_of_ident":
        return "identifier: first token"
    if coord == "end_of_ident":
        return "identifier: last token"
    if coord.startswith("intermediate_ident_"):
        k = int(coord.rsplit("_", 1)[1])
        return f"identifier: first + {k}" if k > 0 else f"identifier: last \u2212 {-k}"
    last = coord == models.MODELS[m].header[-1][0]
    return f"turn boundary: {BOUNDARY_TOK[coord]}" + (" (last)" if last else "")


cell_models = [m for m in MODELS if R[m]["xc"] is not None]
if cell_models:
    panels = [("same attribute in both prompts:\ndonor's animal", None),
              ("donor's animal,\nrecipient's attribute", MEASURES["donor's animal,\nrecipient's attribute"]),
              ("third animal,\nrecipient's attribute (unmatched)", lambda d: d["ctype"] == OTHER),
              ("donor's animal, donor's attribute\n(the donor's answer)",
               MEASURES["donor's animal, donor's attribute\n(the donor's answer)"])]
    fig, axes = plt.subplots(len(cell_models), len(panels), figsize=(5 * len(panels), 7 * len(cell_models)))
    axes = np.atleast_2d(axes)
    for i, m in enumerate(cell_models):
        r = R[m]
        xc = r["xc"]
        keep = xc.groupby(["coord", "layer"]).size()
        coords = sorted({c for (c, _), n in keep.items() if n >= MIN_N}, key=coord_key(m))
        sig = r["sel"][(r["sel"]["stratum"] == "sig") & r["sel"]["coord"].isin(coords)]
        for j, (name, fn) in enumerate(panels):
            d = r["g"][(r["g"]["kind"] == "cell") & r["g"]["coord"].isin(coords)] if fn is None else xc
            v = d.assign(f=(d["outcome"] == "flip") if fn is None else fn(d)).groupby(["coord", "layer"])["f"].mean()
            H = v.unstack("layer").reindex(coords)
            ax = axes[i, j]
            im = ax.imshow(H, aspect="auto", cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
            cols = list(H.columns)
            ax.scatter([cols.index(k) for k in sig["k"] if k in cols],
                       [coords.index(c) for c, k in zip(sig["coord"], sig["k"]) if k in cols], s=6, c="red",
                       label="probe decodes the animal\nabove text baseline (p < .05)")
            ax.set_yticks(range(len(coords)), [coord_label(m, c) for c in coords] if j == 0 else [], fontsize=5)
            ax.set_title(f"{MODEL_NAME[m]}: {name}", fontsize=9)
            ax.set_xlabel("layer")
            if j == 0:
                ax.set_ylabel("patched token")
    fig.subplots_adjust(top=.95, bottom=.04, hspace=.25)
    fig.legend(*axes[0, -1].get_legend_handles_labels(), fontsize=9, loc="upper right", bbox_to_anchor=(.9, .985))
    fig.colorbar(im, ax=axes, shrink=.4, label=YLAB)
    fig.suptitle("Single-token patching (cross-attribute pairs; first column: same-attribute pairs)", fontsize=11, y=.975)
    plt.show()
