"""Real HTR output against synthetic twins with the same number of edits (Sect. 10).

`validation/` holds the recogniser's side only: the identifiers of the papyri that were read
(`papyri.csv`), its text as it came out (`anagnostes/`), and its reading of the lines that
could be matched to the edition (`aligned.jsonl`). The clean text of those lines is taken from
the corpus by line number, and the twins are built here: the clean lines degraded by the
default noise with exactly as many edits as the reading has. A model trained on clean text is
scored on all three; nothing is trained on noisy text.
"""
import numpy as np
import pandas as pd

import corpus
import degrade
import models
import tasks
from config import CI, N_BOOT, ROOT, SEED

DIR = ROOT / "validation"
FLAG = {"T1": "t1_type", "T2": "t2_dating", "T3": "t3_doc_lit", "T4": "t4_search"}
N_TWINS = 5


def load(used_only=True):
    """Papyri with their matched line numbers and the reading of those lines."""
    papyri = pd.read_csv(DIR / "papyri.csv")
    if used_only:
        papyri = papyri[papyri["outcome"] == "used"]
    aligned = pd.read_json(DIR / "aligned.jsonl", lines=True)
    return papyri.merge(aligned, on="doc_id")


def twins(doc_id, clean, k):
    """The clean lines with exactly k edits of the default noise, under N_TWINS seeds."""
    return [degrade.degrade_doc(clean, k, degrade.rng("twin", doc_id, seed))[0]
            for seed in range(1, N_TWINS + 1)]


def versions(task, docs):
    """The task's validation papyri with label, clean lines, reading and twins."""
    table = docs if task == "T4" else tasks.TABLE[task](docs)
    val = load()
    val = val[val[FLAG[task]]]
    keep = ["doc_id", "lines", "group", "fold"] + (["y"] if "y" in table else [])
    val = val.merge(table[keep].rename(columns={"lines": "edition"}), on="doc_id")
    val["clean"] = [[ed[i] for i in idx] for ed, idx in zip(val["edition"], val["lines"])]
    val["twins"] = [twins(d, c, k) for d, c, k in zip(val["doc_id"], val["clean"], val["edits"])]
    return table, val.reset_index(drop=True)


def _fit(name, task, train):
    m = models.build(name, task)
    x = list(train["lines"]) if name == "linelen" else ["\n".join(ls) for ls in train["lines"]]
    return m.fit(x, train["y"].to_numpy())


def _predict(name, m, lines_col):
    x = list(lines_col) if name == "linelen" else ["\n".join(ls) for ls in lines_col]
    return np.asarray(m.predict(x))


def predictions(task, name="tfidf"):
    """Predictions on the clean text, the reading and each twin, by a model that never saw them."""
    table, val = versions(task, corpus.load())
    out = {v: np.empty(len(val), dtype=object) for v in ("clean", "real", *range(N_TWINS))}
    if task == "T1":      # cross-validated: each papyrus by the fold model that did not see it
        parts = [(table[table["fold"] != f], np.flatnonzero(val["fold"] == f))
                 for f in sorted(val["fold"].unique())]
    else:                 # one model; the validation papyri and their duplicates stay out
        train = table[(table["split"] == "train") & ~table["group"].isin(set(val["group"]))]
        parts = [(train, np.arange(len(val)))]
    for train, rows in parts:
        m = _fit(name, task, train)
        sub = val.iloc[rows]
        out["clean"][rows] = _predict(name, m, sub["clean"])
        out["real"][rows] = _predict(name, m, sub["real"])
        for j in range(N_TWINS):
            out[j][rows] = _predict(name, m, [t[j] for t in sub["twins"]])
    return val, out


def compare(task, name="tfidf", n_boot=N_BOOT):
    """Score on clean text, real output and twins; real minus twins with a paired interval."""
    val, pred = predictions(task, name)
    y = val["y"].to_numpy()

    def scores(w=None):
        real = tasks.score(task, y, pred["real"], w)
        twin = float(np.mean([tasks.score(task, y, pred[j], w) for j in range(N_TWINS)]))
        return real, twin

    real, twin = scores()
    r = np.random.default_rng(SEED)
    diffs = []
    for _ in range(n_boot):
        w = np.bincount(r.integers(len(val), size=len(val)), minlength=len(val))
        a, b = scores(w)
        diffs.append(a - b)
    lo, hi = np.quantile(diffs, [(1 - CI) / 2, 1 - (1 - CI) / 2])
    return {"task": task, "model": name, "papyri": len(val),
            "clean": tasks.score(task, y, pred["clean"]), "real": real, "twins": twin,
            "diff": real - twin, "diff_lo": float(lo), "diff_hi": float(hi)}


def search_compare(preisigke=None):
    """T4 over the matched lines: every search method on the reading and on the twins."""
    import search
    docs = corpus.load()
    _, val = versions("T4", docs)
    clean = [ln for ls in val["clean"] for ln in ls]
    sets = search.build_queries(docs, preisigke=preisigke)
    queries = sorted({q for qs in sets.values() for q in qs})
    queries = [q for q in queries if any(q in u for u in clean)]
    rel = search.relevance(queries, clean)
    train = docs[(docs["split"] == "train") & ~docs["group"].isin(set(val["group"]))]
    ranker = search.Ranker([ln for ls in train["lines"] for ln in ls])

    def run(units):
        per = search.run_methods(queries, units, rel, ranker=ranker)
        return pd.DataFrame({m: search.metrics(pq) for m, pq in per.items()}).T

    real = run([ln for ls in val["real"] for ln in ls])
    twin = sum(run([ln for t in val["twins"] for ln in t[j]])
               for j in range(N_TWINS)) / N_TWINS
    out = real.join(twin, lsuffix="_real", rsuffix="_twins")
    out.insert(0, "queries", len(queries))
    return out[["queries"] + sorted(c for c in out.columns if c != "queries")]
