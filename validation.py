"""Real HTR output against synthetic twins with the same number of edits (Sect. 10).

`validation/` holds the recogniser's side only: the identifiers of the papyri that were read
(`papyri.csv`), its text as it came out (`anagnostes/`), and its reading of the lines that
could be matched to the edition (`aligned.jsonl`). The clean text of those lines is taken from
the corpus by line number, and the twins are built here: the clean lines degraded by the
default noise with exactly as many edits as the reading has. A model trained on clean text is
scored on all three; nothing is trained on noisy text.

Three more kinds of twins with the same number of edits ask what makes real errors cheaper than
scattered ones (Sect. 10.4): `burst` groups them into runs of 2-4 letters, `runs` moves the
papyrus's own error runs to random places, and `place` leaves the real errors where they are;
in all three the written letters are drawn at random. `raw_compare` scores what a user of the
recogniser would get: every line it returned, with nothing discarded.
"""
import re

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

import corpus
import degrade
import models
import tasks
from config import CI, N_BOOT, ROOT, SEED

DIR = ROOT / "validation"
FLAG = {"T1": "t1_type", "T2": "t2_dating", "T3": "t3_doc_lit", "T4": "t4_search"}
N_TWINS = 5
KINDS = ("scatter", "burst", "runs", "place")
TRIES = 40


def load(used_only=True):
    """Papyri with their matched line numbers and the reading of those lines."""
    papyri = pd.read_csv(DIR / "papyri.csv")
    if used_only:
        papyri = papyri[papyri["outcome"] == "used"]
    aligned = pd.read_json(DIR / "aligned.jsonl", lines=True)
    return papyri.merge(aligned, on="doc_id")


def letters(text):
    return "".join(c for c in text if c in degrade.IDX)


def error_runs(clean, real):
    """(offset, letters covered, ops) of every run of touching errors of a reading.

    The offset is that of the first letter in the joined clean lines; the ops are those of a
    Levenshtein alignment of each line with its reading.
    """
    out, base = [], 0
    for a, b in zip(clean, real):
        at = [i for i, c in enumerate(a) if c in degrade.IDX]
        end = None
        for op in Levenshtein.editops(letters(a), letters(b)):
            if op.src_pos != end:
                start = at[op.src_pos] if op.src_pos < len(at) else len(a)
                out.append((base + start, []))
            out[-1][1].append(op.tag)
            end = op.src_pos + (op.tag != "insert")
        base += len(a) + 1
    return [(i, sum(t != "insert" for t in ops), ops) for i, ops in out]


def write_runs(text, spans, r):
    """The text with the ops of every span applied, all written letters drawn at random."""
    out, at = [], 0
    for i, _, ops in sorted(spans, key=lambda s: s[:2]):
        out.append(text[at:i])
        at = i
        for op in ops:
            if op != "insert":
                while text[at] not in degrade.IDX:     # a run may continue across a gap
                    out.append(text[at])
                    at += 1
            if op == "insert":
                out.append(degrade.ALPHA[r.integers(len(degrade.ALPHA))])
            elif op == "replace":
                pool = [c for c in degrade.ALPHA if c != text[at]]
                out.append(pool[r.integers(len(pool))])
            at += op != "insert"
    return "".join(out) + text[at:]


def move_runs(text, runs, r):
    """Random places for the runs: within a stretch of letters, at least one letter apart."""
    blocked = np.array([c not in degrade.IDX for c in text])
    used = np.zeros(len(text), bool)

    def places(width, margin):
        bad = np.concatenate([[0], np.cumsum(blocked)])
        taken = np.concatenate([[0], np.cumsum(used)])
        i = np.arange(len(text) - width + 1)
        lo, hi = np.maximum(i - margin, 0), np.minimum(i + width + margin, len(text))
        return i[(bad[i + width] == bad[i]) & (taken[hi] == taken[lo])]

    todo = sorted((ops for _, _, ops in runs),
                  key=lambda ops: -sum(t != "insert" for t in ops) - r.random() / 2)
    spans = []
    while todo:                                        # longest runs first
        ops = todo.pop(0)
        width = sum(t != "insert" for t in ops)
        free = places(max(width, 1), 1)
        if not len(free) and len(ops) > 1:             # no room: split the run in two
            todo[:0] = [ops[:len(ops) // 2], ops[len(ops) // 2:]]
            continue
        if not len(free):
            free = places(max(width, 1), 0)
        if len(free):
            i = int(free[r.integers(len(free))])
            used[i:i + max(width, 1)] = True
            spans.append((i, width, ops))
    return spans


def twins(doc_id, clean, k, real=None, kind="scatter"):
    """The clean lines with k edits, arranged as `kind` says, under N_TWINS seeds.

    A random letter can shorten the alignment, so `runs` and `place` are redrawn up to TRIES
    times and the draw closest to k edits is kept; a few stay slightly below k.
    """
    if kind in ("scatter", "burst"):
        tag, variant = ("twin", "base") if kind == "scatter" else ("twin-burst", "bursty")
        return [degrade.degrade_doc(clean, k, degrade.rng(tag, doc_id, seed), variant)[0]
                for seed in range(1, N_TWINS + 1)]
    text, runs, out = "\n".join(clean), error_runs(clean, real), []
    for seed in range(1, N_TWINS + 1):
        r = degrade.rng("twin-" + kind, doc_id, seed)
        best, reached = text, -1
        for _ in range(TRIES):
            new = write_runs(text, move_runs(text, runs, r) if kind == "runs" else runs, r)
            d = Levenshtein.distance(letters(text), letters(new))
            if reached < d <= k:
                best, reached = new, d
            if reached == k:
                break
        out.append(best.split("\n"))
    return out


def versions(task, docs, kind="scatter"):
    """The task's validation papyri with label, clean lines, reading and twins."""
    table = docs if task == "T4" else tasks.TABLE[task](docs)
    val = load()
    val = val[val[FLAG[task]]]
    keep = ["doc_id", "lines", "group", "fold"] + (["y"] if "y" in table else [])
    val = val.merge(table[keep].rename(columns={"lines": "edition"}), on="doc_id")
    val["clean"] = [[ed[i] for i in idx] for ed, idx in zip(val["edition"], val["lines"])]
    val["twins"] = [twins(*row, kind) for row in
                    zip(val["doc_id"], val["clean"], val["edits"], val["real"])]
    return table, val.reset_index(drop=True)


def _fit(name, task, train):
    m = models.build(name, task)
    x = list(train["lines"]) if name == "linelen" else ["\n".join(ls) for ls in train["lines"]]
    return m.fit(x, train["y"].to_numpy())


def _predict(name, m, lines_col):
    x = list(lines_col) if name == "linelen" else ["\n".join(ls) for ls in lines_col]
    return np.asarray(m.predict(x))


def _parts(task, table, val):
    """(training documents, rows of `val` to score) such that no model has seen its papyri."""
    if task == "T1":      # cross-validated: each papyrus by the fold model that did not see it
        return [(table[table["fold"] != f], np.flatnonzero(val["fold"] == f))
                for f in sorted(val["fold"].unique())]
    # one model; the papyri of the real-HTR set and their duplicates stay out
    train = table[(table["split"] == "train") & ~table["group"].isin(set(val["group"]))]
    return [(train, np.arange(len(val)))]


def predictions(task, name="tfidf", kind="scatter"):
    """Predictions on the clean text, the reading and each twin, by a model that never saw them."""
    table, val = versions(task, corpus.load(), kind)
    out = {v: np.empty(len(val), dtype=object) for v in ("clean", "real", *range(N_TWINS))}
    for train, rows in _parts(task, table, val):
        m = _fit(name, task, train)
        sub = val.iloc[rows]
        out["clean"][rows] = _predict(name, m, sub["clean"])
        out["real"][rows] = _predict(name, m, sub["real"])
        for j in range(N_TWINS):
            out[j][rows] = _predict(name, m, [t[j] for t in sub["twins"]])
    return val, out


def compare(task, name="tfidf", kind="scatter", n_boot=N_BOOT):
    """Score on clean text, real output and twins; real minus twins with a paired interval."""
    val, pred = predictions(task, name, kind)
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
    return {"task": task, "model": name, "kind": kind, "papyri": len(val),
            "clean": tasks.score(task, y, pred["clean"]), "real": real, "twins": twin,
            "diff": real - twin, "diff_lo": float(lo), "diff_hi": float(hi)}


def raw_lines(doc_id):
    """Everything the recogniser returned for a papyrus, reduced to letters and gap tokens."""
    text = (DIR / "anagnostes" / f"{doc_id}.txt").read_text(encoding="utf-8")
    text = re.sub(r"\([^()]*\)", "", text)              # expansions of abbreviations
    text = re.sub(r"[\[\].?]+", corpus.GAP, text)       # its marks for lost and unread text
    lines = [corpus.l3(corpus.normalize(ln)) for ln in text.split("\n")]
    return [ln for ln in lines if ln] or [""]


def raw_compare(task, name="tfidf"):
    """Score on the whole edition and on the raw output, nothing discarded (Online Resource S10).

    Every papyrus that was read counts, also those the final set leaves out for a CER above
    50%, too few matched lines or too few letters.
    """
    table = tasks.TABLE[task](corpus.load())
    if task == "T2":
        table = table[table["evaluated"]]
    read = pd.read_csv(DIR / "papyri.csv")
    has_text = np.array([(DIR / "anagnostes" / f"{d}.txt").exists() for d in read["doc_id"]])
    read = read[read[FLAG[task]] & has_text][["doc_id", "outcome"]]
    read = read.merge(table, on="doc_id").reset_index(drop=True)
    read["raw"] = [raw_lines(d) for d in read["doc_id"]]
    pred = {v: np.empty(len(read), dtype=object) for v in ("lines", "raw")}
    full = tasks.TABLE[task](corpus.load())
    for train, rows in _parts(task, full, read):
        m = _fit(name, task, train)
        for v in pred:
            pred[v][rows] = _predict(name, m, read[v].iloc[rows])
    y, used = read["y"].to_numpy(), (read["outcome"] == "used").to_numpy()
    return pd.DataFrame([{"task": task, "model": name, "papyri": part, "n": int(rows.sum()),
                          "edition": tasks.score(task, y[rows], pred["lines"][rows]),
                          "raw": tasks.score(task, y[rows], pred["raw"][rows])}
                         for part, rows in (("real-HTR set", used),
                                            ("all read", np.ones(len(read), bool)))])


def search_compare(preisigke=None, kind="scatter"):
    """T4 over the matched lines: every search method on the reading and on the twins."""
    import search
    docs = corpus.load()
    _, val = versions("T4", docs, kind)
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
