"""Driver: build the corpus, degrade it to an exact CER, run a task, score the curve.

Every model is trained on clean text and tested on degraded text or on real HTR output.
"""
import argparse
import json

import pandas as pd

import analyze
import corpus
import degrade
import models
import tasks
from config import BM25_GRID, CER_GRID, OUT, TEST_SEEDS


def texts(lines_col):
    return ["\n".join(ls) for ls in lines_col]


def fit(task, name, train, **kw):
    m = models.build(name, task, **kw)
    if name == "linelen":
        return m.fit(list(train["lines"]), train["y"].to_numpy())
    return m.fit(texts(train["lines"]), train["y"].to_numpy())


def predict(name, m, frame):
    return m.predict(list(frame["lines"]) if name == "linelen" else texts(frame["lines"]))


def degraded(frame, c, seed, variant="base", p=0):
    if c == 0 and p == 0:
        return frame
    out = degrade.degrade_split(frame, c, seed, variant, p)
    return frame.drop(columns=["lines"]).merge(out[["doc_id", "lines"]], on="doc_id")


def experiment(task, name, cers=(0, 10), seeds=(1,), limit=None, variant="base", p=0):
    docs = corpus.load()
    table = tasks.TABLE[task](docs)
    if limit:
        table = pd.concat([g.sample(min(limit, len(g)), random_state=0)
                           for _, g in table.groupby("split")])
    rows = []
    folds = sorted(table["fold"].dropna().unique()) if task == "T1" else [None]
    for fold in folds:
        if fold is None:
            train, test = table[table.split == "train"], table[table.split == "test"]
        else:
            train, test = table[table.fold != fold], table[table.fold == fold]
        if task == "T2":
            test = test[test["evaluated"]]
        m = fit(task, name, train)        # trained once, on clean text
        for c in cers:
            for seed in seeds:
                te = degraded(test, c, seed, variant, p)
                pred = predict(name, m, te)
                rows.append(pd.DataFrame({"c": float(c), "seed": seed, "unit": te["doc_id"],
                                          "letters": te["letters"], "y": te["y"], "pred": pred}))
    return pd.concat(rows, ignore_index=True)


def search_curve(cers=(0, 10, 20, 30), seed=1, limit=None, preisigke=None):
    """T4: every search method over the degraded test corpus, as recall@20 and filter P/R/F1."""
    import search
    docs = corpus.load()
    train = docs[docs.split == "train"]
    test = docs[docs.split == "test"]
    if limit:
        test = test.sample(min(limit, len(test)), random_state=0)
    sets = search.build_queries(docs, preisigke=preisigke)
    clean = texts(test["lines"])
    queries = sorted({q for qs in sets.values() for q in qs})
    queries = [q for q in queries if any(q in u for u in clean)]
    rel = search.relevance(queries, clean)
    ranker = search.Ranker(texts(train["lines"]))
    rows = []
    for c in cers:
        # keep the degraded frame in the order relevance was indexed in
        frame = degraded(test, c, seed).set_index("doc_id").loc[test["doc_id"]]
        per = search.run_methods(queries, texts(frame["lines"]), rel, ranker=ranker)
        for m, pq in per.items():
            rows.append({"c": float(c), "method": m, **search.metrics(pq)})
    return pd.DataFrame(rows)


def tune_bm25(cers=(0, 20), limit=None, preisigke=None):
    """BM25 tuned on validation text at each CER, then scored on the test split (Sect. 11.2).

    Every setting of BM25_GRID is scored by document-level recall@20 over the validation split,
    degraded to the CER it is tuned on; the best one is then run over the test split at every
    CER of `cers`.
    """
    import itertools

    import search
    docs = corpus.load()
    train, val, test = (docs[docs.split == s] for s in ("train", "val", "test"))
    if limit:
        val, test = (d.sample(min(limit, len(d)), random_state=0) for d in (val, test))
    queries = sorted({q for qs in search.build_queries(docs, preisigke=preisigke).values()
                      for q in qs})

    def setup(split, seed):
        clean = texts(split["lines"])
        qs = [q for q in queries if any(q in u for u in clean)]
        noisy = {c: texts(degraded(split, c, seed).set_index("doc_id")
                          .loc[split["doc_id"]]["lines"]) for c in cers}
        return qs, search.relevance(qs, clean), noisy

    def term_counts(ranker, data):
        qs, _, noisy = data
        q = search.term_counts([search.query_terms(x, ranker.p["n"]) for x in qs],
                               ranker.bm_vocab)
        return (q.multiply(ranker.bm_idf).tocsr(),
                {c: search.counts(units, ranker.bm_lengths(), ranker.bm_vocab)[0] for c, units in noisy.items()})

    def recall(ranker, data, terms, c):
        qs, rel, _ = data
        scores = (terms[0] @ ranker.bm25_weights(terms[1][c]).T).tocsr()
        found = [len(rel[q] & set(search._top(scores[i].toarray().ravel(), 20)))
                 / min(len(rel[q]), 20) for i, q in enumerate(qs)]
        return sum(found) / len(found)

    on_val, on_test = setup(val, 21), setup(test, 1)       # the noise seeds are never shared
    rankers, on_test_terms, grid = {}, {}, []
    train_units = texts(train["lines"])
    for n in BM25_GRID["n"]:
        rankers[n] = search.Ranker(train_units, {"n": n})
        terms, on_test_terms[n] = (term_counts(rankers[n], d) for d in (on_val, on_test))
        for k1, b in itertools.product(BM25_GRID["k1"], BM25_GRID["b"]):
            rankers[n].p.update(k1=k1, b=b)
            grid += [{"tuned_on": c, "n": n, "k1": k1, "b": b,
                      "val_recall20": recall(rankers[n], on_val, terms, c)} for c in cers]
    grid = pd.DataFrame(grid)
    best = grid.loc[grid.groupby("tuned_on")["val_recall20"].idxmax()]
    rows = []
    for row in best.itertuples():
        rankers[row.n].p.update(k1=row.k1, b=row.b)
        rows.append({"tuned_on": row.tuned_on, "n": row.n, "k1": row.k1, "b": row.b,
                     **{f"test_c{c:g}": recall(rankers[row.n], on_test, on_test_terms[row.n], c)
                        for c in cers}})
    return pd.DataFrame(rows)


def curve_of(task, preds):
    per_c = {c: df for c, df in preds.groupby("c")}
    cv = analyze.curve(task, per_c)
    return cv, analyze.thresholds(cv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["corpus", "experiment", "search", "queries", "tune-bm25",
                                     "validation", "raw"])
    ap.add_argument("--task", default="T3")
    ap.add_argument("--model", default="tfidf")
    ap.add_argument("--cers", type=float, nargs="*", default=CER_GRID)
    ap.add_argument("--seeds", type=int, nargs="*", default=TEST_SEEDS)
    ap.add_argument("--variant", default="base")
    ap.add_argument("--lost-lines", type=int, default=0)
    ap.add_argument("--kind", default="scatter", choices=["scatter", "burst", "runs", "place"],
                    help="how the errors of the synthetic twins are arranged")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if a.step == "corpus":
        corpus.main()
        return
    if a.step == "queries":
        import search
        queries = search.build_queries(corpus.load())
        json.dump(queries, open(OUT / "queries.json", "w"))
        print({k: len(v) for k, v in queries.items()})
        return
    if a.step == "search":
        cv = search_curve([c for c in a.cers if c <= 50], a.seeds[0], a.limit)
        cv.to_csv(OUT / "search_curve.csv", index=False)
        print(cv.to_string(index=False))
        return

    if a.step == "tune-bm25":
        out = tune_bm25(a.cers, a.limit)
        out.to_csv(OUT / "tune_bm25.csv", index=False)
        print(out.round(3).to_string(index=False))
        return

    if a.step == "raw":
        import validation
        out = validation.raw_compare(a.task, a.model)
        out.to_csv(OUT / f"raw_{a.task}_{a.model}.csv", index=False)
        print(out.round(3).to_string(index=False))
        return

    if a.step == "validation":
        import validation
        if a.task == "T4":
            out = validation.search_compare(kind=a.kind)
            out.to_csv(OUT / f"validation_T4_{a.kind}.csv")
            print(out.round(3).to_string())
        else:
            row = validation.compare(a.task, a.model, a.kind)
            json.dump(row, open(OUT / f"validation_{a.task}_{a.model}_{a.kind}.json", "w"),
                      indent=1)
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})
        return

    preds = experiment(a.task, a.model, a.cers, a.seeds, a.limit, a.variant, a.lost_lines)
    tag = f"{a.task}_{a.model}"
    preds.to_parquet(OUT / f"{tag}.parquet")
    cv, th = curve_of(a.task, preds)
    cv.to_csv(OUT / f"{tag}_curve.csv", index=False)
    print(cv.to_string(index=False))
    print(tag, th)
    if a.task == "T2":
        acc = {c: tasks.date_accuracy(df["y"], df["pred"]) for c, df in preds.groupby("c")}
        print(pd.DataFrame(acc).T.rename_axis("c").round(3).to_string())


if __name__ == "__main__":
    main()
