# Which papyrus HTR is good enough?

Reference code and validation data for *Which papyrus HTR is good enough?
Character-error-rate tolerance of four papyrological tasks on Greek texts* (A. Repushko and
E. Chepel).

The paper asks how accurate handwritten text recognition of Greek papyri has to be before four
papyrological tasks stop working. Editions are reduced to what an error-free recogniser would
return (letters only), degraded to an **exact** character error rate, and fed to each task.
The synthetic noise is then checked against real output: papyri read by the Anagnostes
recogniser are compared with synthetic twins that carry the same number of errors.

Every model is trained on clean text. It is tested on synthetic noise and on real HTR output.

This repository is a compact reimplementation of that pipeline: it is the minimum needed to
reproduce what the paper reports, not the production code that produced the published numbers.
See [Differences from the paper's own run](#differences-from-the-papers-own-run).

## Layout

| File | Paper |
|---|---|
| `config.py` | seeds, CER grid, split fractions, size bins, BM25 settings |
| `corpus.py` | EpiDoc → preserved text → letters only; document table; TM and near-duplicate groups; splits (Sects. 3.2, 3.3, 5.1, Online Resource S3) |
| `degrade.py` | exact-CER degradation, lost lines, error-shape variants (Sect. 5.3, S4) |
| `tasks.py` | T1–T3 label tables, macro-F1 / MAE, trivial baselines, line-length features (Sect. 4) |
| `models.py` | TF-IDF, fastText, char-CNN, ByT5-small, line-length control (Sect. 6, S5) |
| `search.py` | T4 query sets and the eight search methods (Sects. 4.4, 6, S1) |
| `analyze.py` | paired bootstrap, retention, c95 / c90, size bins (Sect. 7) |
| `validation.py` | real HTR output against four kinds of synthetic twins, and the raw output (Sect. 10, S10) |
| `validation/` | the recogniser's output on the papyri of the real-HTR set, and the paper's scores (see below) |
| `run.py` | command line |

Tasks are numbered as in the paper: T1 document type, T2 dating, T3 documentary versus literary,
T4 search. The letters-only level, L2 in the paper, is called L3 in the code.

## Data

Two inputs are downloaded separately and are not redistributed here:

* **papyri.info EpiDoc** (CC-BY), pinned at commit `fd88c0c`: the editions themselves.
* **Grammateus export** `papyri.csv`: document-type labels, needed for T1 only.

Put them under a data directory and point `HTR_DATA` at it (it defaults to `./data`):

```
data/
  idp.data/          # git clone https://github.com/papyri/idp.data
  grammateus/papyri.csv
```

One of the four T4 query sets is built from the OCR text of the Preisigke supplements, which is
in copyright; pass it explicitly with `search.build_queries(docs, preisigke=text)`. Without it
the other three sets are used.

### The real-HTR set

This is the set of Sect. 10 of the paper, not the validation split on which models are tuned.

`validation/` holds the output of the recogniser and nothing of the papyri themselves: no
images, no links to images, no edition text and no metadata. A papyrus is named by its
identifier only, `ddbdp/<file>` or `dclp/<file>`, the name of its file in `idp.data`.

| File | Content |
|---|---|
| `papyri.csv` | the 459 papyri that were read: identifier, the tasks it serves, whether it is in the final set (`outcome`: 373 `used`, 73 `left out`, 13 `no line matched`), measured CER, number of edits, letters and lines matched to the edition, share of edition lines lost |
| `anagnostes/` | the text Anagnostes returned for each papyrus, one file per papyrus (457; two papyri gave no line). One detected line per text line, in reading order, with an empty line between images. The notation is the recogniser's own: square brackets for lost text, round brackets for expansions of abbreviations |
| `aligned.jsonl` | for the 446 papyri with matched lines: the numbers of the edition lines that found a reading (`lines`, counted from 0 in the document table) and the reading of each, reduced to letters, with lost text marked where the edition marks it (`real`) |
| `scores.csv` | the scores of the paper's own run for every model, task and CER group: clean text, real output, mean of five twins, and their difference with its 95% interval |
| `scores_twin_kinds.csv` | the same for four kinds of twins with the same number of edits (Table S8): `scatter` (the default noise), `burst` (runs of 2–4 letters), `runs` (the papyrus's own error runs at random places), `place` (the real errors, with random letters written). `closed_*` is the share of the gap between `scatter` and real output that a kind closes |
| `scores_raw_output.csv`, `scores_raw_search.csv` | scores on everything the recogniser returned, nothing discarded, against the whole edition (Table S9): for the real-HTR set, for all papyri read and for those left out |
| `scores_retrained.csv` | models retrained on degraded text, on twins and on real output (Table S10); this code no longer trains them |
| `dating_century_period.csv` | share of papyri dated to the right century and period, on synthetic noise, real and raw output (Table S2) |
| `dating_bursts.csv` | dating thresholds under scattered errors and under bursts (Table S5) |
| `bm25_tuned_on_noise.csv` | recall@20 of BM25 tuned on validation text at 0, 10, 20 and 30% CER (`tuned_on`), on the test split (`c0`–`c30`) and on the matched lines: clean, real, and five scattered twins (Sect. 11.2) |

Recognition: lines detected by the four-model line pipeline of Anagnostes, read by its
recogniser with a beam of 8, without a language model and without the second stage that
restores lost text. None of the papyri was part of the recogniser's training data. The final
set keeps papyri with a CER of at most 50%, at least 3 matched lines and at least 50 letters
on them.

The clean text of the matched lines comes from the corpus you build, by line number, and the
twins are generated by `validation.py`: the same lines degraded by the default noise with
exactly the number of edits in `papyri.csv`, under five seeds.

## Run

```sh
pip install -r requirements.txt
export HTR_DATA=/path/to/data

python run.py corpus                                     # ~20 s on 12 cores
python run.py experiment --task T3 --model tfidf --cers 0 5 10 20 30 --seeds 1 2 3
python run.py search     --cers 0 10 20 30               # all eight methods
python run.py queries                                    # just the query sets
python run.py validation --task T1 --model tfidf         # real output against twins
python run.py validation --task T4                       # the same for search, over lines
python run.py validation --task T1 --kind runs           # twins with the real error runs
python run.py raw        --task T1                       # the raw output, nothing discarded
python run.py tune-bm25  --cers 0 20                     # BM25 tuned on clean and on noisy text
```

`--limit N` samples N documents per split for a quick check; note that recall@20 is defined
against the corpus being searched, so a limited run is not comparable to a full one.
`--variant bursty|sub_only|uniform|uneven` and `--lost-lines 10|20|30` reproduce the error-shape
and lost-lines analyses of the Online Resource. `--task T2` also prints the share of documents
dated to the right century and period. fastText needs `fasttext`; char-CNN and
ByT5-small need `torch` (and `transformers`).

`validation` prints the score on the clean text of the matched lines, on the real output and on
the twins, and the difference between the last two with a paired bootstrap interval over
papyri. With TF-IDF this code gives:

| Task | Clean | Real | Twins | Real − twins (95% interval) | Paper |
|---|---|---|---|---|---|
| T1 document type, macro-F1 | 0.858 | 0.839 | 0.486 | +0.35 (+0.29, +0.43) | 0.861, 0.823, 0.501 |
| T2 dating, MAE in years | 73 | 107 | 133 | −26 (−39, −15) | 73, 107, 129 |
| T3 documentary vs literary, macro-F1 | 0.962 | 0.907 | 0.882 | +0.03 (−0.02, +0.07) | 0.975, 0.936, 0.880 |

`--kind` changes how the errors of the twins are arranged. For document type with TF-IDF:

| Twins | This code | Paper |
|---|---|---|
| `scatter` | 0.486 | 0.501 |
| `burst` | 0.692 | 0.655 |
| `runs` | 0.701 | 0.702 |
| `place` | 0.790 | 0.769 |
| real output | 0.839 | 0.823 |

`raw` gives, with TF-IDF, on the edition and on the raw output of the same papyri:

| Task | Real-HTR set | Paper | All papyri read | Paper |
|---|---|---|---|---|
| T1, macro-F1 | 0.874 → 0.815 | 0.865 → 0.779 | 0.887 → 0.819 | 0.880 → 0.784 |
| T2, MAE in years | 70 → 110 | 69 → 110 | 73 → 119 | 73 → 118 |
| T3, macro-F1 | 0.975 → 0.885 | 0.975 → 0.929 | 0.962 → 0.834 | 0.963 → 0.867 |

## Differences from the paper's own run

* Splits come out at 50,919 / 6,397 / 6,530 documents against the paper's 51,042 / 6,370 /
  6,434, and a given document may fall into another split than in the paper. The grouping rule
  is the same; the near-duplicate components differ slightly because the MinHash candidates are
  queried in a different order. Corpus totals are identical: 63,846 documents and 18,594,905
  letters.
* The degradation budget is spent over the task's own evaluation set rather than over the whole
  split, so each experiment hits its target CER exactly on the text it scores.
* Edits are placed on the scored letter sequence (non-adjacent there), not within the runs
  between gap tokens. The paper's rule leaves letters on either side of a gap non-adjacent for
  placement although they are adjacent once the gaps are stripped for scoring, which lets a few
  edits cancel in heavily fragmented documents; the paper's own code recovers by redrawing.
  Placing on the scored sequence gives the same distribution and makes the invariant hold by
  construction.
* Hyperparameters are not re-tuned here, except by `tune-bm25`. The values in `models.FROZEN` and `config.BM25` are the
  ones the paper tuned once on the clean validation split and then froze.
* Validation. The twins are drawn by this code's noise, so they are not the paper's twins
  letter for letter, though they carry the same number of edits. Because the splits differ,
  T2 and T3 are scored by a model trained on this code's training split without the validation
  papyri and their near-duplicates, and T1 by the fold model that did not see the papyrus, as
  in the paper. Search runs with the query sets this code builds: 364 of them occur in the
  matched lines without the Preisigke stems, against 1,073 in the paper. The alignment of the
  recogniser's lines to the edition is not reimplemented; `aligned.jsonl` is its result.

Because of these, numbers from this code are close to the published ones but not identical to
the decimal. The small difference for T3 in the table above does not exclude zero here; in the
paper it does (+0.06, interval +0.02 to +0.09).

## Changes since the first release

December 2026:

* Three more kinds of twins (`--kind burst|runs|place`), the raw output (`raw`), century and
  period accuracy for dating, and the tuning of BM25 on noisy text (`tune-bm25`), with the
  paper's scores for each in `validation/`.
* Fixed BM25 for queries shorter than its n-grams: they matched nothing.
* Fixed `search.metrics`: a query for which a ranking method returned nothing was left out of
  recall@20, MRR and nDCG@10; it now counts as 0. Earlier ranking scores were too high.
* Fixed `--variant bursty` on long documents, which could stop with "degradation invariant not
  met". Scattered errors are unchanged.

November 2026:

* Added the validation on real HTR output (`validation.py`, `validation/`).
* Removed the regime that retrained models on degraded text (`--regime matched`); the paper no
  longer reports it.
* Fixed the seeding of `degrade.degrade_doc`: the document and the noise seed did not reach
  the edit positions, so different noise seeds gave the same degraded text. Curves computed
  with the earlier version used one noise draw whatever `--seeds` said.

## Licence

The code in this repository is MIT-licensed; see `LICENSE`.

The editions are CC-BY from papyri.info and are not included here. Cite the papyri.info
`idp.data` repository and the Grammateus project if you use them.
