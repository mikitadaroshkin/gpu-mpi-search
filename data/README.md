# Corpus

`corpus/` holds 22 short plain-text documents, one topic per file. The filename
stem is the document id (e.g. `bm25.txt` -> `bm25`). Each document's first line is
its title; the rest is the body.

The documents are **original prose written for this repository** -- short,
self-contained explanations of information-retrieval and high-performance-computing
concepts. Writing them from scratch keeps the corpus free of any third-party
licensing and lets the labelled queries in `qrels.json` target known answers.

`qrels.json` is the evaluation set: a handful of hand-authored queries, each with
the document id(s) judged relevant. `search/evaluate.py` ranks every query with the
engine and scores the rankings against these judgements (hit@k, recall@k, MRR).

No client, proprietary, or personal data appears anywhere in this repository.
