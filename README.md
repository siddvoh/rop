# Does the Selected Object Reach the Reader?

Code, data, and an offline replay for the paper *Does the Selected Object Reach the Reader?
Auditing Identity Handoffs in Grounded Language-Model Pipelines*.

Siddharth Vohra, Runmin Jiang, Xiaomo Li, and Min Xu (Carnegie Mellon University).
Published in the Proceedings of the 1st Workshop on Grounding Language Models (GroundLM 2026)
at EMNLP 2026.

- Project website: https://opensciagent.github.io/rop
- Project page: https://siddvoh.com/identity-handoffs/
- Paper: https://aclanthology.org/2026.groundlm-1.70/
- arXiv preprint: https://arxiv.org/abs/2609.04579

## What the work is

A grounded language-model pipeline does three things in sequence: it selects an object, it
retrieves passages for that object, and it answers from the retrieved evidence. If the object
the selector picked never reaches the reader, the handoff between those stages has failed.
Benchmark recall does not catch this, because it scores the dataset-linked object, which is not
always the object the selector chose.

We audit 600 human-written HybridQA questions across three selector families. On the 1,463
resolvable records where the selected object matches the dataset-traced passage, exact key
lookup and exact title matching return the object every time. Given the same decoded selected
title, body-only BM25 omits it on 389 records (26.6 percent) at cutoff five, while hybrid
retrieval with reranking omits it on 14 records (1.0 percent). The two identities differ on 329
of 1,792 resolvable records, and with original-question rankings their top-five checks disagree
on 106 records (5.9 percent). Frozen reader comparisons associate the aligned object's presence
with 28.6 to 31.0 points higher exact match. On a deliberately selected 64-item cohort, deleting
that passage lowers exact match sharply, while deleting a comparison passage of similar length
does not reproduce the drop.

The released instrument is the Returned-Object Profile (ROP): an executable record of the target,
the returned-ID field, the cutoff, the membership rule, and the complete expected population.

## Layout

```
code/
  replay.py          the offline replay; rebuilds the reported aggregates from the records
  contracts/         the ROP schema, reference evaluator, kernel, synthetic fixtures, example
  analysis/          the programs that rebuild each evidence report from the frozen records
  ccr/               the implementation the experiments ran
  ccr_retrieval/     the import shim the frozen implementation hash was taken through
  experiments/       the programs that froze the cohorts and ran the retriever sweep
  tests/             tests of the ROP schema and reference evaluator on the synthetic fixtures
configs/             the frozen experiment configurations
data/
  released/          the question cohorts and the frozen candidate lists
  results/released/  the frozen result bundles, retriever rankings, and their provenance
  evidence/          one report per reported analysis, plus the trace-deletion records
  generated/         the hosted-call archive and the Qwen and development-audit archive
  manifests/         the file manifest, the checksum list, and the run provenance
```

## Requirements

The replay needs CPython 3.10 or newer built with SQLite FTS5, about 150 MiB of free space, and
only the Python standard library. It uses no credentials, makes no network calls, and makes no
model calls. `requirements.txt` and `requirements-gpu.txt` cover the experiment code and the GPU
retriever runs, which the replay does not execute.

## Reproduce

```bash
python3 -I -B code/replay.py
```

The replay runs these steps and stops at the first difference:

1. It checks every file against its byte count and SHA-256 hash in
   `data/manifests/ARTIFACT_MANIFEST.json` and scans every file, including the members of both
   archives, for machine paths and email addresses.
2. It replays every call in `data/generated/ccr_primary_hosted_call_archive.zip` through the
   strict response parsers and checks each call against its row in the bridge, rewrite, and
   answer ledgers. It then rebuilds the hosted-call ledger summary from those records.
3. It rebuilds the analysis reports in `data/evidence/` from the frozen rankings and reader
   records and compares each result byte for byte with the released report. It checks the
   keyword-index reconstruction report against the reconstruction script's contract.
4. It rebuilds the identifier-aware executor results for the primary cohort from the frozen
   rankings in `data/evidence/identifier_aware_primary_rankings.jsonl`, and rebuilds the
   corpus-wide title-only round trip from the identifier inventory.
5. It recomputes the result-set hashes and cohort bindings of every released result bundle and
   the retriever-sweep statistics.
6. It rescores every trace-deletion call and rebuilds that experiment's analysis summary.
7. It runs the ROP reference evaluator on the synthetic fixtures and compares every verdict with
   the expected ledgers.

A completed run prints a JSON report with `"status": "reproduced"`. The corpus-wide title-only
round trip issues one query per corpus identifier and takes several minutes;
`--skip-corpus-round-trip` leaves it out.

To run only the ROP schema and reference evaluator tests:

```bash
python3 -I -B -m unittest discover -s code/tests -p 'test_*.py'
```

## Where the recorded paths point

The evidence files under `data/evidence/` record the path each input had when the experiment ran.
Every data path resolves as recorded. Three code paths moved, and `code/replay.py` maps them in
`RECORDED_PATH_PREFIXES` before reading:

| Recorded in the evidence       | Where the file is now |
| ------------------------------ | --------------------- |
| `code/src/ccr/...`             | `code/ccr/...`        |
| `code/configs/experiments/...` | `configs/...`         |
| `scripts/...`                  | `code/analysis/...`   |

Each cohort file carries a `config_sha256` taken over the configuration as it stood when that run
was made, so hashing `configs/hybridqa_natural_v2.yaml` or `configs/hybridqa_natural_v3.yaml` today
gives a different digest. `code/analysis/recompute_mismatch_stack_cutoffs.py` rebuilds the v2 form
and checks it against the run manifest that used it.

## Data

The primary cohort is 600 human-written HybridQA questions selected by a salted hash rule, at
most one question per table. The cohort files record the salt, the source hash, each item's
selection hash, and the cohort hash, and `data/released/hybridqa_natural_candidates/` freezes the
7,201 training and 455 development candidates. The hosted-model records cover question-only,
predicted-fact, and query-rewrite conditions for three model families, with Gemini
no-knowledge-base and oracle-passage controls. The API-call ledgers keep the terminal-attempt
status and invalid-output fields of every call, and the answer ledgers keep the ordered evidence
links and normalized answer scores. The retrieval release covers five frozen stacks, and its
provenance record pins the model revisions. The Qwen archive contains 335 selector rows and a
1,397-item development audit with 13,970 ranking cells. Invalid responses, terminal failures, and
unissued answer cells stay explicit in their declared denominators rather than being dropped.

The trace-deletion records under `data/evidence/gemini_passage_ablation_v1/` keep the visible
request, the parser-visible output, and the status of every call. The three preflight calls are
stored separately and excluded from the analysis.

## The keyword index

The 418 MB SQLite BM25 index is not included. `code/analysis/reconstruct_hybridqa_bm25.py
--download --output-dir DIR` rebuilds it from the pinned WikiTables-WithLinks commit and checks
the result against the recorded hashes. It is the only command here that reaches the network, and
the replay never calls it. With the rebuilt index,
`code/analysis/recompute_identifier_aware_executors.py --source-db DIR/hybridqa_bm25.sqlite`
reruns the identifier-aware executors from scratch.

## License

MIT, see `LICENSE`. The HybridQA questions and tables come from the public HybridQA release and
keep their own terms.

## Citation

```bibtex
@inproceedings{vohra-etal-2026-selected,
  title     = {Does the Selected Object Reach the Reader? Auditing Identity Handoffs in Grounded Language-Model Pipelines},
  author    = {Vohra, Siddharth and Jiang, Runmin and Li, Xiaomo and Xu, Min},
  booktitle = {Proceedings of the 1st Workshop on Grounding Language Models: Learning Faithfully and Efficiently ({G}round{LM} 2026)},
  month     = oct,
  year      = {2026},
  address   = {Budapest, Hungary},
  publisher = {Association for Computational Linguistics},
  pages     = {966--980},
  doi       = {10.18653/2026.groundlm-1.70},
  url       = {https://aclanthology.org/2026.groundlm-1.70/}
}
```

## Contact

Siddharth Vohra, Carnegie Mellon University.
