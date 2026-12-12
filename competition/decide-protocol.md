# Muse Decide evaluation protocol

We are testing whether training Muse to identify the source of missing evidence
transfers to unfamiliar policy questions. The generated policy cases are fictional.
The separate UPSC packet is excluded. This protocol precedes model scoring.

## Development decision

Keep the original submission and its ShARC measurements fixed. Train a second
rank-16 adapter with the same one-epoch Halo recipe, once per seed 1701, 1702
and 1703. Seed 1701 is the designated candidate in advance. The other fits
measure variation and cannot replace it. Of 2,048 input rows, 1,280 come from
the existing ShARC training subset and 768 are generated. Halo reserves 2.5%
internally. The input SHA-256 is
`e97e104c7f0020cfdaf98f29c9c12f1d05e58ea2b32d93d47391959da2dcc0f7`.

Compare each fit to its matching original adapter on 128 new development
questions and the existing 64 ShARC development questions. Advance Muse Decide
as a separate cross-domain model if it improves on the new questions in at
least two seeds, seed 1701 improves, and the mean ShARC loss is no more than
three answers per seed. Otherwise report it as an experiment. Retain all
results. The original adapter remains the reproducible hiring entry.

## Transfer test

A separate Codex agent builds 40 fictional policy groups with four evidence views
each. Each group uses a fixed choice order. Score the original Muse model, the
seed-1701 hiring adapter, the three new fits, MetaEncoder, Jev, Gemini Decision,
OpenAI Decisions and Perplexity Decider. Each system receives only the state,
question and four choices. Use the raw highest-scoring choice with no
calibration. Use the same prompt fields and shuffled action order for all
systems. No model or prompt changes follow exposure to these results.

The primary measure is the designated candidate's number correct out of 160
versus base Muse. Report all four views correct together, unnecessary questions,
unsupported verdicts and requests directed to the wrong source. Report paired
95% intervals using 2,000 draws of whole groups within each domain, with seed
20261213. Keep failed predictions in the denominator. These intervals describe
variation across generated groups, not generalization to arbitrary domains.
Record test hashes and freeze the cases before inference.

The locked transfer file has SHA-256
`967efdcf0fe30164d2aee1e1b6c4c001ed9129dbcfeab725fb0cb7c65df11826`.
The sectors are museum loans, freight, conference exhibits and community
gardens. The generated test and training rules share the two-condition logical
structure. This is a transfer test of vocabulary, phrasing and evidence views.
It cannot establish performance on arbitrary rules or independent human cases.

For a second, exploratory check, use 100 original questions from BoolQ
validation, half with each answer. Pair the answer-bearing passage with an
unrelated passage. Score whether the model answers the original question and
requests the correct source for the unrelated passage. Keep these results
separate from the primary measure. Record the generation and source hashes
before making any model calls on them.

The BoolQ pairs have SHA-256
`d97f98db22e2962c414e08bbb1368194fee5bbe7eb77cb1b400e8dd53ccb8c38`,
from the validation file at revision
`35b264d03638db9f4ce671b711558bf7ff0f80d5`. Compare the same systems
with a three-choice menu (yes, no, or obtain the relevant evidence).
For both suites, collect comparator outputs without inspecting their scores
until the development decision is recorded. Check ShARC and WANLI on the
designated candidate as regressions on previously seen evaluation sets.
Also check whether the new raw choices retain the original skill on the
63 reviewed job-term questions and 35 pairs of workplace excerpts. These
are previously examined cases, scored separately from both transfer sets.
