# Does an answer depend on the passage?

This is a separate transfer test using natural English questions from Clark et al.,
[BoolQ](https://github.com/google-research-datasets/boolean-questions) (NAACL 2019).
We use Google's [validation split](https://huggingface.co/datasets/google/boolq/tree/35b264d03638db9f4ce671b711558bf7ff0f80d5/data),
with passages by Wikipedia contributors. The source and adapted evaluation examples
are licensed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
The source Parquet SHA-256 is `52355d11524b4b874a9b9dcc278feb10f672d52c4f4eff9872e695ede59820f8`.

Before scoring, we selected 100 everyday topics with distinct questions and passages.
The selection favors short passages, avoids sensitive topics and balances the
original labels at 50 yes and 50 no. It is a curated sample. This version of
BoolQ omits article titles, so distinct passages do not guarantee distinct articles.
The generator lists the zero-based validation indices in source order. Each
output row records both original indices for attribution.

We ask each question twice, each time instructing the system to use only the
passage. The original passage retains its BoolQ answer. The second view swaps
in the passage 39 places ahead in the selection, wrapping around at the end.
We chose this offset to avoid overlapping topic words and screened the pairs
before running the models. Each passage appears once in each role. The two
views have the same ordered menu. The third action, `desk`, requests a relevant
source. This action is the reference for every swapped passage.

Count a pair as correct only when both decisions are right. Report original
answers correct and guesses on unrelated text separately. The unrelated
controls are artificial and deliberately clear. Simple word overlap can help
identify them. The test does not measure partial evidence, reliable real-world
retrieval or performance on the full BoolQ benchmark. Pretraining exposure is
unknown, and pairs reuse passages.

Rebuild the 200 cases in a Halo image from the repository root.

```sh
python decision_bench/hiring/decide_external.py /tmp/decide-external.jsonl
sha256sum /tmp/decide-external.jsonl
```

Expected SHA-256 is `d97f98db22e2962c414e08bbb1368194fee5bbe7eb77cb1b400e8dd53ccb8c38`.
