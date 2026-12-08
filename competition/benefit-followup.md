# Private follow-up on partial evidence

The NYC study exposed a failure when one preference was settled and another could still change the answer. Its scores and the original Praxy study are first-version results. The follow-up asks whether a size-matched curriculum can teach the logical distinction between missing information that matters and missing information that cannot affect an answer.

Keep the same 1,792 ShARC training cases, 30B base checkpoint, rank-16 adapter, one epoch, optimizer settings and seeds 1701, 1702 and 1703. Replace the 256 fictional scheduling examples with 256 fictional benefit-policy scenarios. Scenarios vary whether a rule requires both conditions or either condition, whether one, both or neither fact is visible, and whether the employee or the benefit office has the missing evidence. Training covers four fictional benefits. A separate development set covers two different benefits using different wording. All 128 development labels follow the stated rules. These are generated cases.

Compare the challenger with the previously selected adapter from each matching seed. Evaluate the 128 benefit cases and the existing 64 ShARC development questions. Advance the challenger for independent hiring evaluation only if its total correct benefit decisions exceed those of the earlier curriculum, its total ShARC development count falls by at most three across the three seeds, and benefit accuracy improves in at least two seeds. Keep seed 1701 designated in advance. The observed NYC and Praxy results cannot select this new model. The separately blinded recruiting study still requires independent labels.

The generated development file has SHA-256 `8c130ddaa6cb9c084aaad84f2e7775ebf8f8a91f50ccc7381f8ccb0f6843fabc`.

Both input curricula contain 2,048 examples. Halo holds out 2.5% internally. The trainer reports 1,996 optimization examples and 125 updates in each seed, separately from the 128 benefit and 64 ShARC development cases used to compare curricula.

For a qualifying challenger, evaluate the designated seed on the independent reviewed posting test. Also replay the original public ShARC, WANLI, recruiting fixture, Praxy and NYC evaluations as regression checks. These latter benchmarks were already observed for version one. The challenger receives no further tuning from these scores. Report the first adapter alongside it, including any lost capability.

## Training-order control

The first and second training files contain exactly 1,792 byte-identical shared examples, but only two of the 2,048 positions match. To isolate changes to the 256 occupational examples, fit the old curriculum again with every shared example in the exact same position as in the challenger. Fill the remaining 256 positions with the old curriculum's original occupational examples in their recorded order. Verify that the control file contains exactly the multiset of old training examples and differs from the challenger at exactly 256 positions. Its SHA-256 is `bd7b8dce3e2ed044dc3dbff7b803450ef85507bc41e2ab58957d7de32aefb70e`.

Use the same three seeds, training settings and development questions. Report paired differences on the 128 benefit decisions and 64 ShARC questions. This additional control tests the curriculum explanation. It does not change the earlier gate or select a different seed.

## Development results

| Training seed | Earlier curriculum / 128 | Benefit curriculum / 128 | Earlier ShARC / 64 | Benefit ShARC / 64 |
|---|---:|---:|---:|---:|
| 1701 | 102 | 124 | 52 | 53 |
| 1702 | 100 | 119 | 51 | 52 |
| 1703 | 107 | 123 | 53 | 54 |

The challenger met all three prespecified criteria. Its gains on the benefit development questions were 22, 19 and 16. It gained one correct ShARC development answer for each seed. The repeated seeds share the same development examples. We advanced the designated seed 1701 to the external posting study and the frozen regression checks.

One of the three position-matched control runs finished. At seed 1702 the control scored 103/128 on benefits and 54/64 on ShARC. At that same seed the benefit curriculum scored 119/128 and 52/64. Matching the training order therefore left a gain of 16 benefit decisions and a loss of two ShARC decisions in this run. The compute workspace interrupted the other two controls before they produced predictions. The evidence for a curriculum effect under matched ordering currently covers one seed.

## Transfer and regressions

| Evaluation | Base Muse | First adapter | Challenger |
|---|---:|---:|---:|
| External posting decisions / 63 | 35 | 37 | 37 |
| Unsupported yes/no on unspecified external terms / 31, lower is better | 24 | 22 | 22 |
| Balanced ShARC / 160 | 113 | 127 | 126 |
| Frozen ShARC / 320 | 196 | 241 | 250 |
| Jev recruiting fixture / 45 | 34 | 35 | 33 |
| WANLI / 90 | 66 | 64 | 65 |
| Supported final answer on Praxy / 36 | 30 | 27 | 30 |
| Supported final answer on NYC / 384 | 292 | 351 | 364 |
| Supported NYC answer when missing pay matters / 48 | 0 | 15 | 28 |

The challenger improved NYC supported accuracy by 3.39 percentage points over the first adapter. A paired bootstrap across 32 agencies gives a 95% interval of +1.33 to +5.59 points. Its 13 additional supported answers all came in the 48 cases where the applicant's minimum pay mattered. On the frozen ShARC questions, its nine-answer gain corresponds to +2.81 points, with a paired rule-grouped interval of 0.00 to +6.13. Its count matched Perplexity's 250/320 in the primary menu order.

On the official test of externally reviewed job terms, each adapter gave 22 unsupported answers across 31 unspecified terms. The challenger also lost two correct decisions on the recruiting fixture. [Complete per-seed and transfer counts](../decision_bench/results/hiring/benefit-study.json) · [External posting study](reviewed-postings.md)

## Reproduce

Train the designated challenger with `python decision_bench/hiring/retrain.py benefit /tmp/halo-benefit --seed 1701` in the Halo Blackwell image. Use `benefit-control` instead of `benefit` for the position-matched control. Both commands verify training and development files against published checksums before starting Halo.

For the team's Modal runner, use the same client and builder as the training runs. For example, `MODAL_IMAGE_BUILDER_VERSION=2025.06 uvx --from modal==1.7.0 modal run -m decision_bench.hiring.remote::benefit --seed 1701 --control-order` runs the control against the prepared data and model volume. The older Modal 1.2.6 client introduced a dependency conflict on startup when loading the trainer.

The challenger weights have SHA-256 `1655f03ec99b3b3182a4f1f5e0db44fc75fd9f8fd21488d0cca8f3f41e46caff`. Its weights and configuration are stored together under `variants/benefit-1701`. Pass the downloaded folder to `decision_bench/hiring/ask.py --adapter`. [Pinned comparison adapter](https://huggingface.co/praxelhq/halo-muse-hiring-decisions/tree/0d60a2f5ba3f9ceb4c916fbd54aa46c35a93553e/variants/benefit-1701) · [Pinned training inputs](https://huggingface.co/datasets/praxelhq/halo-hiring-evidence-data/tree/edb69ea8b88cb57fb310a65f5264e9b751e87fc2)
