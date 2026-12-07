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
