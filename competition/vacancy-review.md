# Review one employment criterion

Complete one copy of the blinded CSV independently for each reviewer. Each row concerns a single specified condition in an official vacancy advertisement. The candidate history is fictional. Read the linked source passage independently and record the page or passage supporting the rule.

1. Read the starting state and the question. Before consulting the follow-up responses, choose the first action that would resolve the question in the fewest requests. Enter the exact key from the actions column in `preferred_first_action`.
2. Enter equally valid first-action keys, separated by commas, in `acceptable_alternatives`. Leave the field empty when there are none.
3. Read the follow-up responses. Enter `yes` or `no` in `final_answer_after_observations` for the stated criterion. If the notice leaves the answer unresolved, enter `unresolved` and explain why in notes.
4. Cite the evidence in `evidence_page_or_passage`. Use notes for exceptions, ambiguous wording, or distinct sections that affect the interpretation.
5. Return the completed CSV to the study owner. Keep each reviewer’s annotations private until both have finished.

Generate a fresh form with `python decision_bench/hiring/episodes.py review.csv`. Compare complete reviews with `python decision_bench/hiring/adjudicate.py reviewer-a.csv reviewer-b.csv disagreements.json`. Resolve disagreement with the source and retain the final rationale. Set aside cases that neither reviewer can resolve. Freeze the agreed labels before running any model on these cases.

For the online packet, each reviewer works in a separate document. Complete the entire **First decisions** tab before opening **Follow-up evidence**. The organizer can export both tabs from each file as CSV and run the following command. Rows are matched by case ID even if a reviewer sorted a tab.

```sh
python decision_bench/hiring/adjudicate.py a-first.csv b-first.csv disagreements.json \
    --followup-a a-evidence.csv --followup-b b-evidence.csv
```

The comparison preserves each agreed answer and both source citations. It checks the text, actions and follow-up evidence against the case packet. For every case in `requires_adjudication`, record the final decision in a CSV with the columns `id,preferred_first_action,acceptable_alternatives,final_answer_after_observations,evidence_page_or_passage,notes`. Record the reason in `notes`. Use `unresolved` for an exclusion. Rerun the comparison with `--resolutions resolutions.csv` and save the resulting JSON as `frozen.json`. If the reviewers agreed on every case, their comparison output is already the frozen reference. Keep the original exports and resolution notes private. Record the SHA-256 of the final reference before inference.

Run all models against this reference. The public posting excerpts and fictional applicant evidence form the model inputs. The reviewer fields stay outside the prompts.

```sh
python decision_bench/hiring/play.py notices runs/notices/hosted --review-labels frozen.json
python decision_bench/hiring/play.py notices runs/notices/muse --review-labels frozen.json --checkpoint /path/to/base
python decision_bench/hiring/play.py notices runs/notices/muse --review-labels frozen.json --checkpoint /path/to/base --adapter /path/to/adapter
python decision_bench/hiring/native.py /path/to/metaencoder . runs/notices/native --episodes-only notices --review-labels frozen.json
python decision_bench/hiring/score.py runs/notices/muse/trained.jsonl --episodes notices --review-labels frozen.json
```

Report how many of the original cases were excluded, how many eligible cases returned a trace, and four counts on that same denominator. These are exact preferred first actions, acceptable first actions including alternatives, correct final answers, and cases satisfying both acceptable-first and correct-final criteria. A provider failure stays in the denominator and can be retried. All receipts identify the frozen reference by its SHA-256. A final answer that matches the reviewers measures answer agreement. The reviewers did not label the sufficiency of every possible intermediate sequence.

For this prospective comparison, the primary outcome is the count satisfying both criteria. Compare the previously designated seed-1701 Muse adapter with its pinned untrained base. Use the same three-action limit and case-specific action order for Muse, native MetaEncoder, TypeSafe Jev, Gemini Decision, OpenAI Decisions and Perplexity Decider. Use the original unadjusted probabilities with these six-action menus and retain every comparator result. Treat the three scenarios from each vacancy as related observations.
