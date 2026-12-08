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
