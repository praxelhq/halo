"""Reweight the employer-clarification action without changing the model's recorded probabilities."""

BENEFIT_MULTIPLIER = 64
MENU = {
    "yes": "Answer yes, supported by the posting.",
    "no": "Answer no, supported by the posting.",
    "employer": "Ask the employer to clarify the missing job term.",
    "applicant": "Ask the applicant for more personal background.",
}


def employer_scores(probabilities, multiplier):
    scores = probabilities.copy()
    scores["employer"] *= multiplier
    return scores


def action(prediction, multiplier):
    if multiplier == 1:
        return prediction["choice"]
    scores = employer_scores(prediction["probs"], multiplier)
    return max(scores, key=scores.get)
