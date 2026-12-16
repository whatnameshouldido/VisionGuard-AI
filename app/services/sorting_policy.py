from enum import StrEnum


class SortingDecision(StrEnum):
    PASS_CANDIDATE = "PASS_CANDIDATE"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    REJECT_CANDIDATE = "REJECT_CANDIDATE"


SORTING_POLICY_VERSION = "v1"
PASS_THRESHOLD = 0.95
REJECT_THRESHOLD = 0.90


def decide_sorting(label: str, confidence: float) -> SortingDecision:
    if label == "FreshApple" and confidence >= PASS_THRESHOLD:
        return SortingDecision.PASS_CANDIDATE
    if label == "RottenApple" and confidence >= REJECT_THRESHOLD:
        return SortingDecision.REJECT_CANDIDATE
    return SortingDecision.REVIEW_REQUIRED
