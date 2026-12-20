"""Judge calibration against human labels (FR-EVAL-11, DEC-012)."""

from __future__ import annotations

from collections.abc import Sequence


def compare_with_human_labels(
    human_labels: Sequence[str], judged_faithful: Sequence[bool]
) -> dict[str, object]:
    """Compute raw agreement and confusion matrix.

    human_labels: 'faithful' | 'unfaithful' per sample.
    judged_faithful: judge verdict per sample (score >= 0.5 with >= 1 claim).
    """
    if len(human_labels) != len(judged_faithful):
        raise ValueError("human_labels and judged_faithful must have the same length")
    n = len(human_labels)
    if n == 0:
        return {"n": 0, "raw_agreement": None, "confusion": {}}
    tp = fp = tn = fn = 0
    agree = 0
    for human, judged in zip(human_labels, judged_faithful, strict=True):
        h = str(human).strip().lower() == "faithful"
        j = bool(judged)
        if h == j:
            agree += 1
        if h and j:
            tp += 1
        elif not h and j:
            fp += 1
        elif not h and not j:
            tn += 1
        else:
            fn += 1
    return {
        "n": n,
        "raw_agreement": round(agree / n, 4),
        "confusion": {
            "true_faithful_judged_faithful": tp,
            "true_unfaithful_judged_faithful": fp,
            "true_unfaithful_judged_unfaithful": tn,
            "true_faithful_judged_unfaithful": fn,
        },
    }
