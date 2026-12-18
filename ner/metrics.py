"""Document-level span metrics, matching the thesis system's evaluator pairing rules."""


def match_counts(predictions: list[dict], references: list[dict], partial=False):
    pairs = []
    for i, prediction in enumerate(predictions):
        for j, reference in enumerate(references):
            exact = (prediction["start"], prediction["end"]) == (
                reference["start"],
                reference["end"],
            )
            overlap = min(prediction["end"], reference["end"]) - max(
                prediction["start"], reference["start"]
            )
            if exact or (partial and overlap > 0):
                pairs.append(
                    (not exact, -overlap, prediction["start"], reference["start"], i, j)
                )
    used_predictions, used_references = set(), set()
    for _, _, _, _, i, j in sorted(pairs):
        if i not in used_predictions and j not in used_references:
            used_predictions.add(i)
            used_references.add(j)
    return (
        len(used_predictions),
        len(predictions) - len(used_predictions),
        len(references) - len(used_references),
    )


def span_metrics(documents, predictions):
    if len(documents) != len(predictions):
        raise ValueError("Every reference document needs a prediction result")
    result = {}
    for name, partial in (("exact", False), ("partial", True)):
        tp = fp = fn = 0
        for document, predicted in zip(documents, predictions):
            matched, extra, missed = match_counts(
                predicted, document.references(), partial
            )
            tp += matched
            fp += extra
            fn += missed
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        result[name] = {
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "precision": precision,
            "recall": recall,
            "f1": (
                2 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0
            ),
        }
    return result
