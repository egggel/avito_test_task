"""Exact price matching and macro-F1."""

VERTICALS = ("Goods", "Transport", "Realty", "Services")


def score_predictions(rows, predictions):
    totals = {vertical: {"predicted": 0, "target": 0, "correct": 0} for vertical in VERTICALS}
    matches = 0
    for row, guess in zip(rows, predictions, strict=True):
        target = row["target"]
        matches += guess == target
        counts = totals[row["vertical"]]
        counts["predicted"] += guess != "NONE"
        counts["target"] += target != "NONE"
        counts["correct"] += guess == target and target != "NONE"

    f1 = {
        vertical: 2 * counts["correct"] / (counts["predicted"] + counts["target"])
        if counts["predicted"] + counts["target"] else 0.0
        for vertical, counts in totals.items()
    }
    target_prices = sum(counts["target"] for counts in totals.values())
    correct_prices = sum(counts["correct"] for counts in totals.values())
    return {
        "dialogues": len(rows),
        "exact_match": matches / len(rows),
        "exact_match_on_prices": correct_prices / target_prices if target_prices else None,
        "macro_f1": sum(f1.values()) / len(f1),
        "f1_by_vertical": f1,
        "counts_by_vertical": totals,
    }


def print_metrics(metrics):
    print(f"Exact match: {metrics['exact_match']:.2%}")
    if metrics["exact_match_on_prices"] is not None:
        print(f"Exact match on prices: {metrics['exact_match_on_prices']:.2%}")
    print(f"macro-F1: {metrics['macro_f1']:.2%}")
    for vertical, f1 in metrics["f1_by_vertical"].items():
        print(f"  {vertical} F1: {f1:.2%}")
