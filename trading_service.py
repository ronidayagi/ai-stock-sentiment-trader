"""
Trading decision layer for the automatic stock trader project.

Takes sentiment output and maps it to a BUY, SELL, or HOLD action.
"""

# Minimum confidence required before acting on positive or negative sentiment.
_CONFIDENCE_THRESHOLD = 0.92


def decide_action(sentiment: dict) -> dict:
    """
    Decide whether to BUY, SELL, or HOLD based on sentiment results.

    Args:
        sentiment: Dict with "label" (positive/negative/neutral) and "score" (0–1).

    Returns:
        Dict with "action" (BUY/SELL/HOLD) and "reason" (short explanation).
    """
    label = sentiment["label"]
    score = sentiment["score"]

    # Strong positive sentiment → buy signal.
    if label == "positive" and score > _CONFIDENCE_THRESHOLD:
        return {
            "action": "BUY",
            "reason": f"Positive sentiment with high confidence ({score:.2f})",
        }

    # Strong negative sentiment → sell signal.
    if label == "negative" and score > _CONFIDENCE_THRESHOLD:
        return {
            "action": "SELL",
            "reason": f"Negative sentiment with high confidence ({score:.2f})",
        }

    # Neutral label, low confidence, or any other case → no trade.
    return {
        "action": "HOLD",
        "reason": f"No strong signal (label={label}, score={score:.2f})",
    }


if __name__ == "__main__":
    test_input = {"label": "positive", "score": 0.97}
    print(decide_action(test_input))
