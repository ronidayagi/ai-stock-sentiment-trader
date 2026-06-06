"""
Reusable FinBERT sentiment service for the automatic stock trader project.

FinBERT (ProsusAI/finbert) is a language model trained on financial text.
It classifies a sentence as positive, negative, or neutral.
"""

from transformers import pipeline

# Load the model once when this module is first imported.
_classifier = pipeline("sentiment-analysis", model="ProsusAI/finbert")


def predict_sentiment(text: str) -> dict:
    """
    Run FinBERT on a single text and return the top sentiment prediction.

    Returns a dict with:
      - label: "positive", "negative", or "neutral"
      - score: confidence between 0 and 1
    """
    result = _classifier(text)[0]
    return {"label": result["label"], "score": result["score"]}


if __name__ == "__main__":
    print(predict_sentiment("The company reported record earnings"))
