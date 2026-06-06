"""
Step 1: FinBERT sentiment analysis (learning exercise).

Loads the ProsusAI/finbert model and runs inference on example financial sentences.
"""

from transformers import pipeline

# Example financial sentences to analyze
EXAMPLE_SENTENCES = [
    "The company reported record quarterly earnings and raised its full-year guidance.",
    "Shares plunged after the CEO resigned amid an accounting investigation.",
    "The board approved a dividend unchanged from the prior quarter.",
]


def main():
    # Step 1: Create a sentiment-analysis pipeline backed by FinBERT.
    # The pipeline handles tokenization, model inference, and label mapping for us.
    print("Loading FinBERT model (this may take a moment on first run)...")
    classifier = pipeline("sentiment-analysis", model="ProsusAI/finbert")

    # Step 2: Run inference on each example sentence and print the results.
    print("\n--- FinBERT Sentiment Results ---\n")
    for sentence in EXAMPLE_SENTENCES:
        # pipeline returns a list with one dict: {"label": "...", "score": ...}
        result = classifier(sentence)[0]

        label = result["label"]
        confidence = result["score"]

        print(f"Text: {sentence}")
        print(f"Sentiment: {label}")
        print(f"Confidence: {confidence:.4f}")
        print()


if __name__ == "__main__":
    main()
