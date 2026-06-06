# 📈 AI Stock Sentiment Trading System

## 🧠 What is this project?

A simple backend AI system that analyzes financial news and decides whether to BUY, SELL, or HOLD a stock.

It uses a transformer model (FinBERT) to understand sentiment in text.

---

## ⚙️ How it works

Text → FinBERT (sentiment analysis) → Trading rules → API response

---

## 🧠 Model

- FinBERT (ProsusAI/finbert)
- Outputs: positive / negative / neutral
- Includes confidence score

---

## 🏗️ System parts

- **sentiment_service.py** → runs the AI model
- **trading_service.py** → decides BUY / SELL / HOLD
- **app.py (FastAPI)** → API layer

---

## 📡 API

### POST /analyze

Request:
```json
{
  "text": "The company reported strong earnings"
}

Response:

{
  "sentiment": "positive",
  "confidence": 0.97,
  "action": "BUY",
  "reason": "High positive sentiment"
}
▶️ Run the project
pip install transformers torch fastapi uvicorn
uvicorn app:app --reload

Open:
http://127.0.0.1:8000/docs

📌 Rules
positive + confidence > 0.92 → BUY
negative + confidence > 0.92 → SELL
otherwise → HOLD