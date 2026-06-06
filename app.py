"""
FastAPI layer for the automatic stock trader project.

Orchestrates sentiment analysis and trading decisions over HTTP.
ML and business logic live in separate service modules.
"""

from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel

from sentiment_service import predict_sentiment
from trading_service import decide_action

app = FastAPI(title="Stock Trader API")


# --- Request / response models ---


class AnalyzeRequest(BaseModel):
    text: str


class AnalyzeResponse(BaseModel):
    sentiment: str
    confidence: float
    action: Literal["BUY", "SELL", "HOLD"]
    reason: str


class StatusResponse(BaseModel):
    status: str


# --- Endpoints ---


@app.get("/", response_model=StatusResponse)
def root() -> StatusResponse:
    """Health check — confirms the API is up."""
    return StatusResponse(status="stock trader API running")


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(request: AnalyzeRequest) -> AnalyzeResponse:
    """
    Full pipeline: text → sentiment → trading decision → response.
    """
    # 1. Run FinBERT on the input text → { label, score }
    sentiment_result = predict_sentiment(request.text)

    # 2. Map sentiment to BUY / SELL / HOLD → { action, reason }
    decision = decide_action(sentiment_result)

    # 3. Combine into a single response for the client
    return AnalyzeResponse(
        sentiment=sentiment_result["label"],
        confidence=sentiment_result["score"],
        action=decision["action"],
        reason=decision["reason"],
    )
