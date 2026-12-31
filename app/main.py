"""API that sorts customer-support messages into six categories."""
import html
import os
import re
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, StringConstraints

MODEL_PATH = os.getenv("MODEL_PATH", "model")
REVIEW_THRESHOLD = float(os.getenv("REVIEW_THRESHOLD", "0.6"))

Message = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class PredictRequest(BaseModel):
    text: Message = Field(examples=["My parcel was due Monday and still has not arrived."])


class BatchRequest(BaseModel):
    texts: list[Message] = Field(min_length=1, max_length=64)


class Prediction(BaseModel):
    category: str
    confidence: float
    needs_review: bool = Field(description="True when confidence is low, so a person should check it")


def clean(text: str) -> str:
    """Clean a message the same way as the training data."""
    text = html.unescape(re.sub(r"https?://\S+|@\w+", "", text))
    return re.sub(r"\s+", " ", text).strip()


class Classifier:
    """Loads the fine-tuned DistilBERT once and reuses it for every request."""

    def __init__(self, path: str):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()

    def predict(self, texts: list[str]) -> list[tuple[str, float]]:
        batch = self.tokenizer(texts, truncation=True, max_length=128, padding=True, return_tensors="pt")
        with self.torch.inference_mode():
            scores = self.model(**batch).logits.softmax(-1)
        top = scores.max(-1)
        return [(self.model.config.id2label[i], p) for p, i in zip(top.values.tolist(), top.indices.tolist())]


def create_app(classifier=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.classifier = classifier or Classifier(MODEL_PATH)
        yield

    app = FastAPI(title="Support Message Classifier", version="1.0.0", lifespan=lifespan)

    def classify(request: Request, texts: list[str]) -> list[Prediction]:
        cleaned = [clean(t) for t in texts]
        if not all(cleaned):
            raise HTTPException(422, "A message has no text left after removing links and usernames.")
        return [
            Prediction(category=c, confidence=round(p, 4), needs_review=p < REVIEW_THRESHOLD)
            for c, p in request.app.state.classifier.predict(cleaned)
        ]

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/predict")
    def predict(body: PredictRequest, request: Request) -> Prediction:
        return classify(request, [body.text])[0]

    @app.post("/predict/batch")
    def predict_batch(body: BatchRequest, request: Request) -> list[Prediction]:
        return classify(request, body.texts)

    return app


app = create_app()
