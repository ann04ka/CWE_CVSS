"""Run a local CVSS v3.1 inference API."""

import argparse
from contextlib import asynccontextmanager
from pathlib import Path
from threading import BoundedSemaphore, Lock
from time import perf_counter

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StrictStr, field_validator

from src.inference import CvssPredictor


class DescriptionRequest(BaseModel):
    description: StrictStr = Field(min_length=1, max_length=8_000)

    @field_validator("description")
    @classmethod
    def reject_blank(cls, value):
        if not value.strip():
            raise ValueError("description is blank")
        return value


class Prediction(BaseModel):
    model: str
    model_version: str
    vector: str
    metrics: dict[str, str]
    confidence: dict[str, float]
    base_score: float
    severity: str


def create_app(model: str, models_dir: Path, tokenizer_dir: Path | None):
    @asynccontextmanager
    async def lifespan(app):
        started = perf_counter()
        app.state.predictor = CvssPredictor(model, models_dir, tokenizer_dir)
        app.state.load_seconds = round(perf_counter() - started, 3)
        yield

    app = FastAPI(title="CVSS v3.1 inference", lifespan=lifespan)
    # One CPU prediction at a time, with up to three requests waiting.
    admitted = BoundedSemaphore(4)
    active = Lock()

    @app.exception_handler(RequestValidationError)
    async def invalid_input(request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content={
                "detail": "Provide a non-blank description string of at most 8000 characters."
            },
        )

    @app.get("/healthz")
    async def health():
        predictor = app.state.predictor
        return {
            "status": "ready",
            "model": predictor.model,
            "model_version": predictor.version,
            "load_seconds": app.state.load_seconds,
        }

    @app.post("/v1/predict", response_model=Prediction)
    def predict(body: DescriptionRequest):
        if not admitted.acquire(blocking=False):
            raise HTTPException(429, "Inference queue is full", headers={"Retry-After": "1"})
        try:
            with active:
                return app.state.predictor.predict(body.description)
        finally:
            admitted.release()

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="B2", choices=["B1", "B2"])
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for PyTorch")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.model == "B2":
        if args.tokenizer_dir is None:
            parser.error("--tokenizer-dir is required for B2")
        import torch

        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)

    uvicorn.run(
        create_app(args.model, args.models_dir, args.tokenizer_dir),
        host=args.host,
        port=args.port,
        access_log=False,
        timeout_graceful_shutdown=10,
    )


if __name__ == "__main__":
    main()
