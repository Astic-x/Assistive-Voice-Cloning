"""FastAPI entrypoint. Run from the repo root:  uvicorn python_service.app:app --reload

Planned endpoints (document the final contract in docs/api.md before the Node side depends on it):
  POST /bank        audio in -> DSP -> profile out
  POST /synthesize  text + profile id (+ optional ?engine=) -> wav out
"""
from fastapi import FastAPI

from python_service import config
from python_service.cloning import available_engines

app = FastAPI(title="Assistive Voice Cloning")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/engines")
def engines():
    return {"available": available_engines(), "default": config.DEFAULT_ENGINE}
