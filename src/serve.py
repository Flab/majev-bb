"""Expose a trained Predictor over Ollama's /api/chat contract.

Any Ollama-compatible client can point its `host` at this server and treat
it as an ordinary chat model — this module has no knowledge of any specific
caller and only speaks the minimal contract:
POST /api/chat with {"model", "messages"} in, a chat-completion-shaped
response out, non-streaming.

    python -m src.serve --model-dir models/emails --port 8420
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from datetime import datetime, timezone

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

sys.path.insert(0, ".")
from src.predict import Predictor

app = FastAPI()
_predictor: Predictor | None = None
_model_dir: str | None = None
_lock = threading.Lock()


class ChatMessage(BaseModel):
    role: str
    content: str = ""


class ChatRequest(BaseModel):
    model: str = ""
    messages: list[ChatMessage] = []


def _last_user_content(messages: list[ChatMessage]) -> str:
    for message in reversed(messages):
        if message.role == "user":
            return message.content
    raise HTTPException(status_code=400, detail="no message with role 'user' found")


@app.get("/health")
def health():
    return {
        "model_dir": _model_dir,
        "questions": [q.name for q in _predictor.specs],
        "device": str(_predictor.device),
        "dtype": _predictor.dtype,
    }


@app.post("/api/chat")
def chat(payload: ChatRequest):
    text = _last_user_content(payload.messages)
    with _lock:
        result = _predictor.predict([text])[0]
    return {
        "model": payload.model,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "message": {
            "role": "assistant",
            "content": json.dumps(result, ensure_ascii=False),
        },
        "done": True,
        # Real Ollama always sends these as integers; some clients (e.g. the
        # official `ollama` Python package) type them as int | None = None
        # and crash their own stats accounting if the key is simply absent.
        "prompt_eval_count": len(_predictor.tokenizer.encode(text)),
        "eval_count": 0,  # no autoregressive generation happens here
    }


def main():
    global _predictor, _model_dir
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--port", type=int, default=8420)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default=None, help="default: bfloat16 on GPU, float32 on CPU")
    args = parser.parse_args()

    _model_dir = args.model_dir
    _predictor = Predictor.load(args.model_dir, device=args.device, dtype=args.dtype)
    print(
        f"Loaded {args.model_dir} on {_predictor.device} ({_predictor.dtype}); "
        f"questions: {[q.name for q in _predictor.specs]}"
    )
    print(f"Listening on http://{args.host}:{args.port}  (POST /api/chat, GET /health)")

    uvicorn.run(app, host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
