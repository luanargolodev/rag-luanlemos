"""API HTTP do assistente RAG para deploy na Vercel (FastAPI / ASGI).

Endpoints:
    GET  /api/health  -> status do serviço
    POST /api/chat    -> {"question": "...", "user_name": "..."} -> {"answer": "..."}
"""

import os
import sys
import threading
import time
import traceback
from collections import defaultdict, deque
from pathlib import Path
from typing import Deque

# Garante que a raiz do projeto esteja no sys.path (import de rag.py).
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from langchain_core.runnables import Runnable  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from rag import (  # noqa: E402
    MAX_NAME_LENGTH,
    MAX_QUESTION_LENGTH,
    answer_question,
    create_chain,
    get_api_key,
    load_or_build_vector_store,
    sanitize_question,
    sanitize_user_name,
)

# ----------------------------- Configuração -----------------------------

DEFAULT_ALLOWED_ORIGINS = (
    "https://luanlemos.dev",
    "https://www.luanlemos.dev",
    "http://localhost:3000",
    "http://localhost:8501",
)


def _allowed_origins() -> list[str]:
    raw = os.getenv("ALLOWED_ORIGINS", "")
    if raw.strip():
        return [origin.strip() for origin in raw.split(",") if origin.strip()]
    return list(DEFAULT_ALLOWED_ORIGINS)


RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "10"))
RATE_LIMIT_WINDOW_SECONDS = 60


class ChatRequest(BaseModel):
    question: str
    user_name: str = "Visitante"


class ChatResponse(BaseModel):
    answer: str


# ----------------------------- Rate limit -------------------------------


class RateLimiter:
    """Rate limit em memória por IP (melhor esforço por instância aquecida)."""

    def __init__(self, limit: int, window_seconds: int) -> None:
        self.limit = max(1, limit)
        self.window = window_seconds
        self._hits: dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, int]:
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            cutoff = now - self.window
            while hits and hits[0] <= cutoff:
                hits.popleft()
            if len(hits) >= self.limit:
                retry_after = max(1, int(hits[0] + self.window - now) + 1)
                return False, retry_after
            hits.append(now)

            # Limpeza ocasional para não acumular IPs indefinidamente.
            if len(self._hits) > 5000:
                stale = [ip for ip, h in self._hits.items() if not h or h[-1] <= cutoff]
                for ip in stale:
                    self._hits.pop(ip, None)
            return True, 0


rate_limiter = RateLimiter(RATE_LIMIT_PER_MINUTE, RATE_LIMIT_WINDOW_SECONDS)


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    real_ip = request.headers.get("x-real-ip", "")
    if real_ip:
        return real_ip.strip()
    return request.client.host if request.client else "desconhecido"


# ----------------------------- Cadeia RAG -------------------------------

_chain: Runnable | None = None
_chain_lock = threading.Lock()


def get_chain() -> Runnable:
    """Carrega o índice e cria a cadeia uma vez por instância (warm start)."""
    global _chain
    if _chain is None:
        with _chain_lock:
            if _chain is None:
                api_key = get_api_key()
                if not api_key:
                    raise RuntimeError(
                        "GEMINI_API_KEY (ou GOOGLE_API_KEY) não configurada."
                    )
                vector_store = load_or_build_vector_store(api_key)
                _chain = create_chain(vector_store, api_key)
    return _chain


# ----------------------------- Aplicação --------------------------------

app = FastAPI(
    title="Alfred RAG API",
    description="Assistente do portfólio de Luan Lemos (RAG).",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


@app.get("/")
def root() -> dict[str, object]:
    return {
        "service": "Alfred RAG API",
        "endpoints": {
            "health": "GET /api/health",
            "chat": "POST /api/chat",
        },
    }


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    allowed, retry_after = rate_limiter.allow(client_ip(request))
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Muitas perguntas em pouco tempo. Tente novamente em instantes.",
            headers={"Retry-After": str(retry_after)},
        )

    if not payload.question or not payload.question.strip():
        raise HTTPException(status_code=400, detail="Envie uma pergunta.")

    if len(payload.question) > MAX_QUESTION_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"A pergunta deve ter no máximo {MAX_QUESTION_LENGTH} caracteres.",
        )

    if len(payload.user_name) > MAX_NAME_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"O nome deve ter no máximo {MAX_NAME_LENGTH} caracteres.",
        )

    question = sanitize_question(payload.question)
    if not question:
        raise HTTPException(status_code=400, detail="Pergunta inválida.")

    user_name = sanitize_user_name(payload.user_name) or "Visitante"

    if not get_api_key():
        raise HTTPException(
            status_code=500,
            detail="Serviço não configurado.",
        )

    try:
        chain = get_chain()
        answer = answer_question(chain, question, user_name)
    except HTTPException:
        raise
    except Exception:
        traceback.print_exc()
        raise HTTPException(
            status_code=502,
            detail="Não foi possível gerar a resposta agora. Tente novamente em instantes.",
        ) from None

    return ChatResponse(answer=answer)
