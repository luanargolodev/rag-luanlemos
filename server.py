"""Entrypoint ASGI para a Vercel.

A Vercel procura um `FastAPI` chamado `app` em `server.py` (ou `app.py`,
`main.py` etc.) na raiz do projeto. Este arquivo só reexporta a aplicação
definida em `api/index.py`, garantindo que o runtime encontre o entrypoint
sem depender de `pyproject.toml`.
"""

from api.index import app

__all__ = ["app"]
