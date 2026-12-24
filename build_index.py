"""Pré-gera o índice vetorial persistido em data/faiss_index.

Rode após alterar o PDF ou os parâmetros de chunk/embedding:

    python build_index.py
"""

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from rag import (
    INDEX_DIR,
    PDF_PATH,
    build_vector_store,
    get_api_key,
    save_vector_store,
)


def main() -> None:
    api_key = get_api_key()
    if not api_key:
        raise RuntimeError(
            "Defina GEMINI_API_KEY (ou GOOGLE_API_KEY) no arquivo .env."
        )

    print(f"Indexando {PDF_PATH.name}...")
    vector_store = build_vector_store(api_key)
    save_vector_store(vector_store)
    print(f"Índice salvo em: {INDEX_DIR}")


if __name__ == "__main__":
    main()
