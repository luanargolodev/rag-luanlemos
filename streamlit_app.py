"""
Assistente RAG (básico)
- Streamlit (interface)
- LangChain com LCEL (orquestração)
- FAISS (banco vetorial)
- Gemini (embeddings + LLM)

O núcleo RAG fica em `rag.py` e é compartilhado com a API (`api/index.py`).
"""

import streamlit as st
from langchain_core.runnables import Runnable

from rag import (
    MAX_NAME_LENGTH,
    MAX_QUESTION_LENGTH,
    PDF_PATH,
    RETRIEVER_K,
    SYSTEM_PROMPT,
    answer_question,
    create_chain,
    create_vector_store,
    ensure_name_in_answer,
    get_api_key,
    is_answer_safe,
    load_or_build_vector_store,
    load_pdf,
    sanitize_question,
    sanitize_user_name,
    split_documents,
)

# Reexportados para compatibilidade com scripts que importam de app.py.
__all__ = [
    "PDF_PATH",
    "RETRIEVER_K",
    "SYSTEM_PROMPT",
    "create_chain",
    "create_vector_store",
    "get_api_key",
    "load_pdf",
    "split_documents",
    "answer_question",
    "ensure_name_in_answer",
    "is_answer_safe",
]


# ----------------------------- Interface --------------------------------


@st.cache_resource(show_spinner="Preparando o índice vetorial...")
def get_chain() -> Runnable:
    """Carrega o índice persistido (ou indexa o PDF) e cria a cadeia uma vez."""
    api_key = get_api_key()
    if not api_key:
        raise RuntimeError(
            "Chave de API ausente. Defina GEMINI_API_KEY (ou GOOGLE_API_KEY) no arquivo .env."
        )

    vector_store = load_or_build_vector_store(api_key)
    return create_chain(vector_store, api_key)


def ask_user_name() -> str | None:
    """Pede o nome da pessoa antes de liberar o chat."""
    st.write("Antes de começar, me diga o seu nome:")
    with st.form("user_name_form"):
        name = st.text_input(
            "Seu nome",
            max_chars=MAX_NAME_LENGTH,
            placeholder="Digite seu nome",
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button(
            "Começar conversa",
            use_container_width=True,
        )

    if not submitted:
        return None

    cleaned_name = sanitize_user_name(name)
    if not cleaned_name:
        st.warning("Por favor, digite seu nome para continuar.")
        return None

    return cleaned_name


def main() -> None:
    st.set_page_config(
        page_title="Alfred - Assistente do Luan Lemos",
        page_icon="🤖",
    )
    st.title("Alfred - Assistente do Luan Lemos")

    if not get_api_key():
        st.error(
            "Chave de API não encontrada. Defina `GEMINI_API_KEY` (ou `GOOGLE_API_KEY`) no arquivo `.env`."
        )
        st.stop()

    if not st.session_state.get("user_name"):
        user_name = ask_user_name()
        if not user_name:
            st.stop()
        st.session_state["user_name"] = user_name
        st.rerun()

    user_name = st.session_state["user_name"]

    try:
        chain = get_chain()
    except Exception as exc:
        st.error(f"Não foi possível preparar o assistente: {exc}")
        st.stop()

    with st.sidebar:
        st.subheader("Sobre")
        st.caption(f"Conversando como {user_name}.")
        st.caption("As respostas são baseadas apenas no portfólio de Luan Lemos.")
        if st.button("Limpar conversa", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()
        if st.button("Trocar nome", use_container_width=True):
            st.session_state.pop("user_name", None)
            st.session_state["messages"] = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    if not st.session_state["messages"]:
        st.write(f"Olá, {user_name}! Pergunte o que quiser sobre o Luan Lemos.")

    question = st.chat_input(
        "Pergunte sobre algo...",
        max_chars=MAX_QUESTION_LENGTH,
    )
    if not question:
        return

    cleaned_question = sanitize_question(question)
    if not cleaned_question:
        st.warning("Pergunta inválida. Tente novamente.")
        return

    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Digitando..."):
            try:
                answer = answer_question(chain, cleaned_question, user_name)
            except Exception as exc:
                st.error(f"Erro ao gerar a resposta: {exc}")
                return

        st.write(answer)

    st.session_state["messages"].append(
        {"role": "assistant", "content": answer}
    )


if __name__ == "__main__":
    main()
