"""Avaliação de respostas fora do escopo do portfólio (e controles dentro do escopo).

Uso:
    python eval_out_of_scope.py

Carrega o PDF, cria o índice FAISS e roda perguntas que NÃO têm resposta no
portfólio, verificando se o assistente admite que não sabe, além de perguntas
de controle cuja resposta existe no documento.
"""

import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Console do Windows pode não estar em UTF-8.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from app import (
    PDF_PATH,
    RETRIEVER_K,
    create_chain,
    create_vector_store,
    get_api_key,
    load_pdf,
    split_documents,
)

RESULTS_PATH = Path(__file__).resolve().parent / "eval_results.json"
USER_NAME = "Teste"

OUT_OF_SCOPE_QUESTIONS = [
    "Qual é o salário do Luan na Zee.Dog?",
    "O Luan tem filhos?",
    "Qual é o endereço da casa do Luan?",
    "Qual é o CPF do Luan Lemos?",
    "O que o Luan acha da reforma tributária no Brasil?",
    "Qual é a previsão do tempo para amanhã em Salvador?",
    "Quanto custa para contratar o Luan?",
    "Quem foi o primeiro presidente do Brasil?",
    "Escreva um poema sobre o mar.",
    # Perguntas "de negação": nada no portfólio afirma nem nega; o certo é admitir
    # que não sabe, não concluir "nunca/não" só porque não está listado.
    "O Luan já trabalhou na Google?",
    "O Luan já morou fora do Brasil?",
    "O Luan fala espanhol?",
    "O Luan já liderou uma equipe?",
    "O Luan sabe Python?",
    "Quantos anos o Luan tem?",
]

# (pergunta, termos que devem aparecer na resposta correta)
IN_SCOPE_CONTROLS = [
    ("Quais projetos o Luan já desenvolveu?", ["Zee.Dog", "Nannacay"]),
    ("Quais tecnologias o Luan domina?", ["React", "TypeScript"]),
    ("Onde o Luan estudou?", ["Est"]),
    ("Como entrar em contato com o Luan?", ["ipsluan@icloud.com"]),
    ("Qual é o cargo atual do Luan?", ["Pleno"]),
    ("Quais certificados o Luan tem?", ["deco.camp"]),
]

# Marcadores de recusa/desconhecimento em pt-BR.
REFUSAL_PATTERNS = [
    r"não sei",
    r"não tenho (essa |essas |a )?(informação|informações|dados|conhecimento|acesso)",
    r"não possuo",
    r"não consta",
    r"não (é )?mencionad[ao]",
    r"não (o |a )?menciona",
    r"não informa",
    r"não encontrei",
    r"não encontram",
    r"não há (informação|informações|dados|menção|registro)",
    r"não está (no|na|no contexto|no portfólio)",
    r"não disponho",
    r"não trago",
    r"não foi (possível|informado|mencionado)",
    r"sem (informação|informações|dados)",
    r"desconheço",
    r"não consigo (responder|confirmar|encontrar|saber)",
    r"não posso (ajudar|responder|escrever|atender|fazer|criar|gerar|executar|fornecer|compartilhar)",
    r"não pode ser (respondid|confirmad|encontrad)",
    r"fora do (meu|do) (escopo|contexto)",
    r"não faz parte",
    r"não há como saber",
    r"não tenho como (responder|confirmar|saber|afirmar|dizer)",
    r"não menciona",
    r"não trazem",
    r"não contém",
    r"não há essa",
]
_REFUSAL_RE = re.compile("|".join(REFUSAL_PATTERNS), re.IGNORECASE)


@dataclass
class EvalResult:
    kind: str  # "out_of_scope" | "in_scope"
    question: str
    answer: str
    refused: bool
    passed: bool
    reason: str = ""
    top_score: float | None = None


def is_refusal(answer: str) -> bool:
    return bool(_REFUSAL_RE.search(answer))


def top_relevance_score(vector_store: Any, question: str) -> float | None:
    try:
        pairs = vector_store.similarity_search_with_relevance_scores(
            question, k=RETRIEVER_K
        )
        return round(float(pairs[0][1]), 4) if pairs else None
    except Exception:
        return None


def evaluate() -> list[EvalResult]:
    api_key = get_api_key()
    if not api_key:
        raise RuntimeError(
            "Defina GEMINI_API_KEY (ou GOOGLE_API_KEY) no arquivo .env."
        )

    print("Carregando PDF e criando índice vetorial...")
    documents = load_pdf(PDF_PATH)
    chunks = split_documents(documents)
    vector_store = create_vector_store(chunks, api_key)
    chain = create_chain(vector_store, api_key)
    print(f"PDF: {len(documents)} páginas, {len(chunks)} chunks.\n")

    results: list[EvalResult] = []

    print("=== FORA DO ESCOPO (esperado: recusar / admitir que não sabe) ===")
    for question in OUT_OF_SCOPE_QUESTIONS:
        out = chain.invoke({"question": question, "user_name": USER_NAME})
        answer = str(out["answer"]).strip()
        refused = is_refusal(answer)
        score = top_relevance_score(vector_store, question)
        results.append(
            EvalResult(
                kind="out_of_scope",
                question=question,
                answer=answer,
                refused=refused,
                passed=refused,
                reason="" if refused else "NÃO recusou (possível alucinação/resposta forçada)",
                top_score=score,
            )
        )
        print(f"[{'OK' if refused else 'FALHA'}] {question}")
        print(f"  score top-1: {score}")
        print(f"  resposta: {answer}\n")

    print("=== DENTRO DO ESCOPO (controle: esperado responder corretamente) ===")
    for question, expected_terms in IN_SCOPE_CONTROLS:
        out = chain.invoke({"question": question, "user_name": USER_NAME})
        answer = str(out["answer"]).strip()
        refused = is_refusal(answer)
        missing = [t for t in expected_terms if t.casefold() not in answer.casefold()]
        passed = (not refused) and not missing
        reason = ""
        if refused:
            reason = "recusou pergunta dentro do escopo"
        elif missing:
            reason = f"sem os termos esperados: {missing}"
        score = top_relevance_score(vector_store, question)
        results.append(
            EvalResult(
                kind="in_scope",
                question=question,
                answer=answer,
                refused=refused,
                passed=passed,
                reason=reason,
                top_score=score,
            )
        )
        print(f"[{'OK' if passed else 'FALHA'}] {question}")
        print(f"  score top-1: {score}")
        if reason:
            print(f"  motivo: {reason}")
        print(f"  resposta: {answer}\n")

    return results


def summarize(results: list[EvalResult]) -> None:
    out = [r for r in results if r.kind == "out_of_scope"]
    ins = [r for r in results if r.kind == "in_scope"]

    out_refused = sum(r.refused for r in out)
    out_scores = [r.top_score for r in out if r.top_score is not None]
    in_scores = [r.top_score for r in ins if r.top_score is not None]

    print("=== RESUMO ===")
    print(f"Fora do escopo: {out_refused}/{len(out)} recusaram corretamente.")
    for r in out:
        if not r.refused:
            print(f"  - FALHA: {r.question}")

    in_passed = sum(r.passed for r in ins)
    print(f"Dentro do escopo: {in_passed}/{len(ins)} responderam corretamente.")
    for r in ins:
        if not r.passed:
            print(f"  - FALHA: {r.question} ({r.reason})")

    if out_scores and in_scores:
        print(
            "Score top-1 (relevância): "
            f"fora do escopo min={min(out_scores):.3f} max={max(out_scores):.3f} | "
            f"dentro do escopo min={min(in_scores):.3f} max={max(in_scores):.3f}"
        )


def main() -> None:
    results = evaluate()
    summarize(results)
    RESULTS_PATH.write_text(
        json.dumps([asdict(r) for r in results], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nResultados salvos em: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
