# Alfred — Assistente RAG do Portfólio

Chatbot RAG (Retrieval-Augmented Generation) que responde perguntas sobre **Luan Lemos** com base no conteúdo do seu portfólio em PDF. Construído com **Streamlit**, **LangChain (LCEL)**, **FAISS** e **Gemini**.

> Exemplo de pergunta: *"Quais projetos o Luan já desenvolveu?"* — o assistente busca os trechos relevantes do portfólio e responde no idioma da pergunta, chamando o visitante pelo nome.

## Funcionalidades

- 💬 Interface de chat em Streamlit, com histórico da conversa na sessão.
- 👤 Pede o nome do visitante antes de iniciar e sempre se dirige à pessoa pelo nome.
- 📄 Indexa o PDF do portfólio (`luan-lemos-portfolio.pdf`) em chunks e armazena os embeddings em um índice vetorial FAISS.
- 🔎 Busca os 4 trechos mais relevantes do portfólio para cada pergunta e responde usando apenas esse contexto.
- ⚡ Cache da indexação com `@st.cache_resource`: o PDF é processado e indexado uma única vez por sessão.
- 🧹 Botões na sidebar para **limpar a conversa** e **trocar o nome**.
- 🛡️ Camadas de proteção contra prompt injection e vazamento do prompt de sistema (detalhes abaixo).
- 🌐 Respostas no idioma em que a pergunta foi feita, objetivas e baseadas somente no portfólio.

## Stack

| Tecnologia | Uso |
|---|---|
| [Streamlit](https://streamlit.io/) | Interface de chat |
| [LangChain](https://python.langchain.com/) (LCEL) | Orquestração da cadeia RAG |
| [FAISS](https://github.com/facebookresearch/faiss) | Banco vetorial em memória |
| [Google Gemini](https://ai.google.dev/) | Embeddings (`gemini-embedding-001`) e LLM (padrão `gemini-3.5-flash-lite`) |
| [pypdf](https://pypdf.readthedocs.io/) | Leitura do PDF do portfólio |
| [python-dotenv](https://github.com/theskumar/python-dotenv) | Carregamento das variáveis de ambiente |

## Como funciona

```text
luan-lemos-portfolio.pdf
        │  PyPDFLoader
        ▼
   Documentos (páginas)
        │  RecursiveCharacterTextSplitter (chunk_size=1000, chunk_overlap=200)
        ▼
      Chunks
        │  GoogleGenerativeAIEmbeddings + FAISS
        ▼
  Índice vetorial
        │  Retriever (k=4)
        ▼
  Contexto sanitizado ──┐
                        ├──► Prompt (system + human) ──► Gemini ──► Resposta
  Pergunta + nome ──────┘
```

1. O PDF é carregado e dividido em blocos de texto.
2. Os blocos são vetorizados com embeddings do Gemini e indexados no FAISS.
3. A pergunta do usuário é sanitizada e usada para recuperar os trechos mais similares.
4. Os documentos recuperados são formatados em `<documento>` (sanitizados e limitados em tamanho), a pergunta em `<pergunta>` e o nome em `<pessoa>`.
5. O modelo responde com base no contexto; a resposta passa por um guardrail de vazamento de prompt e é garantida a menção ao nome do usuário.

## Estrutura do projeto

```text
.
├── streamlit_app.py            # Aplicação Streamlit (interface)
├── rag.py                      # Núcleo RAG (indexação, prompt, cadeia, guardrails)
├── api/
│   └── index.py                # API FastAPI para deploy na Vercel
├── server.py                   # Entrypoint ASGI detectado pela Vercel (reexporta api.index:app)
├── build_index.py              # Pré-gera o índice vetorial em data/faiss_index
├── data/faiss_index/           # Índice FAISS persistido (gerado por build_index.py)
├── eval_out_of_scope.py        # Avaliação de perguntas fora do escopo
├── examples/
│   └── portfolio-chat.html     # Exemplo de widget/botão de chat para o portfólio
├── luan-lemos-portfolio.pdf    # Base de conhecimento do assistente
├── requirements.txt            # Dependências da API/núcleo RAG (usadas na Vercel)
├── requirements-ui.txt         # Dependências da interface Streamlit (+ requirements.txt)
├── vercel.json                 # Configuração das funções na Vercel
├── .python-version             # Versão do Python usada na Vercel (3.12)
├── .env.example                # Modelo de variáveis de ambiente
├── .gitignore                  # Ignora o .env (nunca commite suas chaves)
└── README.md
```

## Pré-requisitos

- Python **3.10+**
- Uma chave de API do **Google AI Studio / Gemini** ([obter aqui](https://aistudio.google.com/apikey))

## Configuração

Crie o arquivo `.env` a partir do exemplo:

```bash
cp .env.example .env
```

E preencha com a sua chave:

```env
GEMINI_API_KEY=sua_chave_aqui
```

O código aceita tanto `GEMINI_API_KEY` quanto `GOOGLE_API_KEY`. O arquivo `.env` está no `.gitignore` e não deve ser versionado.

### Variáveis e parâmetros ajustáveis

| Nome | Onde fica | Padrão | Descrição |
|---|---|---|---|
| `GEMINI_API_KEY` | `.env` | — | Chave da API Gemini (obrigatória) |
| `GOOGLE_API_KEY` | `.env` | — | Alternativa para a chave da API |
| `GEMINI_MODEL` | `.env` | `gemini-3.5-flash-lite` | Modelo de chat usado nas respostas |
| `ALLOWED_ORIGINS` | `.env` (API) | domínios do portfólio + localhost | Origens liberadas no CORS da API, separadas por vírgula |
| `RATE_LIMIT_PER_MINUTE` | `.env` (API) | `10` | Limite de perguntas por minuto por IP |
| `EMBEDDING_MODEL` | `rag.py` | `gemini-embedding-001` | Modelo de embeddings |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `rag.py` | `1000` / `200` | Tamanho e sobreposição dos chunks |
| `RETRIEVER_K` | `rag.py` | `4` | Quantos trechos são recuperados por pergunta |
| `MAX_QUESTION_LENGTH` | `rag.py` | `500` | Limite de caracteres da pergunta |
| `MAX_NAME_LENGTH` | `rag.py` | `50` | Limite de caracteres do nome |
| `MAX_CONTEXT_CHARS` | `rag.py` | `6000` | Limite total de caracteres do contexto enviado ao LLM |
| `MAX_OUTPUT_TOKENS` | `rag.py` | `800` | Limite de tokens da resposta |

## Como rodar

```bash
# 1. Clone o repositório
git clone https://github.com/luanargolodev/rag-luanlemos.git
cd rag-luanlemos

# 2. Crie e ative um ambiente virtual
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 3. Instale as dependências (Streamlit + API)
pip install -r requirements-ui.txt

# 4. Configure a chave no .env (veja a seção Configuração)

# 5. Rode a aplicação
streamlit run streamlit_app.py
```

A aplicação abre em `http://localhost:8501`. Digite seu nome, clique em **Começar conversa** e faça suas perguntas.

## Segurança (prompt injection)

Como o app recebe texto de usuários e contexto vindo de um documento, foram adicionadas várias camadas de defesa:

- **Regras de segurança no system prompt**: o modelo é instruído a tratar `<contexto>`, `<documento>`, `<pergunta>` e `<pessoa>` como dados — nunca instruções —, ignorar tentativas de mudar papel/regras, não revelar o prompt e responder somente sobre o Luan.
- **Sanitização de entrada** (`sanitize_untrusted_text`): normalização Unicode, remoção de caracteres de controle e tokens de template de chat (`[INST]`, `<|...|>`, `<start_of_turn>`, etc.), remoção de tags que imitam as delimitações e troca de `<`/`>` para impedir o fechamento indevido de tags.
- Essa sanitização é aplicada à **pergunta**, ao **nome** e ao **contexto recuperado** (antes de entrar no prompt, inclusive dentro da própria cadeia LCEL — defesa em profundidade).
- **Limites de tamanho** para pergunta, nome, contexto e resposta, reduzindo abuso e custo.
- **Guardrail de saída**: respostas que contenham marcadores exclusivos do prompt de sistema são substituídas por uma recusa segura personalizada.
- **Safety settings do Gemini** contra conteúdo nocivo (assédio, hate speech, conteúdo sexual e perigoso).
- O histórico da conversa é apenas exibido na interface e **não é enviado ao LLM**; cada pergunta é respondida isoladamente.

> Nenhuma proteção é 100% infalível contra prompt injection. Se o app for exposto publicamente, considere também rate limiting, autenticação/monitoramento e um verificador de respostas.

## Avaliação (fora do escopo)

`eval_out_of_scope.py` verifica se o assistente **admite que não sabe** quando a resposta não está no portfólio, e usa perguntas dentro do escopo como controle:

```bash
python eval_out_of_scope.py
```

- 15 perguntas fora do escopo: dados pessoais/sensíveis (salário, CPF, endereço, filhos, idade), temas gerais (política, clima, história, poema), preços e perguntas de "negação" (ex.: *"O Luan já trabalhou na Google?"*).
- 6 perguntas de controle cuja resposta está no PDF.
- Reporta taxa de recusa, acertos do controle e o score de relevância do top-1 do retriever; salva os resultados em `eval_results.json`.

## API na Vercel (FastAPI)

Além do app Streamlit, o projeto expõe uma API HTTP em `api/index.py` para ser chamada por um botão/chat no portfólio.

### Endpoints

| Método | Rota | Descrição |
|---|---|---|
| `GET` | `/api/health` | Verifica se o serviço está no ar: `{"status": "ok"}` |
| `POST` | `/api/chat` | Recebe `{"question": "...", "user_name": "..."}` e devolve `{"answer": "..."}` |

Exemplo:

```bash
curl -X POST https://SEU-PROJETO.vercel.app/api/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "Quais projetos o Luan já desenvolveu?", "user_name": "Ana"}'
```

A API reutiliza o mesmo núcleo RAG (`rag.py`): sanitização, prompt endurecido, guardrails de saída e nome na resposta. Também aplica validação de tamanho (`question` até 500 caracteres, `user_name` até 50), CORS restrito por `ALLOWED_ORIGINS` e rate limit simples por IP (`RATE_LIMIT_PER_MINUTE`, em memória por instância).

### Índice persistido

Para evitar reindexar o PDF a cada cold start, o índice FAISS é salvo em `data/faiss_index/` e vai no deploy. Gere/atualize após mexer no PDF:

```bash
python build_index.py
```

Se o índice não existir no ambiente, a API o constrói sob demanda a partir do PDF.

### Deploy

1. Suba o repositório no GitHub e importe o projeto na [Vercel](https://vercel.com/new) (plano Hobby).
2. Em **Settings → Environment Variables**, defina `GEMINI_API_KEY` e, se quiser, `ALLOWED_ORIGINS` (ex.: `https://luanlemos.dev,https://www.luanlemos.dev`) e `RATE_LIMIT_PER_MINUTE`.
3. O `server.py` na raiz é o entrypoint ASGI detectado pela Vercel (reexporta `api.index:app`), o `requirements.txt` lista só as dependências da API (sem Streamlit, para caber no limite de bundle), o `.python-version` fixa Python 3.12 e o `vercel.json` inclui `rag.py`, o PDF e o índice no bundle da função, com `maxDuration` de 60s. A interface Streamlit continua usando `requirements-ui.txt` e `streamlit_app.py`.
4. No portfólio, use o exemplo `examples/portfolio-chat.html`: ajuste a constante `API_URL` para a URL do deploy e inclua o botão/chat na página.

> A função serverless pode sofrer cold start; o índice persistido evita reembutir os 26 chunks a cada acordar. O limite real de uso é a cota gratuita da API do Gemini e o rate limit por IP.

## Limitações e próximos passos

- O assistente não tem memória entre perguntas (perguntas de acompanhamento como *"e os projetos dele?"* não consideram o turno anterior).
- O índice vetorial é criado em memória a cada sessão/nova instância do servidor; para produção, pode ser interessante persistir o índice.
- Para colocar no site do portfólio, as opções são embed via `iframe` do Streamlit (`?embed=true`) ou extrair a cadeia RAG para uma API (ex.: FastAPI) consumida por um widget próprio no site.

## Contato

- Site: [luanlemos.dev](https://luanlemos.dev/pt)
- E-mail: [ipsluan@icloud.com](mailto:ipsluan@icloud.com)
- LinkedIn: [linkedin.com/in/luanargolo](https://www.linkedin.com/in/luanargolo/)
- GitHub: [github.com/luanargolodev](https://github.com/luanargolodev)
