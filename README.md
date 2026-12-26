# DocChat (RAGbot)

Chat with a PDF or a web page. Upload a document or paste a URL, ask questions,
and every answer cites the page (or URL) it came from.

**🔗 Live demo: [ragbot-ambot.streamlit.app](https://ragbot-ambot.streamlit.app/)**.
Streamlit puts the demo to sleep when nobody has used it for a while; if you see
"Zzzz", click **"Yes, get this app back up!"** and give it about a minute.

## How it works

```
PDF / URL ──► load ──► split into chunks ──► embed ──► Chroma index
                                                          │
question ──► rephrase with chat history ──► MMR retrieval ┘
                                                │
                              top 5 chunks ──► Llama 3.1 (Groq) ──► answer + citations
```

1. **Load.** PDFs go through `PyPDFLoader` (one document per page, so pages can
   be cited); URLs go through `WebBaseLoader`.
2. **Split.** `RecursiveCharacterTextSplitter`, 1,000-character chunks with a
   200-character overlap so sentences aren't cut off at chunk edges.
3. **Embed and index.** `all-MiniLM-L6-v2` sentence embeddings on CPU, stored in a
   fresh Chroma collection in a temporary folder that is deleted when you load
   another document or clear the chat. Each browser session has its own index
   and chat history; only the embedding model and the Groq client are shared.
4. **Retrieve.** Follow-up questions ("what about the second one?") are first
   rewritten into standalone questions using the chat history, then the
   retriever picks 5 chunks out of 10 candidates with maximal marginal relevance,
   so the context isn't five near-identical passages.
5. **Answer.** `llama-3.1-8b-instant` on Groq at temperature 0.1, told to answer
   only from the retrieved context, cite `[Page X]` or `[Source: URL]` after each
   claim, and say *"I couldn't find this information in the document"* instead of
   guessing. The chunks it used are shown under each answer as source cards.

## Stack

| Layer | Choice |
|---|---|
| UI | Streamlit |
| Orchestration | LangChain (history-aware retriever + stuff-documents chain) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (local, CPU) |
| Vector store | Chroma |
| LLM | Llama 3.1 8B Instant via Groq (free tier) |
| Loaders | `pypdf`, `WebBaseLoader` + BeautifulSoup/lxml |

## Run it locally

Requires Python 3.11 and a free [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/jasrulete/RAGbot.git
cd RAGbot
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # then put your key in GROQ_API_KEY
streamlit run app.py
```

The first run downloads the embedding model (about 90 MB). A dev container
config is included, so it also opens in GitHub Codespaces.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests run the app headless with Streamlit's `AppTest` and fake models, so
they need no Groq key and no model download. They check that two sessions each
get answers only from their own document, and that source cards escape document
text instead of rendering it as HTML.

## Project layout

```
app.py          Streamlit UI: sidebar loaders, chat, source cards
rag_engine.py   RAGEngine: loading, chunking, indexing, retrieval chain, chat history
tests/          AppTest tests for session isolation and source-card escaping
```

## Limitations

- One document at a time: loading a new one replaces the previous index.
