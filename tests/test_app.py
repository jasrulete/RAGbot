"""Run app.py through Streamlit's AppTest with offline fake models.

Each AppTest instance is its own Streamlit session, like a separate browser tab.
"""
from pathlib import Path

import pytest
import streamlit as st
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from streamlit.testing.v1 import AppTest

import rag_engine

APP = str(Path(__file__).resolve().parent.parent / "app.py")
A_URL = "https://a.example/private"
B_URL = "https://b.example/other"


@pytest.fixture(autouse=True)
def models_built(monkeypatch):
    """Swap the embedding model and the Groq client for fakes; count model loads."""
    built = []

    def fake_embeddings(**kwargs):
        built.append("embeddings")
        return DeterministicFakeEmbedding(size=32)

    monkeypatch.setattr(rag_engine, "HuggingFaceEmbeddings", fake_embeddings)
    monkeypatch.setattr(
        rag_engine, "ChatGroq", lambda **kwargs: FakeListChatModel(responses=["fake answer"])
    )
    monkeypatch.setattr(rag_engine.RAGEngine, "load_url", fake_load_url)
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")
    st.cache_resource.clear()
    yield built
    st.cache_resource.clear()


def fake_load_url(self, url):
    docs = [Document(
        page_content=f"Contents of {url}.",
        metadata={"source_url": url, "page_display": "web"},
    )]
    return docs, {"type": "url", "pages": 1, "source": url}


def new_session():
    return AppTest.from_file(APP, default_timeout=60).run()


def click(at, label):
    next(b for b in at.button if b.label == label).click().run()


def load_url(at, url):
    at.text_input[0].input(url).run()
    click(at, "Process URL")
    # The app shows load failures with st.error instead of raising.
    assert not at.error and not at.exception
    assert at.session_state["doc_loaded"]


def ask(at, question):
    at.chat_input[0].set_value(question).run()
    assert not at.exception
    return {s.metadata.get("source_url") for s in at.session_state["messages"][-1]["sources"]}


def test_each_session_answers_from_its_own_document(models_built):
    a, b = new_session(), new_session()
    load_url(a, A_URL)
    load_url(b, B_URL)

    assert ask(a, "What does it say?") == {A_URL}
    assert ask(b, "What does it say?") == {B_URL}
    # The embedding model is still loaded once and shared by both sessions.
    assert models_built == ["embeddings"]


def test_clearing_one_session_leaves_the_other_alone():
    a, b = new_session(), new_session()
    load_url(a, A_URL)
    load_url(b, B_URL)

    click(b, "🗑️ Clear & Start Over")

    assert ask(a, "What does it say?") == {A_URL}


def render_source_card(source):
    """Run the app with one past answer citing `source`; return the card's markup."""
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["doc_loaded"] = True
    at.session_state["messages"] = [
        {"role": "assistant", "content": "answer", "sources": [source]}
    ]
    at.run()
    cards = [m.value for m in at.markdown if 'class="source-card"' in m.value]
    assert len(cards) == 1
    return cards[0]


def test_source_cards_escape_document_text():
    card = render_source_card(Document(
        page_content='<img src=x onerror="alert(1)"> & more',
        metadata={
            "page_display": "web",
            "source_url": 'https://e.example/"><script>alert(2)</script>',
        },
    ))

    assert "<img" not in card and "<script>" not in card
    assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt; &amp; more" in card
    assert "&lt;script&gt;alert(2)&lt;/script&gt;" in card


def test_source_cards_stay_on_one_line():
    # A blank line, even a lone "\r\r", ends the card's HTML block, and the rest
    # would render as Markdown: here, an image loaded from another site.
    card = render_source_card(Document(
        page_content="Intro\r\r![x](https://e.example/pixel.png)\u2028end",
        metadata={"page_display": 1},
    ))

    assert len(card.splitlines()) == 1
