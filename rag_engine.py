import os
import tempfile
from typing import List, Tuple, Optional

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import chromadb
from langchain_groq import ChatGroq
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain.schema import Document
from dotenv import load_dotenv

load_dotenv()


def load_models() -> Tuple[HuggingFaceEmbeddings, ChatGroq]:
    """Build the embedding model and the LLM client.

    Neither holds any per-user data, so one pair can be shared by every session.
    """
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    llm = ChatGroq(
        model_name="llama-3.1-8b-instant",
        temperature=0.1,
        groq_api_key=os.getenv("GROQ_API_KEY"),
        max_tokens=1024,
    )
    return embeddings, llm


class RAGEngine:
    """One user's document index, retrieval chain and chat history."""

    def __init__(self, embeddings, llm):
        self.embeddings = embeddings
        self.llm = llm
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
        )
        # Deleted on a new document, on clear(), or when the engine is
        # garbage-collected.
        self.chroma_tmp: Optional[tempfile.TemporaryDirectory] = None
        self.vectorstore: Optional[Chroma] = None
        self.chain = None
        self.chat_history: List = []
        self.source_name: str = ""
        self.doc_metadata: dict = {}

    # ── Loaders ────────────────────────────────────────────────────────────

    def load_pdf(self, file_path: str) -> Tuple[List[Document], dict]:
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        for doc in documents:
            if "page" in doc.metadata:
                doc.metadata["page_display"] = doc.metadata["page"] + 1
        metadata = {
            "type": "pdf",
            "pages": len(documents),
            "source": os.path.basename(file_path),
        }
        return documents, metadata

    def load_url(self, url: str) -> Tuple[List[Document], dict]:
        loader = WebBaseLoader(web_paths=[url], bs_kwargs={"features": "lxml"})
        documents = loader.load()
        for doc in documents:
            doc.metadata["source_url"] = url
            doc.metadata["page_display"] = "web"
        metadata = {
            "type": "url",
            "pages": len(documents),
            "source": url,
        }
        return documents, metadata

    # ── Processing ─────────────────────────────────────────────────────────

    def process_documents(self, documents: List[Document], metadata: dict) -> int:
        self.doc_metadata = metadata
        self.source_name = metadata["source"]
        self.chat_history = []

        chunks = self.text_splitter.split_documents(documents)

        if self.chroma_tmp:
            self.chroma_tmp.cleanup()
        self.chroma_tmp = tempfile.TemporaryDirectory(
            prefix="ragbot_chroma_", ignore_cleanup_errors=True
        )

        self.chroma_client = chromadb.PersistentClient(path=self.chroma_tmp.name)
        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            collection_name="rag_docs",
            client=self.chroma_client,
        )

        retriever = self.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 5, "fetch_k": 10},
        )

        # Step 1: Rephrase the question given chat history
        rephrase_prompt = ChatPromptTemplate.from_messages([
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
            ("human", (
                "Given the conversation above, rephrase the follow-up question "
                "into a standalone question that can be understood without the history."
            )),
        ])
        history_aware_retriever = create_history_aware_retriever(
            self.llm, retriever, rephrase_prompt
        )

        # Step 2: Answer using retrieved context
        answer_prompt = ChatPromptTemplate.from_messages([
            ("system", (
                "You are a precise research assistant. Answer ONLY using the context below.\n\n"
                "Rules:\n"
                "- Cite your source after each claim: [Page X] for PDFs, [Source: URL] for web.\n"
                "- If the answer isn't in the context, say: "
                "'I couldn't find this information in the document.'\n"
                "- Do NOT make up information.\n\n"
                "Context:\n{context}"
            )),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])
        qa_chain = create_stuff_documents_chain(self.llm, answer_prompt)

        self.chain = create_retrieval_chain(history_aware_retriever, qa_chain)

        return len(chunks)

    # ── Query ──────────────────────────────────────────────────────────────

    def query(self, question: str) -> Tuple[str, List[Document]]:
        if not self.chain:
            return "⚠️ No document loaded. Please upload a PDF or enter a URL first.", []

        result = self.chain.invoke({
            "input": question,
            "chat_history": self.chat_history,
        })

        answer = result["answer"]
        sources = result.get("context", [])

        # Append to chat history for next turn
        self.chat_history.append(HumanMessage(content=question))
        self.chat_history.append(AIMessage(content=answer))

        # Deduplicate sources by page
        seen = set()
        unique_sources = []
        for s in sources:
            key = (s.metadata.get("page_display"), s.metadata.get("source", ""))
            if key not in seen:
                seen.add(key)
                unique_sources.append(s)

        return answer, unique_sources

    def stream(self, question: str):
        if not self.chain:
            def _empty():
                yield "⚠️ No document loaded. Please upload a PDF or enter a URL first."
            return _empty(), []

        chunks = list(self.chain.stream({
            "input": question,
            "chat_history": self.chat_history,
        }))

        sources = []
        for c in chunks:
            if "context" in c:
                sources = c["context"]
                break

        answer = "".join(c["answer"] for c in chunks if "answer" in c)

        self.chat_history.append(HumanMessage(content=question))
        self.chat_history.append(AIMessage(content=answer))

        seen = set()
        unique_sources = []
        for s in sources:
            key = (s.metadata.get("page_display"), s.metadata.get("source", ""))
            if key not in seen:
                seen.add(key)
                unique_sources.append(s)

        def _token_gen():
            for c in chunks:
                if "answer" in c:
                    yield c["answer"]

        return _token_gen(), unique_sources

    # ── Utils ──────────────────────────────────────────────────────────────

    def is_ready(self) -> bool:
        return self.chain is not None

    def clear(self):
        if self.vectorstore:
            self.vectorstore.delete_collection()
        if self.chroma_tmp:
            self.chroma_tmp.cleanup()
        self.chroma_tmp = None
        self.vectorstore = None
        self.chain = None
        self.chat_history = []
        self.source_name = ""
        self.doc_metadata = {}