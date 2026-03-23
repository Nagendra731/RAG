"""RAG pipeline for answering questions about uploaded PDFs."""

from __future__ import annotations

import os
from dataclasses import dataclass
from io import BytesIO
from typing import List

from google import genai
from google.genai import types
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from utils.pdf_loader import extract_text_from_pdf


SYSTEM_PROMPT = """You are a PDF assistant.
Answer the user's question using only the provided context.
If the answer is not available in the context, say you could not find it in the PDF.
Be concise, accurate, and cite the relevant details from the document when possible."""


@dataclass
class PDFRAGPipeline:
    """Encapsulates the document indexing and question-answering flow."""

    vector_store: FAISS
    google_client: genai.Client
    model_name: str = "gemini-2.5-flash"

    @classmethod
    def from_uploaded_file(cls, uploaded_file, google_api_key: str) -> "PDFRAGPipeline":
        """Build a RAG pipeline from a Streamlit uploaded PDF file."""
        file_bytes = uploaded_file.getvalue()
        raw_text = extract_text_from_pdf(BytesIO(file_bytes))
        chunks = cls._split_text(raw_text)
        vector_store = cls._build_vector_store(chunks)
        google_client = genai.Client(api_key=google_api_key)
        model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        return cls(
            vector_store=vector_store,
            google_client=google_client,
            model_name=model_name,
        )

    @staticmethod
    def _split_text(text: str) -> List[str]:
        """Split the PDF text into overlapping chunks for retrieval."""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", " ", ""],
        )
        chunks = splitter.split_text(text)
        return [chunk for chunk in chunks if chunk.strip()]

    @staticmethod
    def _build_vector_store(chunks: List[str]) -> FAISS:
        """Embed chunks and store them in a FAISS vector index."""
        if not chunks:
            raise ValueError("No readable text was extracted from the PDF.")

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        return FAISS.from_texts(chunks, embedding=embeddings)

    def answer_question(self, question: str, top_k: int = 4) -> str:
        """Retrieve relevant chunks and ask the Groq model to answer the question."""
        docs = self.vector_store.similarity_search(question, k=top_k)
        context = "\n\n".join(
            f"Chunk {index + 1}:\n{doc.page_content}" for index, doc in enumerate(docs)
        )

        if not context.strip():
            return "I could not find relevant content in the PDF for that question."

        prompt = (
            f"Context from the PDF:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer based only on the context above."
        )

        completion = self.google_client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.2,
            ),
        )
        return (completion.text or "").strip() or "I could not generate a response."
