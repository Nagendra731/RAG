"""Streamlit entrypoint for the PDF AI Assistant."""

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from rag_pipeline import PDFRAGPipeline


load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

st.set_page_config(page_title="PDF AI Assistant", page_icon="📄", layout="wide")


def reset_chat() -> None:
    """Clear the active conversation when a new document is uploaded."""
    st.session_state.messages = []


def initialize_state() -> None:
    """Prepare Streamlit session state objects used by the app."""
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("pipeline", None)
    st.session_state.setdefault("active_file_name", None)


def render_chat_history() -> None:
    """Render the saved chat conversation."""
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


def main() -> None:
    """Run the Streamlit UI."""
    initialize_state()

    st.title("PDF AI Assistant")
    st.caption("Upload a PDF, ask questions, and get Gemini-powered answers grounded in the document.")

    google_api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not google_api_key:
        st.error("Missing `GEMINI_API_KEY` or `GOOGLE_API_KEY`. Set one in your environment before running the app.")
        st.stop()

    with st.sidebar:
        st.header("Document")
        uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
        st.markdown(
            "The app extracts text, builds embeddings with SentenceTransformers, "
            "indexes them in FAISS, and answers questions with Google Gemini."
        )

    if uploaded_file is not None:
        is_new_file = uploaded_file.name != st.session_state.active_file_name
        if is_new_file:
            try:
                with st.spinner("Processing PDF and building the RAG index..."):
                    st.session_state.pipeline = PDFRAGPipeline.from_uploaded_file(
                        uploaded_file=uploaded_file,
                        google_api_key=google_api_key,
                    )
                    st.session_state.active_file_name = uploaded_file.name
                    reset_chat()
            except Exception as exc:
                st.session_state.pipeline = None
                st.session_state.active_file_name = None
                st.error(f"Failed to process the PDF: {exc}")
                st.stop()

            st.success(f"Ready to answer questions about `{uploaded_file.name}`.")

    if st.session_state.pipeline is None:
        st.info("Upload a PDF to start chatting with your document.")
        return

    render_chat_history()

    user_question = st.chat_input("Ask a question about the PDF")
    if not user_question:
        return

    st.session_state.messages.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                answer = st.session_state.pipeline.answer_question(user_question)
        except Exception as exc:
            answer = f"Failed to generate an answer: {exc}"
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
