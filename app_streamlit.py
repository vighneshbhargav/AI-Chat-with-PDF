import os
import streamlit as st
from langchain_community.vectorstores import FAISS

from src.pdf_loader import load_pdf
from src.text_splitter import split_text
from src.embeddings import get_embedding_model
from src.vector_store import create_vector_store
from src.retriever import retrieve_documents
from src.chatbot import get_chat_model

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="AI Chat with PDF",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI Chat with PDF")
st.write("Ask questions from your PDF using your Local AI (Ollama).")


# -----------------------------
# Load Everything Once
# -----------------------------
@st.cache_resource
def load_system():

    pdf_path = "data/sample.pdf"

    text = load_pdf(pdf_path)

    chunks = split_text(text)

    embedding_model = get_embedding_model()

    if os.path.exists("vector_store/index.faiss"):

        vector_store = FAISS.load_local(
            "vector_store",
            embedding_model,
            allow_dangerous_deserialization=True
        )

    else:

        vector_store = create_vector_store(chunks, embedding_model)
        vector_store.save_local("vector_store")

    chat_model = get_chat_model()

    return vector_store, chat_model


vector_store, chat_model = load_system()


# -----------------------------
# User Question
# -----------------------------
question = st.text_input("Ask your question")


if st.button("Ask"):

    if question.strip() == "":
        st.warning("Please enter a question.")

    else:

        with st.spinner("Searching the PDF..."):

            docs = retrieve_documents(vector_store, question)

        context = "\n\n".join(
            [doc.page_content for doc in docs]
        )

        prompt = f"""
You are an AI assistant.

Answer ONLY from the given context.

Context:
{context}

Question:
{question}

Answer:
"""

        with st.spinner("Generating answer..."):

            response = chat_model.invoke(prompt)

        st.success("Answer")

        st.write(response.content)

        with st.expander("📄 Source Chunks"):

            for i, doc in enumerate(docs, start=1):

                st.markdown(f"### Chunk {i}")

                st.write(doc.page_content)