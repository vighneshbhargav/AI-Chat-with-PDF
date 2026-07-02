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
# Streamlit Page Configuration
# -----------------------------
st.set_page_config(
    page_title="AI Chat with PDF",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI Chat with PDF")
st.write("Ask questions about your PDF using Local AI (Ollama + FAISS).")


# -----------------------------
# Load System
# -----------------------------
@st.cache_resource
def load_system():

    pdf_path = "data/sample.pdf"

    # Load PDF
    text = load_pdf(pdf_path)

    # Split Text
    chunks = split_text(text)

    # Load Embedding Model
    embedding_model = get_embedding_model()

    # Load Existing FAISS or Create New One
    if os.path.exists("vector_store/index.faiss"):

        vector_store = FAISS.load_local(
            "vector_store",
            embedding_model,
            allow_dangerous_deserialization=True
        )

    else:

        vector_store = create_vector_store(chunks, embedding_model)
        vector_store.save_local("vector_store")

    # Load Chat Model
    chat_model = get_chat_model()

    return vector_store, chat_model


# -----------------------------
# Initialize
# -----------------------------
vector_store, chat_model = load_system()


# -----------------------------
# User Input
# -----------------------------
question = st.text_input("Ask a Question")


# -----------------------------
# Ask Button
# -----------------------------
if st.button("Ask"):

    if question.strip() == "":
        st.warning("Please enter a question.")

    else:

        docs = retrieve_documents(vector_store, question)

        context = "\n\n".join(
            [doc.page_content for doc in docs]
        )

        prompt = f"""
You are an AI assistant.

Answer ONLY using the context below.

Context:
{context}

Question:
{question}

Answer:
"""

        with st.spinner("🤖 Thinking..."):

            response = chat_model.invoke(prompt)

        st.success("Answer")

        st.write(response.content)

        with st.expander("📚 Retrieved Chunks"):

            for i, doc in enumerate(docs, start=1):

                st.markdown(f"### Chunk {i}")

                st.write(doc.page_content)