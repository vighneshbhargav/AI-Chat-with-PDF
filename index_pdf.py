from src.pdf_loader import load_pdf
from src.text_splitter import split_text
from src.embeddings import get_embedding_model
from src.vector_store import create_vector_store

print("Loading PDF...")
text = load_pdf("data/sample.pdf")

print("Splitting...")
chunks = split_text(text)

print("Loading Embeddings...")
embedding_model = get_embedding_model()

print("Creating FAISS...")
vector_store = create_vector_store(chunks, embedding_model)

print("Saving FAISS...")
vector_store.save_local("vector_store")

print("✅ Index created successfully!")