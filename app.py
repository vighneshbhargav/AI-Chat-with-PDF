from src.pdf_loader import load_pdf
from src.text_splitter import split_text

pdf_path = "data/sample.pdf"

text = load_pdf(pdf_path)

chunks = split_text(text)

print(f"Total Chunks: {len(chunks)}")

print("\nFirst Chunk:\n")
print(chunks[0])
