from src.pdf_loader import load_pdf
from src.text_splitter import split_text

pdf_path = "data/sample.pdf"

text = load_pdf(pdf_path)

chunks = split_text(text)

print("=" * 60)
print(f"Total Chunks: {len(chunks)}")
print("=" * 60)

for i, chunk in enumerate(chunks[:3], start=1):
    print(f"\n📄 Chunk {i}")
    print("-" * 60)
    print(chunk)
    print("-" * 60)
    print(f"Length: {len(chunk)} characters") 