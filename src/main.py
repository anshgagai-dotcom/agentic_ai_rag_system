import os
from dotenv import load_dotenv

# IMPORTANT: use simple imports (NOT src.rag)
from rag.pdf_reader import read_pdf
from rag.chunking import chunk_text
from rag.embeddings import generate_embeddings
from rag.vector_store import VectorStore

load_dotenv()

def main():
    pdf_path = "data/sample.pdf"

    print("\n📄 Reading PDF...")
    text = read_pdf(pdf_path)

    print("✂️ Chunking text...")
    chunks = chunk_text(text)

    print("🧠 Creating embeddings...")
    embeddings = generate_embeddings(chunks)

    print("📦 Building vector store...")
    store = VectorStore()
    store.build(embeddings, chunks)

    print("\n🚀 RAG system ready!")

    # Query loop
    while True:
        query = input("\n💬 Ask question (type 'exit'): ")

        if query.lower() == "exit":
            print("👋 Exiting...")
            break

        query_embedding = generate_embeddings([query])[0]
        results = store.search(query_embedding)

        print("\n🔎 Top Relevant Chunks:\n")
        for r in results:
            print("-", r[:300])

if __name__ == "__main__":
    main()
