from pathlib import Path

from data_loader import load_documents
from embeddings import split_documents
from llm import answer_question
from vector_store import store_documents

if __name__ == "__main__":
    file_path = Path(__file__).resolve().parent / "data"
    documents = load_documents(str(file_path))
    chunks = split_documents(documents)
    store_documents(chunks)
    question = "What is the company's leave policy?"
    print(answer_question(question))