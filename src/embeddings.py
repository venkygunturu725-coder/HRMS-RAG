from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

def split_documents(documents, chunk_size=1000, chunk_overlap=200):
    """
    Split documents into smaller chunks using RecursiveCharacterTextSplitter.

    Args:
        documents (list): List of Document objects to be split.
        chunk_size (int): The maximum size of each chunk.
        chunk_overlap (int): The number of overlapping characters between chunks.

    Returns:
        list: A list of Document objects representing the split chunks.
    """
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap, separators=["\n\n", "\n", " ", ""])
    split_docs = []
    for doc in documents:
        chunks = text_splitter.split_text(doc.page_content)
       
        for i, chunk in enumerate(chunks):
            split_doc = Document(page_content=chunk, metadata={**doc.metadata, "chunk_index": i})
            split_docs.append(split_doc)
    print(f"Split {len(documents)} documents into {len(split_docs)} chunks.") 
    return split_docs

