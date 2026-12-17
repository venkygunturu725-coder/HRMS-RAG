from langchain_community.document_loaders import TextLoader, CSVLoader, PyPDFLoader, DirectoryLoader

def load_documents(file_path):
    """
    Load documents from the given file path based on the file extension.

    Args:
        file_path (str): The path to the file to be loaded.
        """
    loader = DirectoryLoader(file_path, glob="**/*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load()
    print(f"Loaded {len(documents)} documents from {file_path}")
    return documents