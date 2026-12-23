from src.document_ingestion import load_policy_documents
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pathlib import Path
def chunk_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    chunks=splitter.split_documents(documents)
    return chunks
if __name__ == "__main__":

    BASE_DIR = Path(__file__).resolve().parent.parent
    documents= load_policy_documents(BASE_DIR / "data" / "policies")
    chunks = chunk_documents(documents)
    print("Total documents before chunking", len(documents))
    print("Total documents after chunking", len(chunks))
    print("First chunks content",chunks[0].page_content)
    print("First chunks metadata",chunks[0].metadata)