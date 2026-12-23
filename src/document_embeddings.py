import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from src.document_ingestion import load_policy_documents
from src.document_chunks import chunk_documents
from pathlib import Path
def generate_document_embeddings(chunks):
    load_dotenv()
    embedding_model = os.getenv('EMBEDDING_MODEL')
    embeddings = OpenAIEmbeddings(model=embedding_model)
    texts=[chunk.page_content for chunk in chunks]
    document_embeddings=embeddings.embed_documents(texts)
    return document_embeddings
if __name__=="__main__":
    BASE_DIR = Path(__file__).resolve().parent.parent
    documents = load_policy_documents(BASE_DIR / "data" / "policies")
    chunks= chunk_documents(documents)
    document_embeddings=generate_document_embeddings(chunks)
    print("Total Chunks:",len(chunks))
    print("Total Embeddings:",len(document_embeddings))
    print("Dimensions:", len(document_embeddings[0]))








