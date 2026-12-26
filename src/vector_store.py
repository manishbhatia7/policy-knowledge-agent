import chromadb
from src.document_ingestion import load_policy_documents
from src.document_chunks import chunk_documents
from pathlib import Path
from src.document_embeddings import generate_document_embeddings
BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = BASE_DIR / "chroma_db"
def prepare_chroma_records(chunks):

    ids=[]
    documents=[]
    metadatas=[]
    for index, chunk in enumerate(chunks,start=1):
        source_filename=chunk.metadata['source']
        page_no=chunk.metadata['page']
        unique_id = f"{source_filename}_p{page_no}_c{index}"
        documents.append(chunk.page_content)
        metadatas.append(chunk.metadata)
        ids.append(unique_id)
    return documents,metadatas,ids

if __name__ =="__main__":
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(name='hr_policies_v2', embedding_function=None)
    documents=load_policy_documents(BASE_DIR/"data"/"policies")
    chunks=chunk_documents(documents)
    texts,metadatas,ids=prepare_chroma_records(chunks)
    document_embeddings=generate_document_embeddings(chunks)
    collection.upsert(ids=ids, embeddings=document_embeddings, metadatas=metadatas,documents=texts)
    print(collection.count())








