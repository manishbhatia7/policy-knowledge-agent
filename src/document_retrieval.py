import os
import chromadb
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from src.vector_store import CHROMA_DIR
def retrieve_documents(question,top_k):
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(name="hr_policies_v2", embedding_function=None)
    load_dotenv()
    embedding_model=os.getenv("EMBEDDING_MODEL")
    embeddings=OpenAIEmbeddings(model=embedding_model)
    query_embedding=embeddings.embed_query(question)
    results=collection.query(query_embeddings=[query_embedding],n_results=top_k,include=["documents","metadatas","distances"])
    return results

def prepare_context(results):
    context_blocks = []
    valid_source_ids = []
    documents=results["documents"][0]
    metadatas=results["metadatas"][0]
    ids=results["ids"][0]
    for index, (document, metadata, chunk_id) in enumerate(
            zip(documents, metadatas, ids), start=1
    ):
        source_id = f"Source{index}"

        context_block = (
        f"[{source_id}]\n"
        f"Document:{metadata['source']}\n"
        f"Page:{metadata['page']}\n"
        f"Chunk ID:{chunk_id}\n"
        f"Content:{document}"
        )
        context_blocks.append(context_block)
        valid_source_ids.append(source_id)




    return "\n\n".join(context_blocks),valid_source_ids






