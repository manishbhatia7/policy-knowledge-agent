from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document
def load_policy_documents(path):
    file_path = Path(path)
    pdf_files=list(file_path.glob("*.pdf"))
    documents=[]
    for file in pdf_files:
        reader=PdfReader(str(file))
        pages=reader.pages
        for page_no,page in enumerate(pages,start=1):
            document=Document(page_content=page.extract_text(),)
            document.metadata={
               "source":file.name,
                "page":page_no
            }
            documents.append(document)
    return documents

if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent.parent
    documents = load_policy_documents(BASE_DIR / "data" / "policies")
    print(len(documents))
    print(documents[0].metadata)
    print(documents[0].page_content[:100])
