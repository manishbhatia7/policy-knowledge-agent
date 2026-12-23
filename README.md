# Policy Knowledge Agent

A LangGraph project for answering HR policy questions using retrieval-augmented generation (RAG). The agent will cite relevant policy sections and route questions to a human reviewer when evidence is missing or conflicting.

## Implementation Progress

### Phase 1 — Document Processing and Embeddings

- PDF ingestion and text extraction using pypdf's PdfReader.
- Page-level text extraction.
- Source and page metadata preservation.
- Recursive character-based document chunking.
- OpenAI document and query embeddings.
- Automated testing with mocked embedding API calls.

### Current Processing Metrics

| Metric | Result |
|---|---:|
| Fictional policy documents | 12 |
| Extracted pages | 24 |
| Generated chunks | 96 |
| Chunk size | 500 characters |
| Chunk overlap | 100 characters |
| Embedding model | text-embedding-3-small |
| Embedding dimensions | 1536 |
| Automated tests passed | 7 |

### Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.13 | Programming language |
| pypdf (PdfReader) | PDF reading and text extraction |
| LangChain Core | Document objects and metadata |
| RecursiveCharacterTextSplitter | Document chunking |
| OpenAI Embeddings | Query and document vector generation |
| python-dotenv | Environment variable management |
| pytest | Automated testing |
| unittest.mock | Mocking embedding API calls |
### Upcoming Features

- Chroma vector database
- Semantic retrieval
- Source-grounded answer generation
- LangGraph orchestration
- Human-in-the-loop review
- AI evaluation and guardrails

### Dataset

This project uses fictional HR policy documents created
for educational and demonstration purposes.
