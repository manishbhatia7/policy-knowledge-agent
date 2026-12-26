# Policy Knowledge Agent

An HR policy assistant that retrieves policy passages, cites the evidence behind an answer and flags unsupported claims for review.

**Repository status** — The published code covers PDF ingestion, chunking and embeddings. The retrieval and generation prototype has run locally. LangGraph routing and human review are still in development.

## Implementation Progress

### Phase 1 — Document Processing and Embeddings

- PDF ingestion and text extraction using pypdf's PdfReader.
- Page-level text extraction.
- Source and page metadata preservation.
- Recursive character-based document chunking.
- OpenAI document and query embeddings.
- Automated testing with mocked embedding API calls.

### Initial sample dataset and test results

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

## Local prototype progress

The following work is pending publication in this repository.

1. **Retrieve evidence.** Chroma stores the embeddings, chunk text and page metadata. Each query retrieves up to three passages. The application assigns each passage a short citation ID for that query.
2. **Generate an answer.** A LangChain prompt passes the question and passages to the model. Pydantic validates the answer, citations and evidence status.
3. **Check citations.** Python blocks a response if it cites a source ID absent from the supplied context. A negative test with a fabricated ID confirmed that the check blocked the response.

| Evidence status | Meaning | Required citations |
|---|---|---|
| Sufficient | The retrieved evidence answers the question fully | At least one relevant source |
| Partial | The evidence supports only part of the answer or contains an unresolved conflict | At least one relevant source |
| Unavailable | The evidence cannot establish the requested fact | Empty list |

### What the evaluation revealed

A reimbursement question exposed a gap in citation checking. The model cited real source IDs and rejected a purchase because the excerpts listed other expenses. Those excerpts did not establish an exhaustive list. The correct response was to acknowledge that eligibility could not be determined.

This case motivates a separate grounding check. The verifier compares the claims with the cited passages and records a reason. It uses the same underlying model as the generator, so it can repeat the generator’s mistakes.

### Workflow in development

The local implementation defines five nodes for retrieval, context preparation, generation, citation validation and grounding verification. Conditional routing and end-to-end graph testing remain open.

| Planned outcome | Action |
|---|---|
| Generation fails validation twice | Stop and report a controlled failure |
| A citation ID is unknown | Block the response |
| The verifier identifies an unsupported claim | Withhold the answer and request review |
| The verifier cannot produce a valid assessment | Record a technical failure and request review |

The local schema test run reported 51 passing tests before the retry and graph changes. This count does not measure answer accuracy or verify the complete workflow.

## Next steps

- Complete conditional routing and test each path.
- Add human review and prompt injection tests.
- Evaluate retrieval precision, claim support and response latency on labelled examples.

## Dataset

The initial benchmark used fictional HR policies for demonstration. Use documents cleared for the intended processing and distribution. Keep private PDFs, API credentials and local vector stores out of public commits.
