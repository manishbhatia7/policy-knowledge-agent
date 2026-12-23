"""Run from the project root with python -m pytest -q tests/test_policy_pipeline.py."""
from pathlib import Path
from unittest.mock import patch

import pytest
from langchain_core.documents import Document

from src.document_ingestion import load_policy_documents
from src.document_chunks import chunk_documents
from src import document_embeddings


@pytest.fixture(scope="module")
def pages():
    folder = Path(__file__).resolve().parents[1] / "data" / "policies"
    assert folder.is_dir(), f"Missing policy folder: {folder}"
    return load_policy_documents(folder)


def test_empty_folder(tmp_path):
    assert load_policy_documents(tmp_path) == []


def test_ignore_non_pdf(tmp_path):
    (tmp_path / "notes.txt").write_text("Ignore me", encoding="utf-8")
    assert load_policy_documents(tmp_path) == []


def test_fictional_policy_bundle(pages):
    assert len(pages) == 24
    assert all(isinstance(page, Document) for page in pages)
    assert all(page.page_content.strip() for page in pages)
    sources = {page.metadata["source"] for page in pages}
    assert len(sources) == 12
    for source in sources:
        assert source.endswith(".pdf")
        assert sorted(p.metadata["page"] for p in pages
                      if p.metadata["source"] == source) == [1, 2]


def test_empty_chunk_input():
    assert chunk_documents([]) == []


def test_chunk_text_and_citations(pages):
    originals = {(p.metadata["source"], p.metadata["page"]): p.page_content
                 for p in pages}
    chunks = chunk_documents(pages)
    assert len(chunks) > len(pages)
    seen = set()
    for chunk in chunks:
        key = (chunk.metadata["source"], chunk.metadata["page"])
        assert chunk.page_content.strip()
        assert len(chunk.page_content) <= 500
        assert chunk.page_content in originals[key]
        seen.add(key)
    assert seen == set(originals)


def test_overlap_on_text_without_separators():
    # Natural paragraph boundaries can produce smaller overlaps.
    text = "".join(chr(0x4E00 + i) for i in range(900))
    chunks = chunk_documents([Document(page_content=text)])
    assert [c.page_content for c in chunks] == [text[:500], text[400:]]


def test_embeddings_in_chunk_order(pages, monkeypatch):
    chunks = chunk_documents(pages)
    texts = [c.page_content for c in chunks]
    # Small synthetic vectors check ordering without testing the provider.
    expected = [[float(i), 0.5] for i in range(len(chunks))]
    monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-3-small")
    with patch.object(document_embeddings, "load_dotenv"), patch.object(
        document_embeddings, "OpenAIEmbeddings"
    ) as client:
        client.return_value.embed_documents.return_value = expected
        actual = document_embeddings.generate_document_embeddings(chunks)
        client.assert_called_once_with(model="text-embedding-3-small")
        client.return_value.embed_documents.assert_called_once_with(texts)
        client.return_value.embed_query.assert_not_called()
        assert actual == expected
