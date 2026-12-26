import pytest
from pydantic import ValidationError

from src.schemas.answer_schema import PolicyAnswer


@pytest.fixture
def data():
    return {
        "answer": "  Employees receive 15 combined CL/SL days per year.  ",
        "citations": ["Source1"],
        "insufficient_evidence": False,
    }


def test_grounded_answer(data):
    result = PolicyAnswer(**data)
    assert result.answer == data["answer"].strip()
    assert result.citations == ["Source1"]
    assert result.insufficient_evidence is False


@pytest.mark.parametrize("field", ["answer", "citations", "insufficient_evidence"])
def test_required_fields(data, field):
    del data[field]
    with pytest.raises(ValidationError) as exc:
        PolicyAnswer(**data)
    assert exc.value.errors()[0]["loc"] == (field,)


@pytest.mark.parametrize("text", ["", "   ", "\t\n"])
def test_blank_answer(data, text):
    data["answer"] = text
    with pytest.raises(ValidationError, match="Answer cannot be empty"):
        PolicyAnswer(**data)


@pytest.mark.parametrize("blank", ["", "   ", "\t\n"])
def test_blank_second_citation(data, blank):
    data["citations"].append(blank)
    with pytest.raises(ValidationError, match="Citation cannot be empty"):
        PolicyAnswer(**data)


def test_sufficient_evidence_requires_citation(data):
    data["citations"] = []
    with pytest.raises(ValidationError, match="Citations are required"):
        PolicyAnswer(**data)


@pytest.mark.parametrize("citations", [[], ["Source1"]])
def test_insufficient_evidence(data, citations):
    data.update(
        answer="The available evidence does not establish a monthly limit.",
        insufficient_evidence=True,
        citations=citations,
    )
    assert PolicyAnswer(**data).citations == citations


@pytest.mark.parametrize("flag", [0, 1, "true", "false", None])
def test_strict_boolean(data, flag):
    data["insufficient_evidence"] = flag
    with pytest.raises(ValidationError) as exc:
        PolicyAnswer(**data)
    assert exc.value.errors()[0]["loc"] == ("insufficient_evidence",)


def test_null_citations_rejected(data):
    data.update(insufficient_evidence=True, citations=None)
    with pytest.raises(ValidationError):
        PolicyAnswer(**data)
