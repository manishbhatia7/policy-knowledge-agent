import pytest
from pydantic import ValidationError

from src.schemas.answer_schema import PolicyAnswer


@pytest.fixture
def data():
    return dict(answer="  Annual entitlement is 15 days.  ",
                citations=["Source1"], evidence_status="Sufficient")


@pytest.mark.parametrize("status, citations", [
    ("Sufficient", ["Source1"]),
    ("Partial", ["Source1"]),
    ("Unavailable", []),
])
def test_valid_combinations(status, citations):
    result = PolicyAnswer.model_validate(dict(
        answer="  Example response  ", citations=citations, evidence_status=status
    ))
    assert isinstance(result, PolicyAnswer)
    assert result.answer == "Example response"
    assert result.citations == citations
    assert result.evidence_status == status


@pytest.mark.parametrize("status, citations", [
    ("Sufficient", []),
    ("Partial", []),
    ("Unavailable", ["Source1"]),
])
def test_invalid_combinations(data, status, citations):
    data.update(evidence_status=status, citations=citations)
    with pytest.raises(ValidationError) as exc:
        PolicyAnswer.model_validate(data)
    assert exc.value.errors()[0]["loc"] == ()


@pytest.mark.parametrize("field", ["answer", "citations", "evidence_status"])
def test_required(data, field):
    del data[field]
    with pytest.raises(ValidationError) as exc:
        PolicyAnswer(**data)
    assert exc.value.errors()[0]["loc"] == (field,)


@pytest.mark.parametrize("field, value", [
    ("answer", ""),
    ("answer", "   "),
    ("answer", "\t\n"),
    ("citations", ["Source1", ""]),
    ("citations", ["Source1", "   "]),
    ("citations", ["Source1", "\t\n"]),
    ("citations", None),
    ("evidence_status", True),
    ("evidence_status", False),
    ("evidence_status", None),
    ("evidence_status", "partial"),
    ("evidence_status", "Unknown"),
])
def test_invalid_field(data, field, value):
    data[field] = value
    with pytest.raises(ValidationError) as exc:
        PolicyAnswer(**data)
    assert exc.value.errors()[0]["loc"][0] == field
