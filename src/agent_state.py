from typing import TypedDict
from src.schemas.answer_schema import PolicyAnswer
class PolicyAgentState(TypedDict,total=False):
    question: str
    retrieval_results:dict
    prepared_context:str
    valid_source_ids:list[str]
    answer:PolicyAnswer|None
    citations_valid:bool
    grounding_valid:bool
    error_message:str | None
    requires_human_review:bool
    grounding_reason:str

