from typing import Literal

from pydantic import Field, BaseModel,field_validator,model_validator

class PolicyAnswer(BaseModel):
    answer: str=Field(...,description="Answer responded by LLM in response to the query")
    citations:list[str]=Field(...,description="Citations in case LLM generates a response to prove that it is grounded")
    evidence_status:Literal['Sufficient','Partial','Unavailable']=Field(description="Complete,incomplete or no evidence status")
    @field_validator("answer")
    @classmethod
    def validate_answer(cls,value):
        value=value.strip()
        if not value:
            raise ValueError("Answer cannot be empty")
        return value

    @field_validator("citations")
    @classmethod
    def validate_citations(cls,value):
        for citation in value:
            if not citation.strip():
                raise ValueError("Citation cannot be empty")
        return value
    @model_validator(mode='after')
    def validate_evidence_status(self):
        if self.evidence_status in ('Sufficient','Partial'):
            if not self.citations:
                raise ValueError("Citations are required when evidence is Sufficient or Partial")

        elif self.evidence_status == 'Unavailable':
            if self.citations:
                raise ValueError("Citation must be empty when evidence status is Unavailable")
        return self
