from pydantic import BaseModel, Field, StrictBool, field_validator
class GroundingResult(BaseModel):
    grounding_valid:StrictBool=Field(...,description="Whether or not the grounding is valid based on the answer provided by LLM")
    reason:str=Field(...,description="The reason for the grounding validation",min_length=1)
    @field_validator("reason")
    @classmethod
    def validate_reason(cls, v:str)->str:
        if not v.strip():
            raise ValueError("Reason is required.")
        return v.strip()