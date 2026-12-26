from src.agent_state import PolicyAgentState
from src.document_retrieval import retrieve_documents,prepare_context
from src.answer_generation import generate_answer
from  src.guardrails import validate_citations
from src.grounding_verification import verify_grounding
from pydantic import ValidationError

def retrieval_node(state:PolicyAgentState)->dict:
    question=state['question']
    retrieval_results=retrieve_documents(question,3)
    return {'retrieval_results':retrieval_results}

def context_preparation_node(state:PolicyAgentState)->dict:
    retrieval_results = state['retrieval_results']
    prepared_context,valid_source_ids=prepare_context(retrieval_results)
    return {'prepared_context':prepared_context,'valid_source_ids':valid_source_ids}

def generation_node(state:PolicyAgentState)->dict:
    question=state['question']
    context=state['prepared_context']
    generated_answer=generate_answer(question,context)
    if generated_answer is not None:
        return {'answer':generated_answer}

    return {'answer':None,"error_message": "Unable to generate a validated answer."}

def citation_validation_node(state:PolicyAgentState)->dict:
    answer=state['answer']
    valid_source_ids=state['valid_source_ids']
    citations=answer.citations
    citations_valid=validate_citations(citations,valid_source_ids)
    if not citations_valid:
        return {'citations_valid':False,'error_message': "Citation validation failed."}
    else:
        return {'citations_valid':True}
def grounding_verification_node(state:PolicyAgentState)->dict:
    question=state['question']
    prepared_context=state['prepared_context']
    answer=state['answer']
    try:
        grounded_answer=verify_grounding(question,prepared_context,answer)

    except ValidationError:
            return {"error_message": "Grounding verification failed.",
            "requires_human_review": True,}

    grounding_valid:grounded_answer.grounding_valid
    grounding_reason=grounded_answer.reason
    if grounding_valid:
        return {
            "grounding_valid": True,
            "grounding_reason": grounding_reason,
            "requires_human_review": False,
        }

    return {
        "grounding_valid": False,
        "grounding_reason": grounding_reason,
        "requires_human_review": True,
    }




