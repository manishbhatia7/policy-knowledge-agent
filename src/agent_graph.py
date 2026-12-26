from langgraph.graph import StateGraph, START, END
from src.agent_nodes import retrieval_node, context_preparation_node, generation_node, citation_validation_node, \
    grounding_verification_node
from src.agent_state import PolicyAgentState
workflow=StateGraph(PolicyAgentState)
workflow.add_node("retrieval", retrieval_node)
workflow.add_node("context_preparation", context_preparation_node)
workflow.add_node("generation",generation_node)
workflow.add_node("citation_validation",citation_validation_node)
workflow.add_node("grounding_verification",grounding_verification_node)
workflow.add_edge(START, "retrieval")
workflow.add_edge("retrieval" "context_preparation")
workflow.add_edge("context_preparation", "generation")



