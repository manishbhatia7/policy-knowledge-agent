def validate_citations(citations: list[str],
    valid_source_ids: list[str],)->bool:
    return all(citation in valid_source_ids for citation in citations)


