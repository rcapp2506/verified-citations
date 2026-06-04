"""verified-citations — ground LLM citations to source documents.

Usage::

    from verified_citations import CitationVerifier, extract_references

    verifier = CitationVerifier({"contract.pdf": contract_text})
    refs = extract_references(llm_answer)
    report = verifier.verify_all(list(refs.values()))
    print(f"grounding rate: {report.grounding_rate:.0%}")
"""
from verified_citations.matcher import (
    CitationVerifier,
    Match,
    VerificationReport,
    extract_references,
    STOPWORDS_IT,
    STOPWORDS_EN,
)

__all__ = [
    "CitationVerifier", "Match", "VerificationReport",
    "extract_references", "STOPWORDS_IT", "STOPWORDS_EN",
]
__version__ = "0.1.0"
