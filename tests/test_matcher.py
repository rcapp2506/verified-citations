from verified_citations import CitationVerifier, extract_references

SOURCES = {
    "doc_a.txt": (
        "Il fornitore garantisce la consegna dei materiali entro trenta "
        "giorni dalla ricezione dell'ordine di acquisto da parte del cliente."
    ),
    "doc_b.txt": (
        "The board unanimously approved the 2026 budget and authorized the "
        "CEO to sign the supply agreement with the selected partner."
    ),
}


def test_long_substring_match():
    v = CitationVerifier(SOURCES)
    m = v.verify(
        "Il fornitore garantisce la consegna dei materiali entro trenta giorni dalla ricezione"
    )
    assert m and m.strategy == "long-substring" and m.source == "doc_a.txt"


def test_short_substring_match_with_paraphrased_tail():
    v = CitationVerifier(SOURCES)
    m = v.verify("The board unanimously approved the budget for next year, says the document")
    assert m and m.strategy == "short-substring" and m.source == "doc_b.txt"


def test_keyword_overlap_match():
    v = CitationVerifier(SOURCES)
    m = v.verify("consegna materiali garantita dal fornitore entro trenta giorni")
    assert m and m.strategy == "keyword-overlap" and m.source == "doc_a.txt"
    assert 0.6 <= m.confidence <= 1.0


def test_hallucination_rejected():
    v = CitationVerifier(SOURCES)
    assert v.verify("garanzia decennale offerta su tutti gli impianti fotovoltaici") is None


def test_verify_all_and_grounding_rate():
    v = CitationVerifier(SOURCES)
    report = v.verify_all([
        "Il fornitore garantisce la consegna dei materiali entro trenta giorni dalla ricezione",
        "qualcosa di completamente inventato senza riscontro documentale alcuno",
    ])
    assert len(report.verified) == 1
    assert len(report.unverified) == 1
    assert report.grounding_rate == 0.5


def test_extract_references():
    answer = "Claim [1] and claim [2].\n\nREF 1: [first passage here]\nREF 2: [second passage here]"
    refs = extract_references(answer)
    assert refs == {"1": "first passage here", "2": "second passage here"}
