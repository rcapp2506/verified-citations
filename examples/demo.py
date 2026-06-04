"""End-to-end demo with a simulated LLM answer over two fake sources."""
from verified_citations import CitationVerifier, extract_references

sources = {
    "contratto_fornitura.txt": """
        Art. 7 - Il fornitore garantisce la consegna dei materiali entro
        trenta giorni dalla ricezione dell'ordine. In caso di ritardo si
        applica una penale dello 0,5% per ogni settimana di ritardo.
    """,
    "verbale_cda.txt": """
        Il Consiglio delibera all'unanimità di approvare il budget 2026
        e conferisce mandato all'amministratore delegato di sottoscrivere
        il contratto di fornitura con il partner selezionato.
    """,
}

llm_answer = """
Il contratto prevede la consegna entro 30 giorni [1] e il CdA ha approvato
il budget conferendo mandato all'AD [2]. Inoltre il fornitore offre una
garanzia decennale sui materiali [3].

REF 1: [il fornitore garantisce la consegna dei materiali entro trenta giorni dalla ricezione dell'ordine]
REF 2: [il consiglio delibera all'unanimità di approvare il budget 2026]
REF 3: [il fornitore offre una garanzia decennale su tutti i materiali consegnati]
"""

verifier = CitationVerifier(sources)
refs = extract_references(llm_answer)
report = verifier.verify_all(list(refs.values()))

print("Verified:")
for m in report.verified:
    print(f"  [{m.strategy}, conf={m.confidence}] {m.source}")
    print(f"    «{m.passage[:70]}…»")

print("\nUnverified (hallucinated — must be dropped):")
for p in report.unverified:
    print(f"    «{p[:70]}…»")

print(f"\nGrounding rate: {report.grounding_rate:.0%}")
