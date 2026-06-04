# verified-citations

**Don't trust LLM citations. Verify them.**

When you ask an LLM to answer from a set of documents and cite its sources,
three things can happen to each citation:

1. It quotes a passage **verbatim** — great.
2. It **paraphrases** the passage — fine, but exact matching would reject it.
3. It **invents** the passage — a hallucination wearing the uniform of a
   citation. This is the dangerous one, because it *looks* trustworthy.

`verified-citations` is a tiny, dependency-free library that checks each
claimed passage against your actual sources using a cascade of three
strategies, from strictest to most tolerant:

| # | Strategy | Accepts | Confidence |
|---|---|---|---|
| 1 | `long-substring` | first 60 chars verbatim in a source | 1.0 |
| 2 | `short-substring` | first 30 chars verbatim (paraphrased tail) | 1.0 |
| 3 | `keyword-overlap` | ≥60% of significant keywords in one source | overlap ratio |

Anything that fails all three is flagged **unverified** — and should never
be shown to your users as a citation.

Extracted from the citation-grounding layer of [LEKTON.AI](https://www.lekton.ai)
document-intelligence products, where it runs in production on legal and
compliance dossiers (which is also why Italian stopwords ship by default,
alongside English).

## Install

```bash
pip install verified-citations   # zero runtime dependencies
```

## Usage

```python
from verified_citations import CitationVerifier, extract_references

sources = {
    "contract.pdf": open("contract.txt").read(),
    "annex_a.pdf": open("annex_a.txt").read(),
}

verifier = CitationVerifier(sources)

# 1. Prompt your LLM to append its supporting passages as:
#    REF 1: [verbatim passage]
#    REF 2: [verbatim passage]
refs = extract_references(llm_answer)

# 2. Verify them
report = verifier.verify_all(list(refs.values()))

for m in report.verified:
    print(f"  OK  [{m.strategy} {m.confidence}] {m.source}: {m.passage[:60]}…")
for p in report.unverified:
    print(f"  HALLUCINATED → drop: {p[:60]}…")

print(f"Grounding rate: {report.grounding_rate:.0%}")
```

`CitationVerifier` is format-agnostic: if you don't use the `REF n:`
convention, just call `verifier.verify(passage)` on whatever passages your
pipeline produces.

## Tuning

```python
CitationVerifier(
    sources,
    stopwords=my_stopwords,    # default: Italian + English
    min_keywords=3,            # min significant words for strategy 3
    min_keyword_ratio=0.6,     # min overlap to accept
)
```

## Design notes

- **Strictest strategy wins.** A verbatim match is reported as such; the
  keyword strategy only runs when substring matching fails, and its
  confidence is the actual overlap ratio — surface it in your UI.
- **Normalization, not fuzziness.** Lowercasing and whitespace collapsing
  only. Fuzzy edit-distance matching is deliberately avoided: it converts
  hallucinations into matches.
- **Zero dependencies.** Standard library only.

## License

MIT — see [LICENSE](LICENSE).
