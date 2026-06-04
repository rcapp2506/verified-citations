"""Multi-strategy verification of LLM citations against source documents.

The problem: an LLM asked to cite its sources will sometimes paraphrase,
truncate, or — worst case — invent the supporting passage. Exact string
matching rejects honest paraphrases; no matching at all accepts
hallucinations.

The solution: a cascade of matching strategies, from strictest to most
tolerant, each tagged with the confidence it provides:

1. **long-substring**  — the first 60 chars of the claimed passage appear
   verbatim in a source. Confidence: exact.
2. **short-substring** — the first 30 chars appear verbatim (tolerates
   paraphrased endings). Confidence: high.
3. **keyword-overlap** — at least ``min_keywords`` significant words of the
   passage (stopwords removed) appear in a single source. Confidence:
   proportional to overlap.

A claim that fails all three strategies is **unverified** and should not be
presented to the user as a citation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# Frequent stopwords ignored by the keyword strategy.
STOPWORDS_IT = {
    "il", "lo", "la", "i", "gli", "le", "un", "una", "uno",
    "di", "del", "della", "dei", "delle", "dello", "degli",
    "a", "al", "alla", "ai", "alle", "allo", "agli",
    "da", "dal", "dalla", "dai", "dalle", "dallo", "dagli",
    "in", "nel", "nella", "nei", "nelle", "nello", "negli",
    "con", "su", "sul", "sulla", "sui", "sulle", "sullo",
    "per", "tra", "fra", "che", "non", "è", "e", "o",
    "si", "se", "come", "anche", "più", "sono", "ha", "hanno",
    "questo", "questa", "questi", "queste", "quello", "quella",
}
STOPWORDS_EN = {
    "the", "a", "an", "of", "to", "in", "on", "at", "by", "for",
    "and", "or", "but", "not", "is", "are", "was", "were", "be",
    "this", "that", "these", "those", "it", "its", "as", "with",
    "from", "have", "has", "had", "they", "their", "we", "our",
}
DEFAULT_STOPWORDS = STOPWORDS_IT | STOPWORDS_EN

LONG_PREFIX = 60
SHORT_PREFIX = 30


@dataclass
class Match:
    """The result of verifying one claimed passage."""

    source: str          # source identifier (e.g. filename)
    strategy: str        # "long-substring" | "short-substring" | "keyword-overlap"
    confidence: float    # 1.0 for substring strategies, overlap ratio otherwise
    passage: str         # the (normalized) claimed passage


@dataclass
class VerificationReport:
    """Aggregate outcome over a batch of claimed passages."""

    verified: list[Match] = field(default_factory=list)
    unverified: list[str] = field(default_factory=list)

    @property
    def grounding_rate(self) -> float:
        total = len(self.verified) + len(self.unverified)
        return len(self.verified) / total if total else 1.0


def _normalize(text: str) -> str:
    text = text.lower().replace("\n", " ")
    return re.sub(r"\s{2,}", " ", text).strip()


class CitationVerifier:
    """Verify claimed passages against a corpus of named sources.

    Example::

        verifier = CitationVerifier({
            "contract.pdf": contract_text,
            "report.docx": report_text,
        })
        match = verifier.verify("the supplier shall indemnify the buyer…")
        if match is None:
            ...  # hallucinated citation: drop it
    """

    def __init__(
        self,
        sources: dict[str, str],
        *,
        stopwords: set[str] | None = None,
        min_keywords: int = 3,
        min_keyword_ratio: float = 0.6,
    ) -> None:
        self._sources = {name: _normalize(text) for name, text in sources.items()}
        self._stopwords = DEFAULT_STOPWORDS if stopwords is None else stopwords
        self._min_keywords = min_keywords
        self._min_keyword_ratio = min_keyword_ratio

    # ── public API ────────────────────────────────────────────────────────

    def verify(self, passage: str) -> Match | None:
        """Return the best Match for a claimed passage, or None."""
        clean = _normalize(passage)
        if not clean:
            return None

        # Strategy 1 — long verbatim prefix
        prefix = clean[:LONG_PREFIX]
        if len(prefix) >= LONG_PREFIX:
            for name, text in self._sources.items():
                if prefix in text:
                    return Match(name, "long-substring", 1.0, clean)

        # Strategy 2 — short verbatim prefix (tolerates paraphrased tail)
        prefix = clean[:SHORT_PREFIX]
        if len(prefix) >= SHORT_PREFIX:
            for name, text in self._sources.items():
                if prefix in text:
                    return Match(name, "short-substring", 1.0, clean)

        # Strategy 3 — significant-keyword overlap within a single source
        keywords = [
            w for w in re.findall(r"\w+", clean)
            if len(w) > 2 and w not in self._stopwords
        ]
        if len(keywords) >= self._min_keywords:
            best: Match | None = None
            for name, text in self._sources.items():
                hits = sum(1 for w in keywords if w in text)
                ratio = hits / len(keywords)
                if ratio >= self._min_keyword_ratio and (best is None or ratio > best.confidence):
                    best = Match(name, "keyword-overlap", round(ratio, 3), clean)
            if best:
                return best

        return None

    def verify_all(self, passages: list[str]) -> VerificationReport:
        """Verify a batch of passages and return an aggregate report."""
        report = VerificationReport()
        for p in passages:
            match = self.verify(p)
            if match:
                report.verified.append(match)
            else:
                report.unverified.append(p)
        return report


# ── convenience parser for a common LLM citation format ───────────────────

REF_PATTERN = re.compile(r"REF\s*(\d+):\s*\[?(.*?)\]?(?=\nREF\s*\d+:|\n\n|$)", re.DOTALL)


def extract_references(llm_answer: str) -> dict[str, str]:
    """Parse ``REF n: [passage]`` blocks from an LLM answer.

    This matches the convention of prompting the model to list, after its
    answer, the verbatim passages supporting each claim::

        ... answer text [1] ... more text [2] ...

        REF 1: [exact supporting passage from a source]
        REF 2: [exact supporting passage from a source]

    Returns a mapping ``{"1": "passage", "2": "passage"}``.
    """
    return {
        num.strip(): passage.strip()
        for num, passage in REF_PATTERN.findall(llm_answer)
        if passage.strip()
    }
