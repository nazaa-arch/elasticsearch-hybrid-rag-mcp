"""BM25 lexical tokenizer and scoring engine (stdlib-only)."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

_WORD_RE = re.compile(r"[a-z0-9]+")

DEFAULT_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "he",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
    }
)


def tokenize(text: str, remove_stopwords: bool = True) -> List[str]:
    """Lowercase alphanumeric tokenizer with optional stopword removal."""
    tokens = _WORD_RE.findall(text.lower())
    if remove_stopwords:
        return [t for t in tokens if t not in DEFAULT_STOPWORDS]
    return tokens


@dataclass(frozen=True)
class BM25Hit:
    doc_id: str
    score: float


class BM25Index:
    """Okapi BM25 inverted index with incremental add/remove support."""

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        if k1 < 0:
            raise ValueError("k1 must be non-negative")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be in [0.0, 1.0]")
        self.k1 = k1
        self.b = b
        self._doc_term_freqs: Dict[str, Counter[str]] = {}
        self._doc_lengths: Dict[str, int] = {}
        self._postings: Dict[str, Dict[str, int]] = {}
        self._total_length: int = 0

    def __len__(self) -> int:
        return len(self._doc_lengths)

    @property
    def avg_doc_length(self) -> float:
        if not self._doc_lengths:
            return 0.0
        return self._total_length / len(self._doc_lengths)

    def add(self, doc_id: str, text: str) -> None:
        """Index or replace a document in the BM25 index."""
        if doc_id in self._doc_lengths:
            self.remove(doc_id)

        tokens = tokenize(text)
        tf = Counter(tokens)
        doc_len = len(tokens)

        self._doc_term_freqs[doc_id] = tf
        self._doc_lengths[doc_id] = doc_len
        self._total_length += doc_len

        for term, freq in tf.items():
            self._postings.setdefault(term, {})[doc_id] = freq

    def remove(self, doc_id: str) -> bool:
        """Remove a document from the index. Returns True if present."""
        if doc_id not in self._doc_lengths:
            return False

        tf = self._doc_term_freqs.pop(doc_id)
        doc_len = self._doc_lengths.pop(doc_id)
        self._total_length -= doc_len

        for term in tf:
            posting = self._postings.get(term)
            if posting is not None:
                posting.pop(doc_id, None)
                if not posting:
                    del self._postings[term]
        return True

    def _idf(self, term: str) -> float:
        n_docs = len(self._doc_lengths)
        df = len(self._postings.get(term, ()))
        if n_docs == 0 or df == 0:
            return 0.0
        # Lucene / Elasticsearch BM25 IDF formula: ln(1 + (N - df + 0.5) / (df + 0.5))
        return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def search(
        self,
        query: str,
        top_k: int = 10,
        candidate_ids: Iterable[str] | None = None,
    ) -> List[BM25Hit]:
        """Score documents against query and return top_k sorted hits."""
        if top_k <= 0 or not self._doc_lengths:
            return []

        query_terms = tokenize(query)
        if not query_terms:
            return []

        allowed = set(candidate_ids) if candidate_ids is not None else None
        avg_dl = self.avg_doc_length or 1.0
        scores: Dict[str, float] = {}

        for term in query_terms:
            posting = self._postings.get(term)
            if not posting:
                continue
            idf = self._idf(term)
            for doc_id, tf in posting.items():
                if allowed is not None and doc_id not in allowed:
                    continue
                dl = self._doc_lengths[doc_id]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avg_dl))
                term_score = idf * ((tf * (self.k1 + 1.0)) / denom) if denom > 0 else 0.0
                scores[doc_id] = scores.get(doc_id, 0.0) + term_score

        ranked: Sequence[Tuple[str, float]] = sorted(
            scores.items(), key=lambda item: (-item[1], item[0])
        )[:top_k]
        return [BM25Hit(doc_id=doc_id, score=score) for doc_id, score in ranked]
