from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """In-memory Okapi BM25 inverted-stats index with non-negative IDF."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0.0 or not math.isfinite(k1):
            raise ValueError(f"k1 must be a finite non-negative number, got {k1!r}")
        if not (0.0 <= b <= 1.0) or not math.isfinite(b):
            raise ValueError(f"b must be between 0 and 1, got {b!r}")
        self.k1 = k1
        self.b = b
        self._term_freqs: dict[str, Counter[str]] = {}
        self._doc_lengths: dict[str, int] = {}
        self._doc_freqs: Counter[str] = Counter()
        self._total_length = 0

    def __len__(self) -> int:
        return len(self._term_freqs)

    def add(self, doc_id: str, text: str) -> None:
        if doc_id in self._term_freqs:
            old_tf = self._term_freqs.pop(doc_id)
            self._total_length -= self._doc_lengths.pop(doc_id)
            for term in old_tf:
                self._doc_freqs[term] -= 1
                if self._doc_freqs[term] == 0:
                    del self._doc_freqs[term]

        tokens = tokenize(text)
        tf = Counter(tokens)
        doc_len = len(tokens)
        self._term_freqs[doc_id] = tf
        self._doc_lengths[doc_id] = doc_len
        self._total_length += doc_len
        for term in tf:
            self._doc_freqs[term] += 1

    def idf(self, term: str) -> float:
        n = len(self._term_freqs)
        if n == 0:
            return 0.0
        df = self._doc_freqs.get(term, 0)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        if top_k <= 0 or not self._term_freqs:
            return []

        query_terms = tokenize(query)
        if not query_terms:
            return []

        avgdl = self._total_length / len(self._term_freqs)
        if avgdl == 0.0:
            return []

        term_idfs = {term: self.idf(term) for term in query_terms}
        scored: list[tuple[str, float]] = []

        for doc_id, tf in self._term_freqs.items():
            dl = self._doc_lengths[doc_id]
            norm = self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
            score = 0.0
            for term in query_terms:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                score += term_idfs[term] * (freq * (self.k1 + 1.0)) / (freq + norm)
            if score > 0.0:
                scored.append((doc_id, score))

        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]
