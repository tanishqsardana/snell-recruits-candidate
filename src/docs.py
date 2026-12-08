"""Loading and searching the docs snapshot.

Scaffolding, not a design statement. Chunking a markdown tree and doing TF-IDF
search is an evening you shouldn't have to spend, so it's here. Swap any of it
out the moment you have a better idea — embeddings, BM25, a different chunk
boundary, whatever the design calls for.
"""

from __future__ import annotations

import math
import pathlib
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

MAX_CHUNK_CHARS = 3500
TOKEN = re.compile(r"[a-z_][a-z0-9_]{2,}")

# Words too common in this corpus to carry any signal.
STOPWORDS = frozenset(
    """a an and are as at be but by can do does for from get got has have how i
    if in into is it its me my no not of on or our so than that the their them
    then there these they this to up us use used using want was we what when
    where which who why will with would you your
    langgraph graph node nodes state""".split()
)


@dataclass(frozen=True)
class Chunk:
    """One retrievable slice of the snapshot."""

    path: str
    heading: str
    text: str
    #: 1-based line of the file on which ``text`` starts. Not used by search.
    line: int = 0

    @property
    def citation(self) -> str:
        return f"{self.path}#{self.heading}" if self.heading else self.path


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


def load_docs(docs_dir: pathlib.Path) -> list[Chunk]:
    """Split every markdown page in the snapshot on its H2 headings."""
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.rglob("*.md")):
        rel = str(path.relative_to(docs_dir))
        heading = ""
        buf: list[str] = []
        buf_line = 1  # line number of buf[0]

        def flush() -> None:
            joined = "\n".join(buf)
            body = joined.strip()
            if not body:
                return
            lead = len(joined) - len(joined.lstrip())
            first = buf_line + joined[:lead].count("\n")
            for i in range(0, len(body), MAX_CHUNK_CHARS):
                chunks.append(
                    Chunk(rel, heading, body[i : i + MAX_CHUNK_CHARS], first + body[:i].count("\n"))
                )

        for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
            if line.startswith("## "):
                flush()
                heading = line[3:].strip()
                buf = [line]
                buf_line = number
            else:
                buf.append(line)
        flush()
    return chunks


def _terms(text: str) -> list[str]:
    """Unigrams plus adjacent-token bigrams, so `stream_mode updates` can match as a phrase."""
    toks = tokenize(text)
    return toks + [f"{x} {y}" for x, y in zip(toks, toks[1:])]


def _weights(terms: list[str], idf: dict[str, float]) -> dict[str, float]:
    """Sublinear tf * idf, L2-normalised. Terms the index has never seen are dropped."""
    w = {t: (1 + math.log(n)) * idf[t] for t, n in Counter(terms).items() if t in idf}
    norm = math.sqrt(sum(v * v for v in w.values()))
    return {t: v / norm for t, v in w.items()} if norm else {}


class TfidfIndex:
    """TF-IDF over a fixed list of chunks. Build once, search many times."""

    def __init__(self, chunks: Iterable[Chunk]) -> None:
        self.chunks = list(chunks)
        per_chunk = [_terms(c.text) for c in self.chunks]
        n = len(per_chunk)
        df = Counter(t for terms in per_chunk for t in set(terms))
        # Smoothed idf: rare terms count for more, and no term gets a zero weight.
        self.idf = {t: math.log((1 + n) / (1 + d)) + 1 for t, d in df.items()}
        self.postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for i, terms in enumerate(per_chunk):
            for t, w in _weights(terms, self.idf).items():
                self.postings[t].append((i, w))

    def search(self, query: str, k: int = 3) -> list[tuple[float, Chunk]]:
        """Top-k `(score, chunk)` by cosine similarity, best first. Scores are in [0, 1]."""
        scores: dict[int, float] = defaultdict(float)
        for t, qw in _weights(_terms(query), self.idf).items():
            for i, dw in self.postings.get(t, ()):
                scores[i] += qw * dw
        ranked = sorted(scores.items(), key=lambda s: (-s[1], s[0]))
        return [(score, self.chunks[i]) for i, score in ranked[:k]]


_index_cache: tuple[object, TfidfIndex] | None = None


def tfidf_search(query: str, chunks: list[Chunk], k: int = 3) -> list[tuple[float, Chunk]]:
    """TF-IDF cosine search returning `(score, chunk)` pairs, best first.

    The score is comparable across queries (0 = no shared terms, 1 = identical),
    so it can be logged or thresholded. It measures shared vocabulary, not whether
    the chunk answers the question. The index is built on first use and reused
    while the same `chunks` list is passed in.
    """
    global _index_cache
    if _index_cache is None or _index_cache[0] is not chunks:
        _index_cache = (chunks, TfidfIndex(chunks))
    return _index_cache[1].search(query, k)


def thread_text(thread: dict) -> str:
    """Flatten a thread into one searchable / promptable string."""
    parts = [thread["title"]]
    parts += [f"{c['author']}: {c['body']}" for c in thread["comments"]]
    return "\n\n".join(parts)
