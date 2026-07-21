"""Chunking and retrieval over a knowledge base.

TF-IDF with cosine similarity, implemented directly. Not because embeddings
are wrong - because a support KB is usually a few hundred documents, and at
that size lexical retrieval is competitive, free, instant, and debuggable. You
can see exactly why a chunk was retrieved. Swap in embeddings when you have
evidence you need them, not before.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

TOKEN = re.compile(r"[a-z0-9]+")
STOP = {"the", "a", "an", "of", "to", "and", "or", "is", "are", "in", "on",
        "for", "it", "this", "that", "with", "you", "your", "we", "our",
        "can", "do", "does", "how", "what", "i", "my", "be", "as", "at", "if"}


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


@dataclass
class Chunk:
    doc: str
    section: str
    text: str
    idx: int

    @property
    def citation(self) -> str:
        return f"{self.doc}#{self.section}" if self.section else self.doc


@dataclass
class Hit:
    chunk: Chunk
    score: float


def chunk_markdown(text: str, doc: str, max_chars: int = 600) -> list[Chunk]:
    """Split on headings, then on length. Headings become citations, which is
    why the answer can say 'Refunds#Eligibility' instead of 'the docs'."""
    chunks, section, buf, idx = [], "", [], 0
    def flush():
        nonlocal buf, idx
        body = "\n".join(buf).strip()
        if body:
            chunks.append(Chunk(doc=doc, section=section, text=body, idx=idx))
            idx += 1
        buf = []

    for line in text.splitlines():
        if line.startswith("#"):
            flush()
            section = line.lstrip("#").strip()
        else:
            buf.append(line)
            if sum(len(b) for b in buf) > max_chars:
                flush()
    flush()
    return chunks


class Store:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self._tf = [Counter(tokenize(c.text + " " + c.section)) for c in chunks]
        df = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = max(len(chunks), 1)
        self._idf = {t: math.log(1 + n / (1 + d)) for t, d in df.items()}
        self._norms = [self._norm(tf) for tf in self._tf]

    def _weight(self, tf: Counter, term: str) -> float:
        return (1 + math.log(tf[term])) * self._idf.get(term, 0.0) if tf[term] else 0.0

    def _norm(self, tf: Counter) -> float:
        return math.sqrt(sum(self._weight(tf, t) ** 2 for t in tf)) or 1.0

    def search(self, query: str, k: int = 3) -> list[Hit]:
        q = Counter(tokenize(query))
        if not q:
            return []
        qnorm = math.sqrt(sum((self._idf.get(t, 0.0) * (1 + math.log(c))) ** 2
                              for t, c in q.items())) or 1.0
        hits = []
        for i, tf in enumerate(self._tf):
            dot = sum(self._weight(tf, t) * self._idf.get(t, 0.0) *
                      (1 + math.log(c)) for t, c in q.items())
            if dot > 0:
                hits.append(Hit(self.chunks[i], round(dot / (self._norms[i] * qnorm), 4)))
        return sorted(hits, key=lambda h: h.score, reverse=True)[:k]

    @classmethod
    def from_dir(cls, path: str | Path) -> "Store":
        chunks = []
        for p in sorted(Path(path).glob("*.md")):
            chunks.extend(chunk_markdown(p.read_text(), p.stem))
        return cls(chunks)
