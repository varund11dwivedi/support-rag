"""Answer support questions from retrieved context - or refuse.

The refusal is the product. A support bot that invents a refund window is worse
than one that says "I don't know, here's a human" - the first creates a
liability, the second creates a ticket.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .store import Hit, Store

SYSTEM = """You answer customer support questions using ONLY the context below.
Rules:
- If the context does not contain the answer, reply exactly: INSUFFICIENT_CONTEXT
- Never invent policy, prices, timeframes, or contact details.
- Cite the section you used, in square brackets, e.g. [refunds#Eligibility].
- Be brief and direct.

CONTEXT:
{context}

QUESTION: {question}"""

REFUSAL = "INSUFFICIENT_CONTEXT"


@dataclass
class Answer:
    question: str
    text: str | None
    citations: list[str] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list)
    answered: bool = True
    reason: str = ""

    def as_dict(self) -> dict:
        return {"question": self.question, "answered": self.answered,
                "answer": self.text, "citations": self.citations,
                "reason": self.reason,
                "retrieved": [{"citation": h.chunk.citation, "score": h.score}
                              for h in self.hits]}


class SupportBot:
    """`complete` is any callable(prompt) -> str. Retrieval gates the model:
    if nothing relevant comes back we never spend a token."""

    def __init__(self, store: Store, complete: Callable[[str], str] | None = None,
                 min_score: float = 0.10, k: int = 3):
        self.store = store
        self.complete = complete
        self.min_score = min_score
        self.k = k

    def ask(self, question: str) -> Answer:
        hits = self.store.search(question, k=self.k)
        strong = [h for h in hits if h.score >= self.min_score]

        if not strong:
            return Answer(question, None, hits=hits, answered=False,
                          reason=f"nothing in the knowledge base scored above "
                                 f"{self.min_score:.2f}")

        if self.complete is None:                 # retrieval-only mode
            return Answer(question, strong[0].chunk.text,
                          citations=[h.chunk.citation for h in strong],
                          hits=strong, reason="retrieval-only (no model wired)")

        context = "\n\n".join(f"[{h.chunk.citation}]\n{h.chunk.text}"
                              for h in strong)
        out = self.complete(SYSTEM.format(context=context, question=question)).strip()

        if REFUSAL in out:
            return Answer(question, None, hits=strong, answered=False,
                          reason="model judged the context insufficient")

        cited = [h.chunk.citation for h in strong if h.chunk.citation in out]
        if not cited:
            return Answer(question, None, hits=strong, answered=False,
                          reason="answer cited no retrieved source; refusing "
                                 "rather than serving an ungrounded claim")
        return Answer(question, out, citations=cited, hits=strong)
