from pathlib import Path

import pytest

from supportrag import REFUSAL, Store, SupportBot, chunk_markdown

KB = Path(__file__).parent.parent / "kb"


@pytest.fixture
def store():
    return Store.from_dir(KB)


def test_chunks_carry_section_citations(store):
    cites = {c.citation for c in store.chunks}
    assert "refunds#Timing" in cites
    assert "shipping#International" in cites


def test_retrieval_finds_the_right_section(store):
    top = store.search("how long do refunds take to arrive")[0]
    assert top.chunk.doc == "refunds"
    assert top.chunk.section == "Timing"


def test_retrieval_separates_topics(store):
    assert store.search("international shipping to canada")[0].chunk.doc == "shipping"
    assert store.search("reset my password")[0].chunk.doc == "accounts"


def test_offtopic_question_retrieves_nothing_strong(store):
    bot = SupportBot(store)
    a = bot.ask("do you offer corporate pension advice")
    assert not a.answered
    assert "knowledge base" in a.reason


def test_retrieval_only_mode_answers_with_citations(store):
    a = SupportBot(store).ask("how long does express delivery take")
    assert a.answered and a.citations


def test_model_refusal_is_respected(store):
    bot = SupportBot(store, complete=lambda p: REFUSAL)
    a = bot.ask("what is the refund window")
    assert not a.answered
    assert "insufficient" in a.reason


def test_uncited_answer_is_refused(store):
    """A fluent answer that cites nothing retrieved is exactly the failure
    mode this exists to prevent."""
    bot = SupportBot(store, complete=lambda p: "You can return items any time!")
    a = bot.ask("what is the refund window")
    assert not a.answered
    assert "cited no retrieved source" in a.reason


def test_grounded_answer_passes(store):
    bot = SupportBot(store,
                     complete=lambda p: "Within 30 days of delivery. [refunds#Eligibility]")
    a = bot.ask("what is the refund window")
    assert a.answered
    assert "refunds#Eligibility" in a.citations


def test_model_not_called_when_retrieval_is_empty(store):
    calls = []
    bot = SupportBot(store, complete=lambda p: calls.append(p) or "x")
    bot.ask("quantum chromodynamics tutoring rates")
    assert calls == []          # no tokens spent on an unanswerable question


def test_prompt_includes_context_and_rules(store):
    seen = {}
    bot = SupportBot(store, complete=lambda p: seen.setdefault("p", p) or
                     "yes [refunds#Timing]")
    bot.ask("how long do refunds take")
    assert "INSUFFICIENT_CONTEXT" in seen["p"]
    assert "5 to 7 business days" in seen["p"]


def test_chunk_markdown_splits_on_headings():
    cs = chunk_markdown("# A\nalpha text\n# B\nbeta text", "doc")
    assert [c.section for c in cs] == ["A", "B"]
