# support-rag

A customer-support answerer that **refuses when it doesn't know**, and cites
the section it used when it does.

```bash
python cli.py "how long do refunds take?"
```
```
Refunds are issued to the original payment method within 5 to 7 business days
of us receiving the returned item. Bank processing can add a further 3 days.

sources: refunds#Timing
```

```bash
python cli.py "do you offer corporate pension advice?"      # exit code 2
```
```
No confident answer - escalating to a human.
reason: nothing in the knowledge base scored above 0.10
```

## Three places it declines

A support bot that invents a refund window is worse than one that escalates:
the first is a liability, the second is a ticket. So there are three gates
between a question and an answer.

1. **Retrieval floor** - if nothing in the KB scores above `min_score`, the
   model is never called. No tokens spent on questions the KB can't answer.
2. **Model refusal** - the prompt instructs `INSUFFICIENT_CONTEXT` when the
   retrieved text doesn't cover the question, and that verdict is honoured.
3. **Citation check** - if the answer doesn't reference a section that was
   actually retrieved, it's rejected. A fluent, confident, ungrounded answer is
   the exact failure this exists to catch, and it's the one that reads best to
   a casual eye.

## Why TF-IDF and not embeddings

A support KB is usually a few hundred documents. At that size lexical retrieval
is competitive, free, instant, and - most importantly - inspectable: you can
see precisely which terms caused a chunk to surface. Embeddings are a real
upgrade for paraphrase-heavy corpora; add them when you have a failing eval
that says so, not by default. The `Store` interface is one class to swap.

Chunking splits on markdown headings, which is what makes `refunds#Eligibility`
a citation instead of "the docs".

## Wiring a model

```python
from supportrag import Store, SupportBot
import anthropic

client = anthropic.Anthropic()
def complete(prompt: str) -> str:
    r = client.messages.create(model="claude-sonnet-4-5", max_tokens=500,
                               messages=[{"role": "user", "content": prompt}])
    return r.content[0].text

bot = SupportBot(Store.from_dir("kb"), complete=complete)
print(bot.ask("can I return a personalised item?").as_dict())
```

Without `complete` it runs retrieval-only, which is a useful mode for tuning
`min_score` against real questions before you spend anything on inference.

`python -m pytest tests/` (11 tests) / MIT.
