"""support-rag: ask the knowledge base a question."""
import argparse
import json
import sys

from supportrag import Store, SupportBot


def main(argv=None):
    ap = argparse.ArgumentParser(prog="support-rag")
    ap.add_argument("question")
    ap.add_argument("--kb", default="kb")
    ap.add_argument("--min-score", type=float, default=0.10)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    bot = SupportBot(Store.from_dir(args.kb), min_score=args.min_score)
    a = bot.ask(args.question)

    if args.json:
        print(json.dumps(a.as_dict(), indent=2))
    elif a.answered:
        print(a.text)
        print("\nsources: " + ", ".join(a.citations))
    else:
        print("No confident answer - escalating to a human.")
        print(f"reason: {a.reason}")
        if a.hits:
            print("closest matches: " +
                  ", ".join(f"{h.chunk.citation} ({h.score:.2f})" for h in a.hits))
    return 0 if a.answered else 2


if __name__ == "__main__":
    sys.exit(main())
