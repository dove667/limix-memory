"""Inspect a held-out question or search a local JSON conversation archive."""

import argparse
import json
import re
from pathlib import Path
from textwrap import shorten

from memory import Memory, tokens
from prepare import split


def preview(question, session):
    # Pick an excerpt for display only. Ranking always uses the full session.
    terms = set(tokens(question))
    excerpts = (
        (turn["role"], sentence)
        for turn in session
        for sentence in re.split(r"(?<=[.!?])\s+", turn["content"])
    )
    role, sentence = max(
        excerpts,
        key=lambda item: len(terms.intersection(tokens(item[1]))),
        default=("system", "Empty session"),
    )
    return shorten(role + " — " + sentence, width=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--case", type=int, default=0)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--query")
    args = parser.parse_args()
    if args.archive:
        if not args.query:
            parser.error("--archive requires --query")
        sessions = json.loads(args.archive.read_text())
        question = args.query
        evidence = None
    else:
        if args.query:
            parser.error("supply --archive with --query")
        _, test = split(json.loads(Path("data/history.json").read_bytes()))
        case = test[args.case]
        sessions = case["haystack_sessions"]
        question = case["question"]
        evidence = {
            i
            for i, sid in enumerate(case["haystack_session_ids"])
            if sid in case["answer_session_ids"]
        }

    memory = Memory(args.checkpoint, "data/examples.npz")
    ranked = memory.recall(question, sessions)
    indices = {id(session): i for i, session in enumerate(sessions)}
    print(f"\n{question}\nSearched {len(sessions)} sessions.\n")
    for session, score in ranked:
        i = indices[id(session)]
        mark = " [evidence]" if evidence and i in evidence else ""
        date = "" if args.archive else "  " + case["haystack_dates"][i]
        print(
            f"{score:.3f}  Session {i + 1}{date}{mark}\n       {preview(question, session)}"
        )
    if evidence:
        print("Evidence sessions:", sorted(i + 1 for i in evidence))


if __name__ == "__main__":
    main()
