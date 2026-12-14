"""Build labeled examples and a separate evaluation cache from LongMemEval-S."""

import hashlib
import json
import random
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

from memory import features

URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json"
SHA256 = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"


def split(records):
    eligible = [q for q in records if not q["question_id"].endswith("_abs")]
    random.Random(42).shuffle(eligible)
    test = eligible[100:]
    held_out = {sid for q in test for sid in q["answer_session_ids"]}
    support = [
        q for q in eligible[:100] if held_out.isdisjoint(q["answer_session_ids"])
    ]
    return support, test


def table(records):
    rows = []
    labels = []
    sizes = []
    for q in records:
        ids = q["haystack_session_ids"]
        gold = set(q["answer_session_ids"])
        assert gold and gold.issubset(ids) and len(ids) == len(q["haystack_sessions"])
        rows.append(features(q["question"], q["haystack_sessions"]))
        labels.extend(int(sid in gold) for sid in ids)
        sizes.append(len(ids))
    return np.vstack(rows), np.array(labels), np.array(sizes)


if __name__ == "__main__":
    path = Path("data/history.json")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        urlretrieve(URL, path)
    if hashlib.file_digest(path.open("rb"), "sha256").hexdigest() != SHA256:
        raise ValueError("Unexpected dataset checksum")
    support, test = split(json.loads(path.read_bytes()))
    x, y, _ = table(support)
    # Keep every positive plus a random sample of distractors for compact ICL.
    keep = np.flatnonzero(y).tolist() + random.Random(42).sample(
        np.flatnonzero(y == 0).tolist(), 600
    )
    random.Random(42).shuffle(keep)
    np.savez("data/examples.npz", x=x[keep], y=y[keep])
    print(
        len(support),
        "support questions,",
        len(keep),
        "rows,",
        sum(y),
        "positives",
        flush=True,
    )
    x, y, sizes = table(test)
    np.savez("data/test.npz", x=x, y=y, sizes=sizes)
    print(len(test), "test questions,", len(x), "sessions,", sum(y), "positives")
