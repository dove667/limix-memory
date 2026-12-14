"""Score every conversation in a user's memory against one question."""

import itertools
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def tokens(text):
    return [
        w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in ENGLISH_STOP_WORDS
    ]


def bm25(query, documents):
    """Robertson BM25 with positive IDF, k1=1.5 and b=0.75."""
    lengths = np.array([len(doc) for doc in documents])
    norm = 1.5 * (0.25 + 0.75 * lengths / max(1, lengths.mean()))
    scores = np.zeros(len(documents))
    counts = [Counter(doc) for doc in documents]
    for word in set(query):
        tf = np.array([doc[word] for doc in counts])
        df = np.count_nonzero(tf)
        scores += math.log((len(documents) + 1) / (df + 0.5)) * tf * 2.5 / (tf + norm)
    return scores


def features(question, sessions):
    """Rows follow the input order. Only role and text are observable."""
    query = tokens(question)
    turns = [
        [(turn["role"], tokens(turn["content"])) for turn in session]
        for session in sessions
    ]
    docs = [[word for _, turn in session for word in turn] for session in turns]
    users = [
        [word for role, turn in session if role == "user" for word in turn]
        for session in turns
    ]
    full = bm25(query, docs)
    user = bm25(query, users)
    terms = set(query)
    pairs = set(itertools.pairwise(query))

    def overlap(words):
        hits = len(terms.intersection(words))
        return (
            hits / max(1, len(terms)),
            hits / max(1, len(set(words))) ** 0.5,
            len(pairs.intersection(itertools.pairwise(words))) / max(1, len(pairs)),
        )

    rows = []
    for i, session in enumerate(turns):
        row = [full[i], user[i], *overlap(docs[i]), *overlap(users[i])]
        for role in ("user", "assistant"):
            matches = [overlap(words) for speaker, words in session if speaker == role]
            row.extend(np.max(matches or [(0, 0, 0)], axis=0))
        rows.append(row)
    return np.array(rows, dtype=np.float32)


class Memory:
    def __init__(self, checkpoint, examples):
        import ldm_limix
        import torch

        config = (
            Path(ldm_limix.__file__).parent / "config/cls_default_noretrieval_v2.json"
        )
        self.model = ldm_limix.LimiXPredictor(
            device=torch.device("cuda"),
            model_path=str(checkpoint),
            inference_config=str(config),
        )
        with np.load(examples) as data:
            self.x, self.y = data["x"], data["y"]

    def score(self, rows):
        scores = np.asarray(
            self.model.predict(self.x, self.y, rows, task_type="Classification")
        )
        if scores.shape != (len(rows), 2) or not np.isfinite(scores).all():
            raise ValueError("Invalid LimiX scores")
        return scores[:, 1]

    def recall(self, question, sessions, k=5):
        if not sessions or k <= 0:
            return []
        scores = self.score(features(question, sessions))
        return [
            (sessions[i], float(scores[i]))
            for i in np.argsort(-scores, kind="stable")[:k]
        ]
