"""Compare full-history rankings on the same held-out questions."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from memory import Memory


def metrics(scores, labels, sizes):
    hits = []
    start = 0
    for size in sizes:
        part = slice(start, start + size)
        order = np.argsort(-scores[part], kind="stable")
        ranked = labels[part][order]
        hits.append(
            [
                ranked[:5].sum() / ranked.sum(),
                float(ranked[:5].sum() == ranked.sum()),
                1 / (np.flatnonzero(ranked)[0] + 1),
            ]
        )
        start += size
    assert start == len(scores) == len(labels)
    return dict(
        zip(["recall@5", "all@5", "mrr"], np.mean(hits, axis=0).round(6).tolist())
    )


def evaluate(checkpoint):
    with np.load("data/test.npz") as data:
        rows, labels, sizes = data["x"], data["y"], data["sizes"]
    memory = Memory(checkpoint, "data/examples.npz")
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    lr.fit(memory.x, memory.y)
    results = {
        "BM25": metrics(rows[:, 0], labels, sizes),
        "Logistic regression": metrics(lr.predict_proba(rows)[:, 1], labels, sizes),
    }
    print(results, flush=True)
    start = time.monotonic()
    batches = []
    for i in range(0, len(rows), 512):
        batches.append(memory.score(rows[i : i + 512]))
        print(
            f"{min(i + 512, len(rows))}/{len(rows)} in {time.monotonic() - start:.1f}s, peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB",
            flush=True,
        )
    results["LimiX-2"] = metrics(np.concatenate(batches), labels, sizes)
    report = {
        "questions": len(sizes),
        "sessions": len(rows),
        "examples": len(memory.y),
        "scores": results,
    }
    print(report)
    Path("results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    evaluate(parser.parse_args().checkpoint)
