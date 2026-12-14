# LimiX Memory

An agent asks a question and gets back five past conversations. [LimiX-2](https://huggingface.co/stable-ai/LimiX-2) scores **every session** using labeled examples of what counted as evidence for other questions. BM25 provides one of the input signals. No initial top-k filter discards candidates.

## LongMemEval-S results

LimiX-2 ranked the first relevant session highest by mean reciprocal rank. Logistic regression retrieved the most evidence within five slots.

| Method | MRR ↑ | Recall@5 ↑ | All evidence in top 5 ↑ |
| --- | ---: | ---: | ---: |
| BM25 | 0.9070 | 91.15% | 82.43% |
| Logistic regression | 0.9111 | **93.17%** | **85.95%** |
| LimiX-2 | **0.9261** | 92.77% | 84.86% |

This local split of [LongMemEval](https://github.com/xiaowu0162/LongMemEval) covers 370 held-out questions and 17,700 candidate sessions (38–62 per question). Of 500 questions, 30 abstention cases were excluded and 100 questions supplied examples. These are retrieval metrics. No answer generator or judge was used.

Each question contributes equally. MRR averages the reciprocal rank of the first evidence session. Recall@5 averages the fraction of evidence sessions found in the first five. The last column counts a question as a success only when all its evidence fits in those five slots.

## A retrieval example

The first held-out question asks how long the user has kept up a daily tidying routine. Among 48 sessions, the two annotated conversations ranked first and second. Both started with a request for garage organization tips. The relevant detail appeared later in the message.

| Rank | Score | What the session says |
| ---: | ---: | --- |
| 1 | 0.996 | On June 11, the user reports three weeks of daily tidying. |
| 2 | 0.995 | On September 30, the user reports four weeks. |
| 3 | 0.437 | The assistant discusses sticking to an artistic style. |

The agent receives both accounts and can use their dates to resolve the update.

## Try it

Use Python 3.12 on Linux with a CUDA GPU. The evaluation used one RTX PRO 5000. Review the [checkpoint terms](https://huggingface.co/stable-ai/LimiX-2) before downloading.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt huggingface_hub
hf download stable-ai/LimiX-2 LimiX-2.ckpt --revision de07b679e74a41b50b9de18251a8fa245e537440 --local-dir data
python prepare.py
python demo.py data/LimiX-2.ckpt --case 0
```

The preparation step downloads [LongMemEval-S cleaned](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned), verifies its checksum and builds two local tables. Choose cases 0–369. Dates and evidence markers appear only in the display.

## Connect an agent

Pass a list of sessions, each containing English chat messages. A call returns the original sessions and ranking scores, so the caller can decide how much text to put into its context.

```python
from memory import Memory

memory = Memory("data/LimiX-2.ckpt", "data/examples.npz")
sessions = [
    [{"role": "user", "content": "I adopted a cat named Peach."}],
    [{"role": "user", "content": "My train leaves at noon."}],
]
matches = memory.recall("What is my cat called?", sessions, k=1)
print(matches[0][0])
```

You can also save a list in this format as `chats.json` and run
`python demo.py data/LimiX-2.ckpt --archive chats.json --query "What is my cat called?"`.

## How it works

1. [memory.py](memory.py) builds 14 lexical features per question–session pair. Two BM25 scores cover the whole session and user messages alone. Three more signals measure query coverage, length-normalized overlap and consecutive word matches. Each is computed over the session, user text, best user turn and best assistant turn.
2. [prepare.py](prepare.py) shuffles answerable questions with seed 42. The first 100 supply 187 evidence pairs and 600 sampled negatives. These 787 labeled rows form the in-context examples for frozen LimiX-2 and the training set for logistic regression. Session IDs and evidence annotations only determine labels and splits.
3. [evaluate.py](evaluate.py) scores the remaining 370 questions in batches of 512 candidate rows and ranks sessions separately within each question. BM25 uses the full-session score. Logistic regression uses standardized features. LimiX-2 uses the packaged V2 classification configuration with internal retrieval disabled.

Run `python evaluate.py data/LimiX-2.ckpt` to regenerate [results.json](results.json), or `python -m unittest` for the CPU checks.

The demo covers English session retrieval. It relies on shared words, so paraphrases with little lexical overlap can be missed. The model uses a fixed example table and the ranking scores are not calibrated probabilities.
