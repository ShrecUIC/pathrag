# pathrag

**CS 594: Vector Databases | University of Illinois Chicago | Fall 2026**

**Instructor:** A. Asudeh | **Course website:** https://asudeh.github.io/teaching/archive/cs594fall26

---

Can existing descriptions of pathology images describe new ones? This repo answers that with retrieval over PathVQA, using PLIP embeddings and the Backstitch graph index for CS 594 Vector Databases at UIC.

Backstitch is a separate research project and is not included here. pathrag touches it at exactly one seam, `bindings/pybackstitch.cpp`, which wraps its `Index` (build, search, insert) and `Engine` (remove, repair). Without a Backstitch checkout, pathrag runs on its FAISS backends and the Backstitch tests skip.

## Setup

```bash
pip install numpy faiss-cpu pillow pybind11 pytest torch transformers datasets anthropic matplotlib

# optional: the Backstitch backend, from a local checkout of it
BACKSTITCH_DIR=/path/to/Backstitch python setup.py build_ext --inplace   # about 30s

pytest   # 60 tests, offline; the Backstitch ones skip without the backend
```

`setup.py` compiles the Backstitch core sources directly instead of going through its CMake build.

## Pipeline

| Step | Command | Output |
|---|---|---|
| 1 Data | `python scripts/prepare_data.py` | `data/pathvqa/`: images, `qa.jsonl`, `descriptions.jsonl`, `split_report.json` |
| 2 Embed | `python scripts/embed.py` | `data/pathvqa/emb/`: images, patches, descriptions, questions (`.fbin` + `.ids.tsv`), `near_dups.json` |
| 3 Index | `pathrag/index.py` | `make_index("flat" \| "hnsw" \| "backstitch:<lazy_only\|inline\|background>", ...)` |
| 4 Answer presence | `python scripts/answer_presence.py --index flat` | table and `runs/presence_*.json` |
| 5 Generate answers | `python scripts/generate.py --limit 200 --dry-run` | cached answers in `runs/gen/`, summary JSON |
| 6 Trust / abstention | `python scripts/trust.py --plot results/trust.png` | risk-coverage curves, AURC, `runs/trust_*.json` |
| 7 Living KB (churn) | `python scripts/churn.py --plot results/churn.png` | recall and latency over update rounds |

Step 2 downloads PLIP (`vinid/plip`) and runs on CUDA, Apple MPS or CPU. With the default 4x4 grid it embeds about 5K images and 80K patches. `--encoder hash` exists only for offline smoke tests and its numbers mean nothing.

Step 5 calls the Anthropic API (Claude Haiku 5.5 by default) and costs real money. Always use `--dry-run` first to see the request count and token estimate. Answers are cached, so reruns only pay for what is missing.

## Results

### Answer presence (step 4, patch mode, backstitch:background)

How often does the gold answer appear in a retrieved neighbor's description?

| @k | All | No near-dups |
|---|---|---|
| @1 | 0.394 | 0.329 |
| @5 | 0.524 | 0.466 |
| @10 | 0.571 | 0.522 |
| @20 | 0.606 | 0.563 |

Random baseline @5 is 0.107. Retrieval finds answer-bearing neighbors 5x more often.

### RAG generation (step 5, 2000 test questions, Claude Haiku 5.5)

| Condition | Yes/no acc | Open exact | Open contains | Open F1 |
|---|---|---|---|---|
| rag | **0.796** | 0.183 | **0.391** | **0.344** |
| refs_only | 0.761 | **0.217** | 0.346 | 0.330 |
| image_only | 0.751 | 0.010 | 0.088 | 0.080 |
| rag_random | 0.734 | 0.038 | 0.125 | 0.125 |

RAG with real retrieval beats image-only by 4x on open F1. Random neighbors barely help, confirming retrieval quality matters.

### Trust / abstention (step 6, open questions, n=981)

| Signal | AURC | acc@20% | acc@60% |
|---|---|---|---|
| support+sim | **0.429** | 0.724 | **0.499** |
| support | 0.440 | 0.739 | 0.462 |
| sim | 0.567 | 0.500 | 0.424 |
| random | 0.608 | 0.392 | 0.392 |

Answering only the 60% most-trusted questions raises accuracy from 0.39 to 0.50 with the support+sim signal.

### Churn stress test (step 7, 20 rounds, 15% reingest)

Recall@10 after 20 rounds of delete/insert churn (live set shrinks from 1559 to 539 images):

| Index | End recall | Min recall | End pres@5 |
|---|---|---|---|
| flat | 1.000 | 1.000 | 0.341 |
| backstitch:inline | 0.995 | 0.993 | 0.341 |
| backstitch:background | 0.994 | 0.992 | 0.341 |
| hnsw | 0.760 | 0.760 | 0.337 |
| backstitch:lazy_only | 0.065 | 0.065 | 0.141 |

Backstitch with repair (inline or background) holds >0.99 recall throughout. HNSW degrades to 0.76 from tombstone poisoning. lazy_only collapses once dead vectors exceed 76% of the graph.

## Demo

```bash
pip install gradio
python scripts/demo.py                    # cached results only, no API calls
python scripts/demo.py --live             # also enables answer generation on uploads
```

The demo has two tabs:

- **Cached results** replays answers from the step 5 cache. Retrieval runs live; answers are free.
- **Upload your own image** embeds an uploaded pathology image, retrieves similar cases, and shows their descriptions. Without `--live` this is retrieval only. With `--live` the system generates an answer via the Anthropic API and shows the trust assessment (needs `ANTHROPIC_API_KEY`).

## Design decisions

- **Image ids are pixel hashes.** PathVQA has no image ids, so QA rows are grouped by a hash of the pixels. An image in more than one split stays in train and its eval QA rows are dropped, so no eval image ever sits in the knowledge base.
- **Descriptions are fact lines, not prose.** Each QA pair becomes `question: answer.`, open-ended first. Rewriting questions into sentences breaks on textbook phrasing.
- **Description vectors average per-fact embeddings.** CLIP's text encoder stops at 77 tokens and many descriptions run longer.
- **Every vector is unit length.** Squared L2 is then 2 - 2 cos, so Backstitch's L2-only search ranks exactly like cosine.
- **Answer presence checks answer slots only.** A neighbor's `is this the liver: no.` gets no credit for the gold answer "liver". Yes/no questions are left out of this metric.
- **FAISS deletes are filters.** FAISS HNSW can't remove nodes, so the `hnsw` and `flat` backends drop deleted labels at query time with no repair. That's the honest baseline for Backstitch.
- **Backstitch capacity counts every insert.** Deleted slots are not reused, so size `capacity` for the whole run, replaces included.

## Academic Integrity and LLM Usage

All submitted work must be original.

Students must explicitly document how they used LLMs. LLMs may be used to understand concepts, locate and understand papers, and assist with syntax-level issues. LLM-generated algorithm designs and vibe coding are not permitted.

Refer to the course syllabus and slides for the complete academic integrity and late-submission policies.
