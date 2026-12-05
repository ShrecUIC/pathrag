# PLIP_LAB

**CS 594: Vector Databases | University of Illinois Chicago | Fall 2026**

**Instructor:** A. Asudeh | **Course website:** https://asudeh.github.io/teaching/archive/cs594fall26

---

## 1. Team

**Shreyas Chougule** 

## 2. Project description

Pathology images come with questions and short answers (PathVQA), but no free-text descriptions. pathrag retrieves the most similar described images from a knowledge base, feeds their descriptions to a language model, and generates an answer. Trust signals (support and similarity) decide whether to show or withhold the answer, and out-of-domain detection flags uploads the library has nothing like.

**Objectives:** RAG over pathology images with vector search; compare FAISS flat, HNSW, and Backstitch graph index under static queries and live churn; trust-based abstention and OOD detection.

## 3. Dataset and system functionalities

**PathVQA** (`flaviagiammarino/path-vqa`) -- ~5,000 pathology images, 32,000 QA pairs (yes/no and open-ended), train/val/test splits.

**Assumptions:** Image ids are SHA1 pixel hashes (16 hex chars). Descriptions are synthetic fact lines from QA pairs. All vectors are 512-d PLIP embeddings, L2-normalized (cosine = L2 on unit vectors).

| Functionality | Description |
|---|---|
| Data preparation | Download PathVQA, deduplicate by pixel hash, build pseudo-descriptions |
| Embedding | PLIP encodes whole images, 4x4 grid patches, and description text (512-d) |
| Retrieval | Image-level or patch-level (weighted voting) nearest-neighbor search |
| Answer generation | Claude Haiku 5.5 under four conditions: rag, image_only, refs_only, rag_random |
| Trust/abstention | Support + similarity signals; abstains when unsupported |
| OOD detection | Calibrated threshold (5th percentile of eval nearest-neighbor sims) |
| Churn stress test | Insert/delete rounds measuring recall degradation across index backends |
| Live inference + demo | Gradio app: cached-results tab + live-upload tab |

## 4. System architecture

```
 PathVQA (HF)
      |
 prepare_data.py --> images/ + qa.jsonl + descriptions.jsonl
      |
 embed.py (PLIP) --> emb/{images,patches,descs}.fbin
      |
 index.py (flat|hnsw|backstitch)
      |
 retrieve.py (KnowledgeBase)
      |
      +---> generate.py (cached eval)  ---> trust.py (risk-coverage)
      |
      +---> live.py (uploads)          ---> demo.py (Gradio UI)
```

**Key modules:**

- `pathrag/data.py` -- load, deduplicate, build descriptions, enforce single-split-per-image
- `pathrag/embed.py` -- `PLIPEncoder` (vinid/plip, 512-d), `patches()` grid tiling, `HashEncoder` for tests
- `pathrag/index.py` -- `VectorIndex` ABC with `FlatIndex`, `HNSWIndex`, `BackstitchIndex`
- `pathrag/retrieve.py` -- `KnowledgeBase`: loads vectors, builds indexes, retrieves top-k (image or patch mode)
- `pathrag/generate.py` -- prompt building, Anthropic/OpenAI clients, SHA256 response caching, retries
- `pathrag/trust.py` -- support, similarity, risk-coverage curves, AURC
- `pathrag/live.py` -- `LiveDescriber`: embed upload, retrieve, generate, trust-check, OOD detection

## 5. Implementation details

### Index backends

| Backend | Library | Search | Deletes | Repair |
|---|---|---|---|---|
| flat | FAISS `IndexFlatL2` | Exact | Tombstone filter | None |
| hnsw | FAISS `IndexHNSWFlat` | Approximate (M=32) | Tombstone filter | None |
| backstitch | C++ via PyBind11 | Graph (R=64, L=100) | Tombstone + repair | lazy_only, inline, background |

Backstitch is wrapped through `bindings/pybackstitch.cpp`. Without a checkout, the system runs on FAISS.

### Retrieval modes

- **image**: whole-image cosine search
- **patch**: 4x4 grid patches vote for parent images (weight 1/(rank+1))
- **text**: image-to-description cross-modal search
- **random**: uniform baseline

### RAG conditions

| Condition | Image | References | Purpose |
|---|---|---|---|
| rag | Yes | Real top-k | Full system |
| image_only | Yes | None | Vision baseline |
| refs_only | No | Real top-k | Text baseline |
| rag_random | Yes | Random k | Retrieval quality test |

### Trust signals

- **Support**: fraction of k neighbors mentioning the answer (0 = likely fabricated)
- **Similarity**: mean cosine to k nearest neighbors (low = KB has nothing like this)
- **OOD threshold**: 5th percentile of eval nearest-neighbor sims (excluding near-duplicates)

## 6. Installation and execution

```bash
pip install numpy faiss-cpu pillow pybind11 pytest torch transformers datasets anthropic matplotlib gradio

# Optional: Backstitch backend
git clone https://github.com/shaunak2202/Backstitch.git
BACKSTITCH_DIR=Backstitch python setup.py build_ext --inplace
```

### Pipeline

```bash
python scripts/prepare_data.py                    # 1. download PathVQA
python scripts/embed.py                            # 2. PLIP embeddings (CUDA/MPS/CPU)
python scripts/answer_presence.py --index flat     # 3. answer presence
python scripts/generate.py --limit 200 --dry-run   # 4. generate (dry-run first!)
python scripts/generate.py --limit 200             #    then for real (costs money)
python scripts/trust.py --plot results/trust.png   # 5. trust evaluation
python scripts/churn.py --plot results/churn.png   # 6. churn stress test
```

### Demo

```bash
python scripts/demo.py                    # cached results only
python scripts/demo.py --live             # + API generation on uploads (needs ANTHROPIC_API_KEY)
```

### Tests

```bash
pytest   # 71 tests, offline; Backstitch tests skip without the backend
```

| Variable | Purpose |
|---|---|
| `ANTHROPIC_API_KEY` | generate.py and `--live` mode |
| `BACKSTITCH_DIR` | Backstitch checkout path (optional) |

## 7. Evaluation

**Setup:** PathVQA test split -- 741 images, 2,000 QA pairs. KB: 1,559 train images. 512-d PLIP embeddings.

**Metrics:** Answer presence @k (open questions only), yes/no accuracy, open exact/contains/F1, AURC (lower = better selective answering).

### Answer presence (patch mode, backstitch:background)

| @k | All | No near-dups |
|---|---|---|
| @1 | 0.394 | 0.329 |
| @5 | 0.524 | 0.466 |
| @10 | 0.571 | 0.522 |
| @20 | 0.606 | 0.563 |

Random baseline @5 is 0.107. Retrieval finds answer-bearing neighbors 5x more often.

### RAG generation (2000 questions, Claude Haiku 5.5)

| Condition | Yes/no acc | Open exact | Open contains | Open F1 |
|---|---|---|---|---|
| rag | **0.796** | 0.183 | **0.391** | **0.344** |
| refs_only | 0.761 | **0.217** | 0.346 | 0.330 |
| image_only | 0.751 | 0.010 | 0.088 | 0.080 |
| rag_random | 0.734 | 0.038 | 0.125 | 0.125 |

RAG with real retrieval beats image-only by 4x on open F1.

### Trust / abstention (open questions, n=981)

| Signal | AURC | acc@20% | acc@60% |
|---|---|---|---|
| support+sim | **0.429** | 0.724 | **0.499** |
| support | 0.440 | 0.739 | 0.462 |
| sim | 0.567 | 0.500 | 0.424 |
| random | 0.608 | 0.392 | 0.392 |

Answering only the 60% most-trusted questions raises accuracy from 0.39 to 0.50.

### Churn stress test (20 rounds, 15% reingest)

| Index | End recall | Min recall | End pres@5 |
|---|---|---|---|
| flat | 1.000 | 1.000 | 0.341 |
| backstitch:inline | 0.995 | 0.993 | 0.341 |
| backstitch:background | 0.994 | 0.992 | 0.341 |
| hnsw | 0.760 | 0.760 | 0.337 |
| backstitch:lazy_only | 0.065 | 0.065 | 0.141 |

Backstitch with repair holds >0.99 recall. HNSW degrades to 0.76 from tombstone poisoning.

## Academic Integrity and LLM Usage

All submitted work must be original.

Students must explicitly document how they used LLMs. LLMs may be used to understand concepts, locate and understand papers, and assist with syntax-level issues. LLM-generated algorithm designs and vibe coding are not permitted.

Refer to the course syllabus and slides for the complete academic integrity and late-submission policies.
