"""Describe any uploaded pathology image: the project's core question, live.

An image nobody has described goes through the same path as the evaluation:
PLIP embeds it (whole image and grid patches), the vector index finds the
most similar described train images, and the model answers from their
descriptions. The trust checks from step 6 decide whether to believe it:

  out of domain  the nearest library image is less similar than almost any
                 real test image's nearest neighbour was (threshold set from
                 the data), so the library has nothing like this image
  support        how many retrieved cases mention the model's answer; none
                 means the answer is probably made up
"""
from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pathrag import data, embed, generate, trust
from pathrag.retrieve import KnowledgeBase

DESCRIBE = "What does this pathology image show: which organ or tissue, and what is the main finding?"


@dataclass
class Case:
    image_id: str
    path: Path
    similarity: float
    facts: list[str]
    backs_answer: bool = False


@dataclass
class LiveResult:
    question: str
    cases: list[Case]
    answer: str | None  # None when no model client is configured
    closed: bool
    support: float
    top_similarity: float  # cosine to the single closest library image (whole-image search)
    ood_threshold: float
    out_of_domain: bool
    decision: str  # answer | abstain | answer (no trust signal) | retrieval only | out of domain
    embed_ms: float
    retrieval_ms: float
    generate_ms: float = 0.0
    usage: dict = field(default_factory=dict)


class LiveDescriber:
    def __init__(self, data_dir: Path, encoder: embed.Encoder, client: generate.Client | None = None,
                 mode: str = "patch", k: int = 5, index: str = "flat", grid: int = 4,
                 per_patch: int = 10, ood_percentile: float = 5.0, calibration_images: int = 300):
        if mode not in ("image", "patch"):
            raise ValueError("mode must be image or patch")
        self.data_dir, self.enc, self.client = Path(data_dir), encoder, client
        self.mode, self.k, self.grid, self.per_patch = mode, k, grid, per_patch
        self.descs = data.read_descriptions(self.data_dir / "descriptions.jsonl")
        self.kb = KnowledgeBase(self.data_dir / "emb", index_kind=index, modes=["image", mode])
        self.ood_threshold = self._calibrate(ood_percentile, calibration_images)

    def _calibrate(self, pct: float, n: int) -> float:
        """Similarity of real eval images to their nearest train image; an
        upload below the pct-th percentile of that is out of domain."""
        import json

        dups_file = self.data_dir / "emb" / "near_dups.json"
        dups = set(json.loads(dups_file.read_text())["images"]) if dups_file.exists() else set()
        # Near-copies of library images would set the bar far higher than any
        # genuinely new image can reach, so they are left out of calibration.
        evals = [i for i, s in self.kb.split.items() if s != "train" and i not in dups]
        if not evals:
            return -1.0
        rng = np.random.default_rng(0)
        pick = rng.choice(evals, min(n, len(evals)), replace=False)
        q = np.stack([self.kb.image_vec[i] for i in pick])
        best = self.kb.indexes["image"].search(q, 1)[:, 0]
        own = self.kb.owner["image"]
        sims = [float(self.kb.image_vec[own[b]] @ v) for b, v in zip(best, q) if b >= 0]
        return float(np.percentile(sims, pct)) if sims else -1.0

    def image_path(self, image_id: str) -> Path:
        return self.data_dir / "images" / f"{image_id}.png"

    def nearest_similarity(self, img_vec: np.ndarray) -> float:
        """Cosine to the closest library image by whole-image search."""
        hit = self.kb.indexes["image"].search(img_vec[None, :], 1)[0, 0]
        return float(self.kb.image_vec[self.kb.owner["image"][hit]] @ img_vec) if hit >= 0 else -1.0

    def _retrieve(self, img_vec: np.ndarray, patch_vecs: np.ndarray) -> list[str]:
        if self.mode == "image" or not len(patch_vecs):
            hits = self.kb.indexes["image"].search(img_vec[None, :], self.k)[0]
            return [self.kb.owner["image"][h] for h in hits if h >= 0]
        own = self.kb.owner["patch"]
        score = defaultdict(float)
        for row in self.kb.indexes["patch"].search(patch_vecs, self.per_patch):
            for rank, h in enumerate(row):
                if h >= 0:
                    score[own[h]] += 1.0 / (rank + 1)
        return sorted(score, key=lambda i: -score[i])[:self.k]

    def ask(self, image, question: str | None = None) -> LiveResult:
        """image: a PIL image. question: optional; empty means describe it."""
        question = (question or "").strip() or DESCRIBE
        img = image.convert("RGB")
        t = time.perf_counter()
        img_vec = self.enc.images([img])[0]
        tiles = embed.patches(img, self.grid) if self.mode == "patch" else []
        patch_vecs = self.enc.images(tiles) if tiles else np.zeros((0, len(img_vec)), np.float32)
        embed_ms = (time.perf_counter() - t) * 1e3

        t = time.perf_counter()
        ids = self._retrieve(img_vec, patch_vecs)
        retrieval_ms = (time.perf_counter() - t) * 1e3
        cases = [Case(i, self.image_path(i), float(self.kb.image_vec[i] @ img_vec), self.descs[i].facts)
                 for i in ids]
        top = self.nearest_similarity(img_vec)  # measured exactly as the threshold was calibrated
        ood = top < self.ood_threshold
        closed = generate.is_yes_no(question)
        res = LiveResult(question, cases, None, closed, 0.0, top, self.ood_threshold, ood,
                         "out of domain" if ood else "retrieval only", embed_ms, retrieval_ms)
        if self.client is None:
            return res

        import io
        buf = io.BytesIO()
        small = img.copy()
        small.thumbnail((512, 512))
        small.save(buf, format="PNG")
        qa = data.QA("upload", "upload", question, "")
        prompt = generate.build_prompt(qa, "rag", ids, self.descs, buf.getvalue())
        t = time.perf_counter()
        text, usage = generate.with_retries(lambda: self.client.answer(prompt))
        res.generate_ms = (time.perf_counter() - t) * 1e3
        res.answer, res.usage = text.strip(), usage
        if not closed:
            res.support = trust.support(res.answer, ids, self.descs)
            for c in cases:
                c.backs_answer = trust.support(res.answer, [c.image_id], self.descs) > 0
        if ood:
            res.decision = "out of domain"
        elif closed:
            res.decision = "answer (no trust signal for yes/no)"
        else:
            res.decision = "answer" if res.support > 0 else "abstain"
        return res
