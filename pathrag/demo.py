"""Backend for the demo app: one test question in, everything the system
does with it out.

Retrieval runs live on every request. Answers come from the step 5 cache
(no API calls), so the demo is free and the answers shown are exactly the
ones the evaluation scored. Neighbours are retrieved with the same mode,
k and index the cached answers were generated with, so they match what the
model actually saw.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pathrag import data, trust
from pathrag.retrieve import KnowledgeBase

CONDITIONS = ("rag", "image_only")


@dataclass
class Neighbour:
    image_id: str
    path: Path
    similarity: float
    facts: list[str]
    backs_answer: bool


@dataclass
class Result:
    image_id: str
    question: str
    gold: str
    closed: bool
    answers: dict[str, str]  # condition -> cached prediction
    correct: dict[str, bool]
    neighbours: list[Neighbour]
    retrieval_ms: float
    support: float  # fraction of neighbours backing the RAG answer (open questions)
    similarity: float  # mean neighbour similarity
    decision: str  # answer | abstain | answer (no trust signal)


def newest_model_dir(gen_dir: Path) -> Path:
    dirs = [d for d in gen_dir.iterdir() if d.is_dir() and any(d.glob("rag-*.jsonl"))]
    if not dirs:
        raise FileNotFoundError(f"no cached rag answers under {gen_dir}; run scripts/generate.py first")
    return max(dirs, key=lambda d: max(p.stat().st_mtime for p in d.glob("rag-*.jsonl")))


def parse_tag(path: Path) -> dict:
    """rag-test-patch-k5-flat.jsonl -> split, mode, k, index."""
    _, split, mode, k, *index = path.stem.split("-")
    name = "-".join(index)
    if name.startswith("backstitch-"):
        name = name.replace("-", ":", 1)  # generate.py wrote backstitch:<version> with a dash
    return {"split": split, "mode": mode, "k": int(k[1:]), "index": name}


class DemoBackend:
    def __init__(self, data_dir: Path, model_dir: Path):
        self.data_dir = Path(data_dir)
        rag_files = sorted(model_dir.glob("rag-*.jsonl"), key=lambda p: p.stat().st_mtime)
        self.run = parse_tag(rag_files[-1])
        self.model = model_dir.name
        suffix = rag_files[-1].name[len("rag"):]
        self.answers: dict[str, dict[tuple[str, str], str]] = {}
        for cond in CONDITIONS:
            f = model_dir / f"{cond}{suffix}"
            recs = [json.loads(l) for l in open(f) if l.strip()] if f.exists() else []
            self.answers[cond] = {(r["image_id"], r["question"]): r["pred"] for r in recs if r.get("pred", "").strip()}

        self.descs = data.read_descriptions(self.data_dir / "descriptions.jsonl")
        self.gold = {(r.image_id, r.question): r.answer for r in data.read_qa(self.data_dir / "qa.jsonl")
                     if r.split == self.run["split"]}
        self.kb = KnowledgeBase(self.data_dir / "emb", index_kind=self.run["index"], modes=[self.run["mode"]])
        by_image: dict[str, list[str]] = {}
        for iid, q in self.answers["rag"]:
            if (iid, q) in self.gold:
                by_image.setdefault(iid, []).append(q)
        self.questions_by_image = {i: sorted(qs) for i, qs in sorted(by_image.items())}

    def image_path(self, image_id: str) -> Path:
        return self.data_dir / "images" / f"{image_id}.png"

    def images(self) -> list[str]:
        return list(self.questions_by_image)

    def questions(self, image_id: str) -> list[str]:
        return self.questions_by_image.get(image_id, [])

    def ask(self, image_id: str, question: str) -> Result:
        key = (image_id, question)
        if key not in self.answers["rag"]:
            raise KeyError("no cached answer for this question")
        gold = self.gold[key]
        closed = trust.is_closed(gold)
        t = time.perf_counter()
        ids = self.kb.retrieve(self.run["mode"], [image_id], self.run["k"])[0]
        retrieval_ms = (time.perf_counter() - t) * 1e3

        rag = self.answers["rag"][key]
        q_vec = self.kb.image_vec[image_id]
        neighbours = []
        for n in ids:
            sim = float(self.kb.image_vec[n] @ q_vec)
            backs = (not closed) and trust.support(rag, [n], self.descs) > 0
            neighbours.append(Neighbour(n, self.image_path(n), sim, self.descs[n].facts, backs))
        support = 0.0 if closed else trust.support(rag, ids, self.descs)
        sim_mean = float(np.mean([x.similarity for x in neighbours])) if neighbours else 0.0

        answers = {c: self.answers[c][key] for c in CONDITIONS if key in self.answers[c]}
        correct = {c: trust.correct({"gold": gold, "pred": p}) for c, p in answers.items()}
        decision = "answer (no trust signal for yes/no)" if closed else ("answer" if support > 0 else "abstain")
        return Result(image_id, question, gold, closed, answers, correct, neighbours, retrieval_ms,
                      support, sim_mean, decision)
