import json
import subprocess
import sys
from pathlib import Path

import pytest

from pathrag import data, synthetic
from pathrag.demo import DemoBackend, newest_model_dir, parse_tag

ROOT = Path(__file__).resolve().parents[1]


def test_parse_tag():
    assert parse_tag(Path("rag-test-patch-k5-flat.jsonl")) == {"split": "test", "mode": "patch", "k": 5,
                                                              "index": "flat"}
    assert parse_tag(Path("rag-test-image-k3-backstitch-background.jsonl"))["index"] == "backstitch:background"


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    d = tmp_path_factory.mktemp("demo")
    recs = data.load_rows(synthetic.rows(80, seed=11), image_dir=d / "images")
    data.write_jsonl(d / "qa.jsonl", data.drop_cross_split(recs))
    data.write_jsonl(d / "descriptions.jsonl", data.build_descriptions(recs).values())
    subprocess.run([sys.executable, str(ROOT / "scripts/embed.py"), "--data", str(d),
                    "--encoder", "hash", "--grid", "2"], check=True, capture_output=True)
    test = [r for r in data.read_qa(d / "qa.jsonl") if r.split == "test"]
    gen = d / "gen" / "fake-model"
    gen.mkdir(parents=True)
    for cond, right in (("rag", True), ("image_only", False)):
        with open(gen / f"{cond}-test-patch-k5-flat.jsonl", "w") as f:
            for n, r in enumerate(test):
                pred = r.answer if right else "no idea"
                f.write(json.dumps({"key": f"{cond}{n}", "image_id": r.image_id, "question": r.question,
                                    "gold": r.answer, "pred": pred, "usage": {}}) + "\n")
    return d, test


def test_backend_answers_match_cache_and_trust(setup):
    d, test = setup
    b = DemoBackend(d, newest_model_dir(d / "gen"))
    assert b.model == "fake-model" and b.run["k"] == 5
    assert set(b.images()) == {r.image_id for r in test}
    open_q = next(r for r in test if not r.closed)
    res = b.ask(open_q.image_id, open_q.question)
    assert res.answers["rag"] == open_q.answer and res.correct["rag"]
    assert res.answers["image_only"] == "no idea" and not res.correct["image_only"]
    assert 0 < len(res.neighbours) <= 5 and all(b.kb.split[n.image_id] == "train" for n in res.neighbours)
    assert res.decision in ("answer", "abstain")
    assert (res.decision == "answer") == (res.support > 0)
    assert sum(n.backs_answer for n in res.neighbours) == round(res.support * len(res.neighbours))
    closed_q = next(r for r in test if r.closed)
    assert b.ask(closed_q.image_id, closed_q.question).decision.startswith("answer (no trust")
    with pytest.raises(KeyError):
        b.ask(open_q.image_id, "a question nobody asked")


def test_app_builds_and_callbacks_run(setup):
    pytest.importorskip("gradio")
    d, test = setup
    sys.path.insert(0, str(ROOT / "scripts"))
    import demo as demo_script

    b = DemoBackend(d, newest_model_dir(d / "gen"))
    app = demo_script.build(b, live_mode=False)
    assert app is not None
    r = b.ask(test[0].image_id, test[0].question)
    md = demo_script.render(r)
    assert test[0].question in md and "Expected answer" in md

    # Image dropdown: values must be image ids, labels must not be questions
    all_questions = {q for iid in b.images() for q in b.questions(iid)}
    image_ids = set(b.images())
    sorted_images = sorted(b.images())
    choices = [
        (f"Image {k + 1} \u00b7 {iid[:8]} \u00b7 "
         f"{len(b.questions(iid))} questions", iid)
        for k, iid in enumerate(sorted_images)]
    for label, value in choices:
        assert value in image_ids, f"dropdown value {value!r} is not an image id"
        assert label not in all_questions, f"dropdown label is a question: {label!r}"
        assert label.startswith("Image "), f"unexpected label format: {label!r}"


def test_render_live_formats_correctly():
    sys.path.insert(0, str(ROOT / "scripts"))
    import demo as demo_script
    from pathlib import Path as P
    from pathrag.live import Case, LiveResult

    cases = [
        Case("img1", P("/tmp/img1.png"), 0.85, ["lung tissue", "normal"], True),
        Case("img2", P("/tmp/img2.png"), 0.72, ["liver", "steatosis"], False),
    ]
    # Open question with answer and support
    r = LiveResult("What is present?", cases, "lung tissue", closed=False,
                   support=0.5, top_similarity=0.85, ood_threshold=0.4,
                   out_of_domain=False, decision="answer", embed_ms=10.0,
                   retrieval_ms=5.0, generate_ms=100.0,
                   usage={"in": 1, "out": 1})
    md = demo_script.render_live(r)
    assert "lung tissue" in md
    assert "1 of 2" in md
    assert "Answer." in md
    assert "Out of domain" not in md
    assert "similarity 0.850" in md
    assert "out-of-domain below 0.400" in md

    # Retrieval only (no client)
    r2 = LiveResult("What is this?", cases, None, closed=False,
                    support=0.0, top_similarity=0.85, ood_threshold=0.4,
                    out_of_domain=False, decision="retrieval only",
                    embed_ms=10.0, retrieval_ms=5.0)
    md2 = demo_script.render_live(r2)
    assert "Retrieval only" in md2
    assert "similarity 0.850" in md2  # always shown

    # Out of domain
    r3 = LiveResult("What is this?", cases, "something", closed=False,
                    support=0.0, top_similarity=0.3, ood_threshold=0.4,
                    out_of_domain=True, decision="out of domain",
                    embed_ms=10.0, retrieval_ms=5.0, generate_ms=50.0)
    md3 = demo_script.render_live(r3)
    assert "Out of domain" in md3
    assert "out-of-domain below 0.400" in md3

    # Yes/no question
    r4 = LiveResult("Is this the lung?", cases, "yes", closed=True,
                    support=0.0, top_similarity=0.85, ood_threshold=0.4,
                    out_of_domain=False,
                    decision="answer (no trust signal for yes/no)",
                    embed_ms=10.0, retrieval_ms=5.0, generate_ms=50.0)
    md4 = demo_script.render_live(r4)
    assert "Yes/no question" in md4
    assert "Closest library image" in md4
