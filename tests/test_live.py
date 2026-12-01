import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pathrag import data, embed, synthetic
from pathrag.live import DESCRIBE, LiveDescriber

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    d = tmp_path_factory.mktemp("live")
    recs = data.load_rows(synthetic.rows(150, seed=9, size=64), image_dir=d / "images")
    data.write_jsonl(d / "qa.jsonl", data.drop_cross_split(recs))
    data.write_jsonl(d / "descriptions.jsonl", data.build_descriptions(recs).values())
    subprocess.run([sys.executable, str(ROOT / "scripts/embed.py"), "--data", str(d),
                    "--encoder", "hash", "--grid", "2"], check=True, capture_output=True)
    return d


class EchoTopFinding:
    """A fake model that answers with the first neighbour's finding."""
    model = "fake"
    max_tokens = 1024

    def __init__(self, reply=None):
        self.reply, self.prompts = reply, []

    def answer(self, prompt):
        self.prompts.append(prompt)
        if self.reply is not None:
            return self.reply, {"in": 1, "out": 1}
        line = next(l for l in prompt.text.splitlines() if l.startswith("- What is present:"))
        return line.split(":", 1)[1].strip(" ."), {"in": 1, "out": 1}


def an_eval_image(lib):
    from pathrag import vecio
    _, ids = vecio.load(lib / "emb" / "images")
    iid = next(r[0] for r in ids if r[1] == "test")
    return Image.open(lib / "images" / f"{iid}.png")


@pytest.mark.parametrize("mode", ["patch", "image"])
def test_retrieval_only_without_a_client(lib, mode):
    live = LiveDescriber(lib, embed.HashEncoder(), mode=mode, grid=2)
    r = live.ask(an_eval_image(lib))
    assert r.question == DESCRIBE and r.answer is None
    assert r.decision == ("out of domain" if r.out_of_domain else "retrieval only")
    assert 0 < len(r.cases) <= 5
    assert all(live.kb.split[c.image_id] == "train" and c.path.exists() for c in r.cases)
    assert r.cases[0].facts


def test_backed_answer_is_trusted(lib):
    client = EchoTopFinding()
    live = LiveDescriber(lib, embed.HashEncoder(), client=client, grid=2)
    r = live.ask(an_eval_image(lib), "What is present?")
    assert r.answer and r.support > 0 and r.decision == "answer"
    assert any(c.backs_answer for c in r.cases)
    assert client.prompts[0].image_png is not None and "Reference case 1:" in client.prompts[0].text


def test_unbacked_answer_abstains_and_yes_no_has_no_signal(lib):
    live = LiveDescriber(lib, embed.HashEncoder(), client=EchoTopFinding("unicorn tissue"), grid=2)
    assert live.ask(an_eval_image(lib), "What is present?").decision == "abstain"
    live.client = EchoTopFinding("yes")
    assert live.ask(an_eval_image(lib), "Is this the lung?").decision.startswith("answer (no trust")


def test_out_of_domain_image_is_flagged(lib):
    live = LiveDescriber(lib, embed.HashEncoder(), client=EchoTopFinding(), grid=2)
    assert not live.ask(an_eval_image(lib)).out_of_domain
    live.ood_threshold = 1.01  # nothing can be that similar
    r = live.ask(Image.new("RGB", (64, 64), "black"))
    assert r.out_of_domain and r.decision == "out of domain"


def test_calibrated_threshold_is_a_similarity(lib):
    live = LiveDescriber(lib, embed.HashEncoder(), grid=2)
    assert -1.0 <= live.ood_threshold <= 1.0
    sims = np.array([c.similarity for c in live.ask(an_eval_image(lib)).cases])
    assert np.all(sims <= 1.0001)


def test_ood_uses_the_same_measure_as_calibration(lib):
    live = LiveDescriber(lib, embed.HashEncoder(), grid=2)
    r = live.ask(an_eval_image(lib))
    # the closest library image is at least as close as any patch-voted case
    assert r.top_similarity >= max(c.similarity for c in r.cases) - 1e-6
    assert r.ood_threshold == live.ood_threshold


def test_calibration_skips_near_duplicates(lib, tmp_path):
    import json, shutil
    d = tmp_path / "lib"
    shutil.copytree(lib, d)
    base = LiveDescriber(d, embed.HashEncoder(), grid=2, ood_percentile=50).ood_threshold
    from pathrag import vecio
    _, ids = vecio.load(d / "emb" / "images")
    evals = [r[0] for r in ids if r[1] != "train"]
    (d / "emb" / "near_dups.json").write_text(json.dumps({"images": {i: 1.0 for i in evals[:len(evals) // 2]}}))
    assert LiveDescriber(d, embed.HashEncoder(), grid=2, ood_percentile=50).ood_threshold != base
