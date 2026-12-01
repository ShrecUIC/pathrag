"""Demo app: pick a pathology image and a question, watch the system answer.

    pip install gradio
    python scripts/demo.py            # then open http://127.0.0.1:7860

Retrieval runs live. Answers are replayed from the step 5 cache, so the
demo costs nothing and shows exactly what the evaluation scored.
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pathrag.demo import DemoBackend, newest_model_dir  # noqa: E402

LABELS = {"rag": "With retrieval (RAG)", "image_only": "Image only, no retrieval"}

CSS = """
.status-correct { color: #2d7d2d; font-weight: 600; }
.status-wrong   { color: #c23934; font-weight: 600; }
.status-answer  { color: #2d7d2d; font-weight: 600; }
.status-abstain { color: #b5651d; font-weight: 600; }
.result-section h3 { margin-bottom: 0.25em; }
.result-section h4 { margin-top: 1em; margin-bottom: 0.25em; }
"""


def mark(ok: bool) -> str:
    return '<span class="status-correct">Correct</span>' if ok else '<span class="status-wrong">Incorrect</span>'


def render(r) -> str:
    lines = [f"### {r.question}", f"**Expected answer:** {r.gold}", ""]
    for cond in ("image_only", "rag"):
        if cond in r.answers:
            lines.append(f"**{LABELS[cond]}:** {r.answers[cond]} ({mark(r.correct[cond])})")
    lines += ["", "#### Trust assessment"]
    if r.closed:
        lines.append("Yes/no question. No reliable trust signal available; the system always answers these.")
    else:
        backed = round(r.support * len(r.neighbours))
        lines.append(f"**Support:** {backed} of {len(r.neighbours)} retrieved cases mention this answer.")
    lines.append(f"**Similarity:** mean cosine {r.similarity:.3f} to the retrieved cases.")

    if r.decision == "answer":
        verdict = '<span class="status-answer">Answer.</span> At least one reference case supports this answer.'
    elif r.decision == "abstain":
        verdict = '<span class="status-abstain">Abstain.</span> No reference case supports this answer.'
    else:
        verdict = f"**Decision:** {r.decision}"
    lines += ["", verdict]
    return "\n\n".join(lines)


def build(backend: DemoBackend):
    import gradio as gr

    images = backend.images()
    choices = [(f"{i[:8]}  ({len(backend.questions(i))} questions)", i) for i in images]
    run = backend.run

    theme = gr.themes.Base(
        primary_hue="blue",
        neutral_hue="slate",
        font=gr.themes.GoogleFont("Inter"),
        font_mono=gr.themes.GoogleFont("JetBrains Mono"),
    )

    with gr.Blocks(title="pathrag", theme=theme, css=CSS) as app:
        gr.Markdown(
            "# pathrag\n"
            "### Retrieval-augmented pathology question answering\n\n"
            f"PLIP {run['mode']} embeddings | {run['index']} vector search | "
            f"{len(backend.kb.train)} train images | top {run['k']} cases | "
            f"`{backend.model}` | {len(images)} test images")
        with gr.Row():
            with gr.Column(scale=1):
                image_dd = gr.Dropdown(choices=choices, label="Test image", value=images[0] if images else None)
                question_dd = gr.Dropdown(choices=backend.questions(images[0]) if images else [],
                                          label="Question")
                with gr.Row():
                    ask_btn = gr.Button("Ask", variant="primary")
                    rand_btn = gr.Button("Random example", variant="secondary")
                query_img = gr.Image(label="Query image", type="filepath", height=320,
                                     value=str(backend.image_path(images[0])) if images else None)
            with gr.Column(scale=1, elem_classes=["result-section"]):
                answer_md = gr.Markdown("Select an image and a question, then press **Ask**.")
                stats_md = gr.Markdown()
        gallery = gr.Gallery(label="Retrieved reference cases", columns=5, height=300)
        facts_md = gr.Markdown()

        def on_image(iid):
            qs = backend.questions(iid)
            return gr.update(choices=qs, value=qs[0] if qs else None), str(backend.image_path(iid))

        def on_ask(iid, q):
            if not iid or not q:
                return "Select an image and a question first.", "", [], ""
            r = backend.ask(iid, q)
            items = [(str(n.path), f"#{k + 1}  sim {n.similarity:.2f}" + ("  | supports answer" if n.backs_answer else ""))
                     for k, n in enumerate(r.neighbours)]
            facts = ["#### Retrieved case descriptions"]
            for k, n in enumerate(r.neighbours):
                shown = " ".join(n.facts[:6]) + (" ..." if len(n.facts) > 6 else "")
                tag = " (supports the answer)" if n.backs_answer else ""
                facts.append(f"**Case {k + 1}**{tag}: {shown}")
            stats = f"Retrieval: {r.retrieval_ms:.1f} ms | {run['index']} index | {run['mode']} mode | k={run['k']}"
            return render(r), stats, items, "\n\n".join(facts)

        def on_random():
            iid = random.choice(images)
            q = random.choice(backend.questions(iid))
            return (gr.update(value=iid), gr.update(choices=backend.questions(iid), value=q),
                    str(backend.image_path(iid)), *on_ask(iid, q))

        outs = [answer_md, stats_md, gallery, facts_md]
        image_dd.change(on_image, image_dd, [question_dd, query_img])
        ask_btn.click(on_ask, [image_dd, question_dd], outs)
        rand_btn.click(on_random, None, [image_dd, question_dd, query_img, *outs])
    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/pathvqa"))
    ap.add_argument("--gen-dir", type=Path, default=Path("runs/gen"))
    ap.add_argument("--model", default=None, help="model folder under --gen-dir (default: newest)")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    model_dir = args.gen_dir / args.model if args.model else newest_model_dir(args.gen_dir)
    backend = DemoBackend(args.data, model_dir)
    print(f"{len(backend.images())} test images with cached answers from {model_dir}")
    images_dir = str((args.data / "images").resolve())
    build(backend).launch(server_port=args.port, allowed_paths=[images_dir])


if __name__ == "__main__":
    main()
