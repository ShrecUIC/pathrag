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


def mark(ok: bool) -> str:
    return "✅ correct" if ok else "❌ wrong"


def render(r) -> str:
    lines = [f"### {r.question}", f"**Gold answer:** {r.gold}", ""]
    for cond in ("image_only", "rag"):
        if cond in r.answers:
            lines.append(f"**{LABELS[cond]}:** {r.answers[cond]}  ({mark(r.correct[cond])})")
    lines += ["", "#### Trust"]
    if r.closed:
        lines.append("Yes/no question: no reliable trust signal, the system always answers these.")
    else:
        backed = round(r.support * len(r.neighbours))
        lines.append(f"**Support:** {backed} of {len(r.neighbours)} retrieved cases mention this answer.")
    lines.append(f"**Similarity:** mean cosine {r.similarity:.3f} to the retrieved cases.")
    verdict = {"answer": "✅ **Answer.** At least one reference case backs it.",
               "abstain": "⚠️ **Abstain.** No reference case backs this answer, so it is likely made up."}
    lines += ["", verdict.get(r.decision, f"**Decision:** {r.decision}")]
    return "\n\n".join(lines)


def build(backend: DemoBackend):
    import gradio as gr

    images = backend.images()
    choices = [(f"{i[:8]}  ({len(backend.questions(i))} questions)", i) for i in images]
    run = backend.run

    with gr.Blocks(title="pathrag demo") as app:
        gr.Markdown(
            "# pathrag: describing pathology images from similar described cases\n"
            f"PLIP {run['mode']} embeddings, {run['index']} vector search over "
            f"{len(backend.kb.train)} described train images, top {run['k']} cases sent to "
            f"`{backend.model}`. {len(images)} test images with cached answers.")
        with gr.Row():
            with gr.Column(scale=1):
                image_dd = gr.Dropdown(choices=choices, label="Test image", value=images[0] if images else None)
                question_dd = gr.Dropdown(choices=backend.questions(images[0]) if images else [],
                                          label="Question")
                with gr.Row():
                    ask_btn = gr.Button("Ask", variant="primary")
                    rand_btn = gr.Button("Random example")
                query_img = gr.Image(label="Query image", type="filepath", height=320,
                                     value=str(backend.image_path(images[0])) if images else None)
            with gr.Column(scale=1):
                answer_md = gr.Markdown("Pick an image and a question, then press **Ask**.")
                stats_md = gr.Markdown()
        gallery = gr.Gallery(label="Retrieved reference cases", columns=5, height=300)
        facts_md = gr.Markdown()

        def on_image(iid):
            qs = backend.questions(iid)
            return gr.update(choices=qs, value=qs[0] if qs else None), str(backend.image_path(iid))

        def on_ask(iid, q):
            if not iid or not q:
                return "Pick an image and a question first.", "", [], ""
            r = backend.ask(iid, q)
            items = [(str(n.path), f"#{k + 1}  sim {n.similarity:.2f}" + ("  · backs answer" if n.backs_answer else ""))
                     for k, n in enumerate(r.neighbours)]
            facts = ["#### What the retrieved cases say"]
            for k, n in enumerate(r.neighbours):
                shown = " ".join(n.facts[:6]) + (" ..." if len(n.facts) > 6 else "")
                facts.append(f"**Case {k + 1}**{' (backs the answer)' if n.backs_answer else ''}: {shown}")
            stats = f"Retrieval: {r.retrieval_ms:.1f} ms, {run['index']} index, {run['mode']} mode, k={run['k']}"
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
