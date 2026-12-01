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
/* ------------------------------------------------------------------ */
/*  pathrag dashboard                                                 */
/*  Dark professional theme with layered surfaces and subtle motion.  */
/*  Follows Apple HIG: semantic color, typographic hierarchy,         */
/*  purposeful animation, prefers-reduced-motion respect.             */
/* ------------------------------------------------------------------ */

/* -- Reduced-motion safety (accessibility.md, motion.md) ----------- */
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
    }
}

/* -- Keyframes ----------------------------------------------------- */
@keyframes fadeIn {
    from { opacity: 0; transform: translateY(6px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* -- Container ----------------------------------------------------- */
.gradio-container {
    max-width: 1200px !important;
    margin: 0 auto !important;
}

/* -- Dark surface overrides (dark-mode.md, materials.md) ----------- */
.dark .gradio-container,
.dark .block {
    --block-background-fill: rgba(255, 255, 255, 0.02);
}

/* -- Header (typography.md: clear hierarchy) ----------------------- */
.header-section {
    padding-bottom: 0.5rem !important;
    border-bottom: 1px solid rgba(128, 128, 128, 0.15);
    margin-bottom: 0.75rem !important;
}
.header-section h1 {
    font-size: 1.75rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.025em;
    margin-bottom: 0.125rem !important;
}
.header-section p {
    font-size: 0.9rem !important;
    opacity: 0.6;
    margin-top: 0 !important;
}
.meta-bar {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 0.7rem;
    letter-spacing: 0.03em;
    opacity: 0.4;
}

/* -- Result card (materials.md: layered depth) --------------------- */
.result-card {
    border: 1px solid rgba(128, 128, 128, 0.12) !important;
    border-radius: 14px !important;
    padding: 1.25rem 1.5rem !important;
    background: rgba(128, 128, 128, 0.04) !important;
    backdrop-filter: blur(24px) saturate(1.2);
    -webkit-backdrop-filter: blur(24px) saturate(1.2);
    animation: fadeIn 0.35s ease-out both;
}
.result-card h3 {
    font-size: 1.05rem !important;
    font-weight: 600 !important;
    letter-spacing: -0.01em;
    margin-bottom: 0.6rem !important;
}
.result-card h4 {
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    opacity: 0.5;
    margin-top: 1.1rem !important;
    margin-bottom: 0.4rem !important;
}
.result-card p {
    font-size: 0.88rem !important;
    line-height: 1.55;
}

/* -- Status labels (color.md: semantic, one color = one meaning) --- */
.status-correct { color: #30d158; font-weight: 600; }
.status-wrong   { color: #ff453a; font-weight: 600; }
.status-answer  { color: #30d158; font-weight: 600; }
.status-abstain { color: #ff9f0a; font-weight: 600; }

/* -- Stats bar ----------------------------------------------------- */
.stats-bar {
    animation: fadeIn 0.35s ease-out 0.08s both;
}
.stats-bar p, .stats-bar span {
    font-family: 'JetBrains Mono', ui-monospace, monospace !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.02em;
    opacity: 0.5;
}

/* -- Gallery (motion.md: brief, purposeful) ------------------------ */
.gallery-wrap {
    animation: fadeIn 0.4s ease-out 0.12s both;
}

/* -- Facts section ------------------------------------------------- */
.facts-section {
    animation: fadeIn 0.4s ease-out 0.18s both;
}
.facts-section h4 {
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    opacity: 0.5;
}
.facts-section p {
    font-size: 0.85rem !important;
    line-height: 1.5;
}

/* -- Buttons (buttons.md: prominent primary, subdued secondary) ---- */
.primary-btn {
    transition: opacity 0.15s ease, transform 0.15s ease !important;
}
.primary-btn:hover {
    opacity: 0.88;
    transform: translateY(-1px);
}
.secondary-btn {
    transition: opacity 0.15s ease, transform 0.15s ease !important;
}
.secondary-btn:hover {
    opacity: 0.88;
    transform: translateY(-1px);
}
"""


def mark(ok: bool) -> str:
    cls = "status-correct" if ok else "status-wrong"
    label = "Correct" if ok else "Incorrect"
    return f'<span class="{cls}">{label}</span>'


def render(r) -> str:
    lines = [f"### {r.question}", f"**Expected answer:** {r.gold}", ""]
    for cond in ("image_only", "rag"):
        if cond in r.answers:
            lines.append(
                f"**{LABELS[cond]}:** {r.answers[cond]} "
                f"({mark(r.correct[cond])})")
    lines += ["", "#### Trust assessment"]
    if r.closed:
        lines.append(
            "Yes/no question. No reliable trust signal available; "
            "the system always answers these.")
    else:
        backed = round(r.support * len(r.neighbours))
        lines.append(
            f"**Support:** {backed} of {len(r.neighbours)} "
            f"retrieved cases mention this answer.")
    lines.append(
        f"**Similarity:** mean cosine {r.similarity:.3f} "
        f"to the retrieved cases.")

    if r.decision == "answer":
        verdict = (
            '<span class="status-answer">Answer.</span> '
            "At least one reference case supports this answer.")
    elif r.decision == "abstain":
        verdict = (
            '<span class="status-abstain">Abstain.</span> '
            "No reference case supports this answer.")
    else:
        verdict = f"**Decision:** {r.decision}"
    lines += ["", verdict]
    return "\n\n".join(lines)


def render_live(r) -> str:
    """Format a LiveResult into markdown for the upload tab."""
    lines = []
    if r.out_of_domain:
        lines.append('<span class="status-wrong">Out of domain.</span> '
                      "The library has nothing similar to this image.")
    lines.append(f"### {r.question}")
    if r.answer is None:
        lines.append("**Retrieval only** (no model configured). "
                      "Retrieved cases are shown below.")
    else:
        lines.append(f"**Answer:** {r.answer}")
        lines += ["", "#### Trust assessment"]
        if r.closed:
            lines.append(
                "Yes/no question. No reliable trust signal available; "
                "the system always answers these.")
        else:
            backed = sum(1 for c in r.cases if c.backs_answer)
            lines.append(
                f"**Support:** {backed} of {len(r.cases)} "
                f"retrieved cases mention this answer.")
        if r.decision == "answer":
            verdict = ('<span class="status-answer">Answer.</span> '
                       "At least one reference case supports this answer.")
        elif r.decision == "abstain":
            verdict = ('<span class="status-abstain">Abstain.</span> '
                       "No reference case supports this answer.")
        else:
            verdict = f"**Decision:** {r.decision}"
        lines += ["", verdict]
    lines.append(
        f"Closest library image: similarity {r.top_similarity:.3f} "
        f"(out-of-domain below {r.ood_threshold:.3f})")
    return "\n\n".join(lines)


def build(backend: DemoBackend, live_mode: bool = False,
          ood_percentile: float = 5.0):
    import gradio as gr

    images = backend.images()
    sorted_images = sorted(images)
    choices = [
        (f"Image {k + 1} \u00b7 {iid[:8]} \u00b7 "
         f"{len(backend.questions(iid))} questions", iid)
        for k, iid in enumerate(sorted_images)]
    run = backend.run
    data_dir = backend.data_dir

    # -- Lazy encoder and live describer (only loaded on first upload) --
    _encoder = [None]

    def get_encoder():
        if _encoder[0] is None:
            from pathrag.embed import PLIPEncoder
            _encoder[0] = PLIPEncoder()
        return _encoder[0]

    _live = [None]

    def get_live():
        if _live[0] is None:
            from pathrag.live import LiveDescriber
            client = None
            if live_mode:
                from pathrag import generate
                client = generate.make_client("anthropic", backend.model)
            _live[0] = LiveDescriber(
                data_dir, get_encoder(), client=client,
                mode=run["mode"], k=run["k"], index=run["index"],
                grid=int(run.get("grid", 4)),
                ood_percentile=ood_percentile)
        return _live[0]

    theme = gr.themes.Base(
        primary_hue="blue",
        secondary_hue="slate",
        neutral_hue="slate",
        font=gr.themes.GoogleFont("Inter"),
        font_mono=gr.themes.GoogleFont("JetBrains Mono"),
    )

    with gr.Blocks(title="pathrag", theme=theme, css=CSS) as app:
        # -- Header: title, subtitle, system metadata ----------------
        gr.Markdown(
            "# pathrag\n\n"
            "Retrieval-augmented pathology question answering\n\n"
            f'<span class="meta-bar">'
            f"PLIP {run['mode']} | {run['index']} index | "
            f"{len(backend.kb.train)} train images | "
            f"top {run['k']} | "
            f"{backend.model} | "
            f"{len(images)} test images"
            f"</span>",
            elem_classes=["header-section"])

        with gr.Tabs():
            # ============ Tab 1: Cached results =======================
            with gr.Tab("Cached results"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1, min_width=360):
                        image_dd = gr.Dropdown(
                            choices=choices, label="Pathology image",
                            value=images[0] if images else None)
                        question_dd = gr.Dropdown(
                            choices=(backend.questions(images[0])
                                     if images else []),
                            label="Question")
                        with gr.Row():
                            ask_btn = gr.Button(
                                "Ask", variant="primary",
                                elem_classes=["primary-btn"])
                            rand_btn = gr.Button(
                                "Random example", variant="secondary",
                                elem_classes=["secondary-btn"])
                        query_img = gr.Image(
                            label="Query image", type="filepath",
                            height=320,
                            value=(str(backend.image_path(images[0]))
                                   if images else None))

                    with gr.Column(scale=1, min_width=360):
                        answer_md = gr.Markdown(
                            "Select an image and a question, "
                            "then press **Ask**.",
                            elem_classes=["result-card"])
                        stats_md = gr.Markdown(
                            elem_classes=["stats-bar"])

                gallery = gr.Gallery(
                    label="Retrieved reference cases",
                    columns=5, height=300,
                    elem_classes=["gallery-wrap"])
                facts_md = gr.Markdown(
                    elem_classes=["facts-section"])

            # ============ Tab 2: Upload your own image ================
            with gr.Tab("Upload your own image"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1, min_width=360):
                        upload_img = gr.Image(
                            type="pil",
                            sources=["upload", "clipboard"],
                            label="Pathology image")
                        upload_q = gr.Textbox(
                            placeholder="Leave empty to describe "
                                        "the image",
                            label="Question")
                        describe_btn = gr.Button(
                            "Describe", variant="primary",
                            elem_classes=["primary-btn"])
                    with gr.Column(scale=1, min_width=360):
                        upload_answer_md = gr.Markdown(
                            "Upload an image, then press **Describe**.",
                            elem_classes=["result-card"])
                        upload_stats_md = gr.Markdown(
                            elem_classes=["stats-bar"])

                upload_gallery = gr.Gallery(
                    label="Retrieved reference cases",
                    columns=5, height=300,
                    elem_classes=["gallery-wrap"])
                upload_facts_md = gr.Markdown(
                    elem_classes=["facts-section"])

        # -- Callbacks: cached tab -----------------------------------
        def on_image(iid):
            qs = backend.questions(iid)
            return (gr.update(choices=qs,
                              value=qs[0] if qs else None),
                    str(backend.image_path(iid)))

        def on_ask(iid, q):
            if not iid or not q:
                return ("Select an image and a question first.",
                        "", [], "")
            r = backend.ask(iid, q)
            items = [
                (str(n.path),
                 f"#{k + 1}  sim {n.similarity:.2f}"
                 + ("  | supports answer" if n.backs_answer else ""))
                for k, n in enumerate(r.neighbours)]
            facts = ["#### Retrieved case descriptions"]
            for k, n in enumerate(r.neighbours):
                shown = (" ".join(n.facts[:6])
                         + (" ..." if len(n.facts) > 6 else ""))
                tag = (" (supports the answer)"
                       if n.backs_answer else "")
                facts.append(f"**Case {k + 1}**{tag}: {shown}")
            stats = (
                f"Retrieval: {r.retrieval_ms:.1f} ms | "
                f"{run['index']} index | "
                f"{run['mode']} mode | k={run['k']}")
            return render(r), stats, items, "\n\n".join(facts)

        def on_random():
            iid = random.choice(images)
            q = random.choice(backend.questions(iid))
            return (
                gr.update(value=iid),
                gr.update(choices=backend.questions(iid), value=q),
                str(backend.image_path(iid)),
                *on_ask(iid, q))

        outs = [answer_md, stats_md, gallery, facts_md]
        image_dd.change(on_image, image_dd, [question_dd, query_img])
        ask_btn.click(on_ask, [image_dd, question_dd], outs)
        rand_btn.click(
            on_random, None,
            [image_dd, question_dd, query_img, *outs])

        # -- Callbacks: upload tab -----------------------------------
        def on_describe(img, question):
            if img is None:
                return ("Upload an image first.", "", [], "")
            try:
                live = get_live()
                r = live.ask(img, question or None)
            except Exception as e:
                return (f"**Error:** {e}", "", [], "")
            items = [
                (str(c.path),
                 f"#{k + 1}  sim {c.similarity:.2f}"
                 + ("  | supports answer" if c.backs_answer else ""))
                for k, c in enumerate(r.cases)]
            facts = ["#### Retrieved case descriptions"]
            for k, c in enumerate(r.cases):
                shown = (" ".join(c.facts[:6])
                         + (" ..." if len(c.facts) > 6 else ""))
                tag = (" (supports the answer)"
                       if c.backs_answer else "")
                facts.append(f"**Case {k + 1}**{tag}: {shown}")
            stats = f"Embed: {r.embed_ms:.0f} ms | " \
                    f"Retrieval: {r.retrieval_ms:.0f} ms"
            if r.generate_ms > 0:
                stats += f" | Generation: {r.generate_ms:.0f} ms"
            return (render_live(r), stats, items,
                    "\n\n".join(facts))

        upload_outs = [upload_answer_md, upload_stats_md,
                       upload_gallery, upload_facts_md]
        describe_btn.click(
            on_describe, [upload_img, upload_q], upload_outs)

    app.get_live = get_live
    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/pathvqa"))
    ap.add_argument("--gen-dir", type=Path, default=Path("runs/gen"))
    ap.add_argument("--model", default=None,
                    help="model folder under --gen-dir (default: newest)")
    ap.add_argument("--live", action="store_true",
                    help="enable answer generation on uploads "
                         "(needs ANTHROPIC_API_KEY)")
    ap.add_argument("--ood-percentile", type=float, default=5.0,
                    help="OOD calibration percentile (default: 5)")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    model_dir = (args.gen_dir / args.model if args.model
                 else newest_model_dir(args.gen_dir))
    backend = DemoBackend(args.data, model_dir)
    print(f"{len(backend.images())} test images with cached answers "
          f"from {model_dir}")
    if args.live:
        print("live mode: uploads will generate answers via API")
    images_dir = str((args.data / "images").resolve())
    app = build(backend, live_mode=args.live,
                ood_percentile=args.ood_percentile)
    if args.live:
        live = app.get_live()
        print(f"OOD threshold: {live.ood_threshold:.4f} "
              f"(percentile {args.ood_percentile})")
    app.launch(server_port=args.port, allowed_paths=[images_dir])


if __name__ == "__main__":
    main()
