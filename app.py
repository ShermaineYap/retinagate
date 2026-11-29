"""RetinaGate demo (Gradio). Run: python app.py"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import gradio as gr
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from retinagate.inference import Screener, overlay  # noqa: E402

screener = Screener(ROOT / "models" / "retinagate.json")
METRICS = json.loads((ROOT / "results" / "metrics.json").read_text())
RESULTS_MD = (ROOT / "results" / "RESULTS.md").read_text()
EXAMPLES = json.loads((ROOT / "app_assets" / "examples.json").read_text())

CARDS = {
    "refer": ("Refer to an eye specialist", "#b3261e",
              "Signs consistent with referable diabetic retinopathy (moderate or worse)."),
    "no_refer": ("No referable retinopathy found", "#1e6b52",
                 "Continue routine diabetic eye screening. This does not rule out other eye "
                 "disease or mild retinopathy."),
    "uncertain": ("Uncertain: send to a human grader", "#9a6700",
                  "The model's score falls in the band where it was not reliable on "
                  "validation data, so it does not decide."),
    "retake": ("Retake the photo", "#4a4f8c",
               "The photo looks too poor to grade (blur, darkness, glare or off-centre). "
               "No disease grade is given."),
}


def external_rate(decision: str) -> str:
    """What happened to eyes given this decision on the two unseen Indian test sets."""
    n = ref = 0
    for k in ["aptos", "idrid"]:
        o = METRICS["tests"][k]["decision_outcomes"][decision]
        n += o["n"]
        ref += o["referable"]
    if n == 0:
        return "This decision never occurred on the external test sets."
    pct = 100 * ref / n
    label = {"refer": "were confirmed referable by expert graders",
             "no_refer": "were actually referable (missed)",
             "uncertain": "were referable",
             "retake": "were graded referable by experts"}[decision]
    return (f"On {n:,} external test photos (APTOS + IDRiD, India, never seen in training) "
            f"that got this answer, <b>{pct:.1f}%</b> {label}.")


def screen(img: Image.Image | None):
    if img is None:
        return "<div class='card'>Upload a fundus photo or pick an example.</div>", None, None
    t0 = time.time()
    r = screener(img)
    title, color, desc = CARDS[r["decision"]]
    th = r["thresholds"]
    html = f"""
    <div class='card' style='border-left:8px solid {color}'>
      <div class='decision' style='color:{color}'>{title}</div>
      <div class='desc'>{desc}</div>
      <div class='nums'>
        <span>P(referable DR) <b>{r['p_referable']:.2f}</b></span>
        <span>P(ungradable) <b>{r['p_ungradable']:.2f}</b></span>
        <span>{time.time()-t0:.1f} s on CPU</span>
      </div>
      <div class='rule'>Rule: retake if P(ungradable) ≥ {th['gate']:.2f} ·
        clear if P(referable) &lt; {th['t_lo']:.2f} · refer if ≥ {th['t_hi']:.2f} ·
        otherwise human grader. Thresholds frozen on validation data.</div>
      <div class='ext'>{external_rate(r['decision'])}</div>
    </div>"""
    heat = overlay(r["preprocessed"], r["contribution_map"])
    return html, r["preprocessed"], heat


CSS = """
.card{padding:18px 22px;border-radius:14px;background:var(--block-background-fill);
      box-shadow:0 1px 3px rgba(0,0,0,.08)}
.decision{font-size:1.65rem;font-weight:700;letter-spacing:-.01em;margin-bottom:4px}
.desc{font-size:1rem;margin-bottom:12px}
.nums{display:flex;gap:22px;flex-wrap:wrap;font-size:.95rem;margin-bottom:10px}
.rule{font-size:.82rem;opacity:.75;margin-bottom:8px}
.ext{font-size:.9rem;padding:8px 10px;border-radius:8px;background:rgba(127,127,127,.09)}
.banner{padding:10px 14px;border-radius:10px;background:#fff4d6;color:#5c4400;font-size:.9rem}
#title h1{margin-bottom:0}
"""

theme = gr.themes.Soft(primary_hue="teal", neutral_hue="slate",
                       font=[gr.themes.GoogleFont("Inter"), "sans-serif"])

with gr.Blocks(title="RetinaGate") as demo:
    gr.Markdown("# RetinaGate\nReferable diabetic-retinopathy screening that says *retake* "
                "or *ask a human* instead of guessing.", elem_id="title")
    gr.HTML("<div class='banner'><b>Research prototype, not a medical device.</b> "
            "Do not use for clinical decisions. Photos you upload are processed in memory "
            "and not stored.</div>")
    with gr.Tab("Screen a photo"):
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Image(type="pil", label="Fundus photo", height=340)
                btn = gr.Button("Screen", variant="primary")
                gr.Examples([[e["path"]] for e in EXAMPLES], inputs=[inp],
                            label="Examples (expert grade shown in caption below)",
                            example_labels=[e["label"] for e in EXAMPLES])
            with gr.Column(scale=1):
                card = gr.HTML()
                with gr.Row():
                    pre = gr.Image(label="What the model sees (cropped)", height=260)
                    heat = gr.Image(label="Where the score comes from (red: towards refer)",
                                    height=260)
                gr.Markdown("The map is an exact decomposition, not a post-hoc estimate: the "
                            "model's score is the average of one score per image region, and "
                            "each region is coloured by its own score. It shows what drove "
                            "this model, not where disease is.")
        btn.click(screen, inp, [card, pre, heat])
        inp.change(screen, inp, [card, pre, heat])
    with gr.Tab("How well does it work?"):
        gr.Image(str(ROOT / "results" / "figures" / "evaluation.png"), show_label=False)
        gr.Markdown(RESULTS_MD)
    with gr.Tab("About, limits and harms"):
        gr.Markdown((ROOT / "app_assets" / "about.md").read_text())

if __name__ == "__main__":
    demo.launch(theme=theme, css=CSS)
