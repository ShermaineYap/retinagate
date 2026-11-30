"""RetinaGate demo (Gradio). Run: python app.py"""
from __future__ import annotations

import base64
import json
import os
import re
import sys
import time
from pathlib import Path

import gradio as gr
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from retinagate.inference import Screener, overlay  # noqa: E402

try:  # Hugging Face ZeroGPU hosting: inference runs inside a GPU-decorated function.
    import spaces
    on_zerogpu = spaces.GPU(duration=10)
    ZEROGPU = True
except ImportError:  # running locally: plain function on CPU
    def on_zerogpu(fn):
        return fn
    ZEROGPU = False

screener = Screener(ROOT / "models" / "retinagate_v2.json")
if ZEROGPU:
    screener.backbone.to("cuda")
METRICS_V2 = json.loads((ROOT / "results" / "metrics_v2.json").read_text())
REPO_URL = os.environ.get("REPO_URL", "https://github.com/ShermaineYap/retinagate")


def _summary_md() -> str:
    md = (ROOT / "results" / "SUMMARY.md").read_text()
    md = "\n".join(l for l in md.splitlines() if not l.startswith("!["))
    md = md.replace("](../", f"]({REPO_URL}/blob/main/")
    return re.sub(r"\]\((\w+\.md)\)", rf"]({REPO_URL}/blob/main/results/\1)", md)


SUMMARY_MD = _summary_md()
LOGO_B64 = base64.b64encode((ROOT / "brand" / "favicon.png").read_bytes()).decode()
EXAMPLES = json.loads((ROOT / "app_assets" / "examples.json").read_text())

def _not_graded_image() -> Image.Image:
    """Placeholder score map for 'retake' (a real image, so example caching works)."""
    from PIL import ImageDraw
    im = Image.new("RGB", (448, 448), (38, 44, 52))
    d = ImageDraw.Draw(im)
    d.text((224, 214), "Photo not graded", fill=(200, 205, 210), anchor="mm")
    d.text((224, 238), "no score map", fill=(150, 155, 160), anchor="mm")
    return im


NOT_GRADED = _not_graded_image()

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
    """What happened to eyes given this decision on the untouched EyePACS test set."""
    o = METRICS_V2["v2"]["decision_outcomes"][decision]
    n, ref = o["n"], o["referable"]
    if n == 0:
        return "This answer never occurred on the untouched EyePACS test set."
    pct = 100 * ref / n
    label = {"refer": "were confirmed referable by expert graders",
             "no_refer": "were actually referable (missed)",
             "uncertain": "were referable",
             "retake": "were graded referable by experts"}[decision]
    return (f"On the untouched EyePACS test set (USA), {n:,} photos got this answer; "
            f"<b>{pct:.1f}%</b> of them {label}.")


@on_zerogpu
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
        <span>P(referable DR) <b>{"not graded" if r['decision'] == "retake" else f"{r['p_referable']:.2f}"}</b></span>
        <span>P(ungradable) <b>{r['p_ungradable']:.2f}</b></span>
        <span>{time.time()-t0:.1f} s</span>
      </div>
      <div class='rule'>Rule: retake if P(ungradable) ≥ {th['gate']:.3f} ·
        clear if P(referable) &lt; {th['t_lo']:.2f} · refer if ≥ {th['t_hi']:.2f} ·
        otherwise human grader. Thresholds frozen on validation data.</div>
      <div class='ext'>{external_rate(r['decision'])}</div>
    </div>"""
    heat = NOT_GRADED if r["decision"] == "retake" else overlay(r["preprocessed"], r["contribution_map"])
    return html, r["preprocessed"], heat


CSS = """
.card{padding:18px 22px;border-radius:14px;background:var(--block-background-fill);
      box-shadow:0 1px 3px rgba(0,0,0,.08)}
.decision{font-size:1.65rem;font-weight:700;letter-spacing:-.01em;margin-bottom:4px}
.desc{font-size:1rem;margin-bottom:12px}
.nums{display:flex;gap:22px;flex-wrap:wrap;font-size:.95rem;margin-bottom:10px}
.rule{font-size:.82rem;opacity:.75;margin-bottom:8px}
.ext{font-size:.9rem;padding:8px 10px;border-radius:8px;background:rgba(127,127,127,.09)}
.banner{padding:10px 14px;border-radius:10px;background:#fff4d6;font-size:.9rem}
.banner, .banner *{color:#5c4400 !important}
.hdr{display:flex;gap:16px;align-items:center;margin:4px 0 6px}
.hdr img{width:58px;height:58px;border-radius:14px}
.hdr .name{font-size:1.9rem;font-weight:800;letter-spacing:-.02em;line-height:1.1}
.hdr .name span{color:#14a38b}
.hdr .tag{font-size:.98rem;opacity:.8}
"""

theme = gr.themes.Soft(primary_hue="teal", neutral_hue="slate",
                       font=[gr.themes.GoogleFont("Inter"), "sans-serif"])

with gr.Blocks(title="RetinaGate") as demo:
    gr.HTML(f"<div class='hdr'><img src='data:image/png;base64,{LOGO_B64}' alt=''>"
            "<div><div class='name'>Retina<span>Gate</span></div><div class='tag'>Referable "
            "diabetic-retinopathy screening that says <i>retake</i> or <i>ask a human</i> "
            "instead of guessing.</div></div></div>")
    gr.HTML("<div class='banner'><b>Research prototype, not a medical device.</b> "
            "Do not use for clinical decisions. Photos you upload are processed in memory "
            "and not stored.</div>")
    with gr.Tab("Screen a photo"):
        # Outputs are created first (unrendered) so the examples can target them.
        card = gr.HTML(render=False)
        pre = gr.Image(label="Model input", height=260, render=False)
        heat = gr.Image(label="Score map (red = towards refer)", height=260, render=False)
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Image(type="pil", label="Fundus photo", height=340)
                btn = gr.Button("Screen", variant="primary")
                gr.Examples([[str(ROOT / e["path"])] for e in EXAMPLES], inputs=[inp],
                            label="Held-out examples (expert grade in each caption), "
                                  "including one known miss",
                            example_labels=[e["label"] for e in EXAMPLES],
                            fn=screen, outputs=[card, pre, heat], run_on_click=True,
                            cache_examples=ZEROGPU, cache_mode="lazy")
            with gr.Column(scale=1):
                card.render()
                with gr.Row():
                    pre.render()
                    heat.render()
                gr.Markdown("The map is an exact decomposition, not a post-hoc estimate: the "
                            "model's score is the average of one score per image region, and "
                            "each region is coloured by its own score. It shows what drove "
                            "this model, not where disease is.")
        btn.click(screen, inp, [card, pre, heat])
    with gr.Tab("How well does it work?"):
        gr.Image(str(ROOT / "results" / "figures" / "summary_auroc.png"), show_label=False)
        gr.Markdown(SUMMARY_MD)
    with gr.Tab("About, limits and harms"):
        gr.Markdown((ROOT / "app_assets" / "about.md").read_text())

if __name__ == "__main__":
    demo.launch(theme=theme, css=CSS)
