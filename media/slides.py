"""Render the video slides (1920x1080 PNG) from HTML with Playwright."""
import base64
from pathlib import Path

from playwright.sync_api import sync_playwright

R = Path("/home/claude/retinagate")
OUT = Path("/home/claude/video/slides")
OUT.mkdir(parents=True, exist_ok=True)


def b64(p):
    return base64.b64encode(Path(p).read_bytes()).decode()


LOGO = b64(R / "brand/logo_mark.png")
CHART = b64(R / "results/figures/summary_auroc.png")

BASE = """<html><head><style>
@font-face{font-family:I;src:local('Inter')}
body{margin:0;width:1920px;height:1080px;background:#0d2633;color:#fff;font-family:Inter,sans-serif;
     display:flex;flex-direction:column;justify-content:center;padding:0 150px;box-sizing:border-box}
.k{color:#45d6bb;font-weight:700;letter-spacing:.14em;text-transform:uppercase;font-size:30px;margin-bottom:26px}
h1{font-size:76px;line-height:1.08;margin:0 0 40px;letter-spacing:-.02em;font-weight:800}
.big{display:flex;gap:70px;margin-top:10px}
.big div{flex:1}
.n{font-size:118px;font-weight:800;color:#f6b26b;letter-spacing:-.03em;line-height:1}
.l{font-size:30px;color:#bcd0d9;margin-top:14px;line-height:1.35}
.src{position:absolute;bottom:60px;left:150px;font-size:22px;color:#7f9aa6}
ul{margin:0;padding-left:0;list-style:none}
li{font-size:38px;line-height:1.35;margin:0 0 26px;color:#e6eef1;padding-left:46px;position:relative}
li:before{content:'';position:absolute;left:0;top:18px;width:20px;height:20px;border-radius:5px;background:#45d6bb}
li b{color:#fff}
table{border-collapse:collapse;font-size:36px;width:100%}
td{padding:18px 10px;border-bottom:1px solid #24485a;color:#e6eef1}
td.v{text-align:right;font-weight:800;color:#fff}
td.hl{color:#f6b26b}
</style></head><body>%s</body></html>"""

SLIDES = {
    "problem": """<div class='k'>The problem</div>
<h1>Diabetic eye disease is silent.<br>Graders are scarce.</h1>
<div class='big'>
 <div><div class='n'>15.6%</div><div class='l'>of Malaysian adults have diabetes, about one in six (NHMS 2023)</div></div>
 <div><div class='n'>29.2%</div><div class='l'>already had retinopathy at their first eye test (Kuala Lumpur study)</div></div>
 <div><div class='n'>1 grader</div><div class='l'>must read every screening photo, which is the bottleneck</div></div>
</div>
<div class='src'>Sources: NHMS 2023 fact sheet, MOH Malaysia; PMC3340716</div>""",
    "method": """<div class='k'>Method: simple on purpose</div>
<h1>Frozen features, two linear heads,<br>thresholds written down first</h1>
<ul>
<li>Crop to the retina → frozen <b>ConvNeXt-Tiny</b> (ImageNet only, never saw a retina)</li>
<li>Two logistic heads: <b>gradability</b> and <b>referable DR</b> (grade 2+), calibrated</li>
<li>Targets fixed in advance: clear at 97% sensitivity, refer at 95% specificity, else <b>human</b></li>
<li>Every model <b>frozen and committed to git</b> before its test set was scored</li>
</ul>""",
    "chart": """<div style='display:flex;justify-content:center'><img src='data:image/png;base64,""" + CHART + """' style='width:1560px;border-radius:18px;background:#fff;padding:24px'></div>""",
    "eyepacs": """<div class='k'>v2 on 2,999 untouched EyePACS photos (USA)</div>
<h1>Honest numbers</h1>
<table>
<tr><td>AUROC, referable DR</td><td class='v'>0.797 <span style='font-weight:400;color:#9fb8c4;font-size:28px'>(0.776–0.819)</span></td></tr>
<tr><td>Missed referable eyes per 1,000: plain threshold</td><td class='v'>56</td></tr>
<tr><td class='hl'>Missed referable eyes per 1,000: four-way policy</td><td class='v hl'>21</td></tr>
<tr><td>Sent to a human grader per 1,000</td><td class='v'>401</td></tr>
<tr><td>Severe or proliferative eyes auto-cleared</td><td class='v'>4 of 126</td></tr>
<tr><td>Decisions changed by JPEG quality 70 (exploratory)</td><td class='v'>33.5%</td></tr>
</table>""",
    "limits": """<div class='k'>Limits, harms, next month</div>
<h1>Not ready to replace graders</h1>
<ul>
<li>Worst harm: a <b>falsely cleared</b> eye, so misses are reported per 1,000 and by grade</li>
<li><b>Not tested</b> on Malaysian patients, smartphone or handheld cameras, or children</li>
<li><b>Compression matters</b>: upload the camera's original file</li>
<li>Next month: fine-tune with compression augmentation, test on handheld cameras (mBRSET), validate with a <b>Malaysian clinic</b></li>
</ul>""",
    "end": """<div style='display:flex;align-items:center;gap:60px'>
<img src='data:image/png;base64,""" + LOGO + """' style='width:300px;height:300px'>
<div><div style='font-size:110px;font-weight:800;letter-spacing:-.03em'>Retina<span style='color:#45d6bb'>Gate</span></div>
<div style='font-size:38px;color:#bcd0d9;margin-top:10px'>Refer, clear, retake, or ask a human.</div>
<div style='font-size:30px;color:#7f9aa6;margin-top:40px'>Reproduces on a laptop CPU: <span style='color:#fff;font-family:monospace'>make all</span></div>
<div style='font-size:30px;color:#7f9aa6;margin-top:10px'>Shermaine Yap · APU, Malaysia · AI for Medicine 2026</div>
<div style='font-size:24px;color:#7f9aa6;margin-top:30px'>Research prototype, not a medical device</div></div></div>""",
}

with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1920, "height": 1080})
    for name, body in SLIDES.items():
        pg.set_content(BASE.replace("%s", body))
        pg.wait_for_timeout(300)
        pg.screenshot(path=str(OUT / f"{name}.png"))
        print(name)
    b.close()
