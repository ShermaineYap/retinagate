"""Build the submission video: narration (Piper), live app recordings (Playwright), slides, captions (ASS)."""
import json
import subprocess
import wave
from pathlib import Path

from playwright.sync_api import sync_playwright

V = Path("/home/claude/video")
W = V / "work"
W.mkdir(exist_ok=True)
VOICE = V / "voices/en_US-lessac-high.onnx"

SEGMENTS = [
    ("app1", "This is RetinaGate, running live. A nurse uploads one fundus photo, and in under a "
             "second it gives one of four answers. This eye has proliferative retinopathy: refer. "
             "This healthy eye: no referable retinopathy. Each answer shows how often it was right "
             "on photos the model never saw."),
    ("app2", "When a photo is too poor to grade, it asks for a retake instead of guessing. When the "
             "score falls in the band where it was unreliable, it hands the photo to a human grader. "
             "And here is a moderate case that it misses. We show that too."),
    ("problem", "Why this matters. One in six Malaysian adults has diabetes, and in one Kuala Lumpur "
                "study, almost thirty percent of patients already had retinopathy at their first "
                "eye test. Grader time is the bottleneck."),
    ("method", "The method is simple on purpose. Crop the photo, run a frozen ImageNet ConvNeXt, and "
               "read the features with two logistic heads: one for gradability, one for referable "
               "disease. Thresholds come from targets written down before seeing any data, and every "
               "model is frozen in git before its test set is scored."),
    ("chart", "Version one looked excellent on validation: zero point nine seven. On held-out sets "
              "the ranking mostly held, but the thresholds did not. Digging in, we found a shortcut "
              "in the D D R dataset. In its training and validation splits, one image series "
              "contains only healthy eyes, so the model could pass by recognising the series. "
              "Version two removes it, and we committed its protocol before downloading a fourth "
              "dataset: three thousand EyePACS photos from the United States."),
    ("eyepacs", "On that untouched set, the AUROC is zero point eight. A plain threshold misses "
                "fifty-six referable eyes per thousand. The four-way policy misses twenty-one, by "
                "sending forty percent of photos to a human. Four of a hundred and twenty-six severe "
                "eyes were cleared. And re-saving photos as low-quality JPEG changes a third of "
                "decisions."),
    ("limits", "So this is not ready to replace graders. It has not been tested on Malaysian "
               "patients or smartphone cameras, and compression matters. With another month: "
               "fine-tune with compression augmentation, test on handheld cameras, and validate "
               "with a Malaysian clinic."),
    ("end", "RetinaGate. Every number reproduces on a laptop CPU, with one command."),
]
# On-screen captions (number words written as numerals)
CAPTION_FIX = {"zero point nine seven": "0.97", "zero point eight": "0.80", "D D R": "DDR",
               "fifty-six": "56", "twenty-one": "21", "forty percent": "40%",
               "Four of a hundred and twenty-six": "4 of 126", "three thousand": "3,000",
               "almost thirty percent": "almost 30%"}


def tts(name, text):
    out = W / f"{name}.wav"
    subprocess.run(["python3", "-m", "piper", "-m", str(VOICE), "-f", str(out),
                    "--length-scale", "1.0", "--sentence-silence", "0.25"],
                   input=text.encode(), check=True, capture_output=True)
    with wave.open(str(out)) as w:
        return out, w.getnframes() / w.getframerate()


def record_app(durations):
    """Record the two live-app segments, pacing clicks to the narration."""
    with sync_playwright() as p:
        b = p.chromium.launch()
        for seg, clicks in [("app1", [(0, None), (0.30, 0), (0.62, 2)]),
                            ("app2", [(0.0, 4), (0.33, 3), (0.66, 5)])]:
            total = durations[seg] + 0.8
            ctx = b.new_context(viewport={"width": 1366, "height": 768},
                                record_video_dir=str(W / f"rec_{seg}"),
                                record_video_size={"width": 1366, "height": 768})
            pg = ctx.new_page()
            pg.goto("http://127.0.0.1:7860/", wait_until="networkidle")
            pg.wait_for_timeout(1500)
            t0 = pg.evaluate("performance.now()")
            ex = pg.locator(".gallery button, button.gallery-item, [data-testid='examples'] button")
            for frac, idx in clicks:
                target = t0 + frac * total * 1000
                now = pg.evaluate("performance.now()")
                if target > now:
                    pg.wait_for_timeout(target - now)
                if idx is not None:
                    ex.nth(idx).click()
            end = t0 + total * 1000
            now = pg.evaluate("performance.now()")
            pg.wait_for_timeout(max(0, end - now) + 300)
            vid = pg.video.path()
            ctx.close()
            # trim the page-load lead-in (1.5 s + load) from the start
            lead = json.loads(json.dumps(1.9))
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(lead), "-i", vid,
                            "-t", str(total), "-r", "30", "-vf", "scale=1920:1080:flags=lanczos",
                            str(W / f"{seg}_raw.mp4")], check=True)
        b.close()


def ass_time(t):
    h, m, s = int(t // 3600), int(t % 3600 // 60), t % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def captions(timeline):
    head = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Inter,40,&H00FFFFFF,&H00FFFFFF,&H00000000,&HB0102A36,0,0,0,0,100,100,0,0,3,14,0,2,160,160,44,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []
    for start, dur, text in timeline:
        for k, v in CAPTION_FIX.items():
            text = text.replace(k, v)
        words = text.split()
        chunks, cur = [], []
        for w in words:
            cur.append(w)
            if len(" ".join(cur)) > 62 or w.endswith((".", ":", "?")):
                chunks.append(" ".join(cur))
                cur = []
        if cur:
            chunks.append(" ".join(cur))
        total_chars = sum(len(c) for c in chunks)
        t = start + 0.15
        for c in chunks:
            d = (dur - 0.3) * len(c) / total_chars
            lines.append(f"Dialogue: 0,{ass_time(t)},{ass_time(t + d)},Default,,0,0,0,,{c}")
            t += d
    (W / "captions.ass").write_text(head + "\n".join(lines) + "\n")


def main():
    durs, wavs = {}, {}
    for name, text in SEGMENTS:
        wavs[name], durs[name] = tts(name, text)
        print(name, round(durs[name], 1), "s")
    record_app(durs)
    parts, timeline, t = [], [], 0.0
    for name, text in SEGMENTS:
        seg_len = durs[name] + 0.8
        out = W / f"seg_{name}.mp4"
        if name.startswith("app"):
            vin = ["-i", str(W / f"{name}_raw.mp4")]
        else:
            vin = ["-loop", "1", "-framerate", "30", "-i", str(V / "slides" / f"{name}.png")]
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *vin, "-i", str(wavs[name]),
                        "-filter_complex",
                        f"[0:v]scale=1920:1080,format=yuv420p,tpad=stop_mode=clone:stop_duration=5[v];"
                        f"[1:a]adelay=300|300,apad,aresample=48000[a]",
                        "-map", "[v]", "-map", "[a]", "-t", f"{seg_len:.2f}", "-r", "30",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                        "-c:a", "aac", "-b:a", "160k", "-ac", "2", str(out)], check=True)
        parts.append(out)
        timeline.append((t + 0.3, durs[name], text))
        t += seg_len
    (W / "concat.txt").write_text("".join(f"file '{p}'\n" for p in parts))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i",
                    str(W / "concat.txt"), "-c", "copy", str(W / "joined.mp4")], check=True)
    captions(timeline)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(W / "joined.mp4"),
                    "-vf", f"ass={W / 'captions.ass'}", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "20", "-c:a", "copy", "-movflags", "+faststart",
                    str(V / "retinagate_demo.mp4")], check=True)
    print("total", round(t, 1), "s ->", V / "retinagate_demo.mp4")


if __name__ == "__main__":
    main()
