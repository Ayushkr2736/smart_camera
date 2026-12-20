"""Render the demo video from REAL system outputs (results.json).

    python scripts/capture_demo_outputs.py WORK/results.json
    python scripts/make_demo_video.py --work WORK --out docs/demo_video.mp4 [--narrate]

Silent by default (the shipped video is silent); scene length then follows the
amount of on-screen text. --narrate adds a synthetic voice via macOS `say`.
Needs ffmpeg. Fonts: Arial/Menlo on macOS, DejaVu on Linux, else Pillow's default.
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--project", type=Path, default=Path(__file__).resolve().parent.parent)
ap.add_argument("--work", type=Path, required=True, help="folder with results.json; scratch files go here")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--narrate", action="store_true", help="add a voice-over with macOS `say`")
args = ap.parse_args()
PROJ, WORK, OUT = args.project, args.work, args.out
R = json.loads((WORK / "results.json").read_text())
W, H = 1920, 1080
BG, FG, MUTED, ACC = (17, 20, 28), (236, 239, 244), (150, 158, 172), (94, 177, 255)
GREEN, AMBER, RED = (72, 199, 116), (245, 176, 65), (239, 83, 80)


def first_font(*paths):
    return next((p for p in paths if Path(p).exists()), None)


F = first_font("/System/Library/Fonts/Supplemental/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
FB = first_font("/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
MONO = first_font("/System/Library/Fonts/Menlo.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")


def font(p, s):
    return ImageFont.truetype(p, s) if p else ImageFont.load_default(s)


VOICE = None
if args.narrate:
    if not shutil.which("say"):
        raise SystemExit("--narrate needs macOS `say`")
    voices = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
    VOICE = next((v for v in ("Samantha", "Daniel", "Aman") if v in voices), None)


def canvas(title=None, kicker=None):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    if kicker: d.text((80, 50), kicker.upper(), font=font(FB, 26), fill=ACC)
    if title: d.text((80, 88), title, font=font(FB, 54), fill=FG)
    d.text((W - 80, H - 50), "smart camera · parent → children swarm · offline, CPU", font=font(F, 22),
           fill=MUTED, anchor="rs")
    return im, d


def wrap(d, text, f, width):
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if d.textlength(t, font=f) > width and cur: lines.append(cur); cur = w
        else: cur = t
    return lines + [cur] if cur else lines


def bullets(d, items, x, y, width, size=34, gap=18):
    f = font(F, size)
    for it in items:
        color = FG
        if isinstance(it, tuple): it, color = it
        for i, line in enumerate(wrap(d, it, f, width - 40)):
            if i == 0: d.ellipse((x, y + size * 0.35, x + 12, y + size * 0.35 + 12), fill=ACC)
            d.text((x + 34, y), line, font=f, fill=color); y += size + 8
        y += gap
    return y


def frame_panel(key, title, kicker, verdict, vcolor, extra):
    im, d = canvas(title, kicker)
    img = Image.open(PROJ / "demo" / f"{key}.jpg").convert("RGB")
    s = min(1060 / img.width, 820 / img.height); sw, sh = int(img.width * s), int(img.height * s)
    img = img.resize((sw, sh)); di = ImageDraw.Draw(img)
    for o in R[key]["objects"]:
        x1, y1, x2, y2 = [v * s for v in o["xyxy"]]
        wrong = key == "3_failure" and o["acted"]
        c = RED if wrong else (GREEN if o["acted"] else AMBER)
        di.rectangle((x1, y1, x2, y2), outline=c, width=6)
        lab = f"{o['part_name'] or 'unknown'}  {o['action']}"
        tw = di.textlength(lab, font=font(FB, 26))
        di.rectangle((x1, max(0, y1 - 38), x1 + tw + 20, max(0, y1 - 38) + 38), fill=c)
        di.text((x1 + 10, max(0, y1 - 38) + 5), lab, font=font(FB, 26), fill=(10, 10, 10))
    im.paste(img, (80 + (1060 - sw) // 2, 190 + (820 - sh) // 2))
    x = 80 + 1060 + 60; y = 200
    d.rounded_rectangle((x, y, W - 80, y + 70), 14, fill=vcolor)
    d.text((x + 24, y + 14), verdict, font=font(FB, 36), fill=(10, 10, 10)); y += 100
    mf = font(MONO, 25)
    for o in R[key]["objects"][:2]:
        rows = [("part", f"{o['part_id'] or '-'}  {o['part_name'] or 'unknown'}"),
                ("detect conf", f"{o['det_confidence']:.2f}"),
                ("similarity", "-" if o["similarity"] is None else f"{o['similarity']:.2f}"),
                ("P(decision)", "-" if o["decide_confidence"] is None else f"{o['decide_confidence']:.3f}"),
                ("action", f"{o['action']}  (acted={o['acted']})")]
        for k, v in rows:
            d.text((x, y), f"{k:<12}", font=mf, fill=MUTED); d.text((x + 230, y), v, font=mf, fill=FG); y += 36
        for line in wrap(d, "reason: " + o["reason"], mf, W - 80 - x)[:2]:
            d.text((x, y), line, font=mf, fill=ACC); y += 36
        y += 22
    lat = R[key]["latency_ms"]
    d.text((x, y), f"latency  see {lat['see']:.0f} ms · recognise {lat['recognise']:.0f} ms · "
                   f"decide {lat['decide']:.0f} ms", font=font(F, 26), fill=MUTED); y += 50
    for e in extra:
        for line in wrap(d, e, font(F, 30), W - 80 - x):
            d.text((x, y), line, font=font(F, 30), fill=FG); y += 40
    return im


def table(d, rows, x, y, widths, size=31, head=True):
    for r_i, row in enumerate(rows):
        cx = x
        for c_i, cell in enumerate(row):
            bold = head and r_i == 0
            d.text((cx, y), cell, font=font(FB if bold or (c_i == 1 and r_i > 0) else F, size),
                   fill=MUTED if bold else (FG if c_i else (200, 205, 215)))
            cx += widths[c_i]
        y += size + 22
        if r_i == 0: d.line((x, y - 10, x + sum(widths) - 40, y - 10), fill=(60, 66, 80), width=2)
    return y


scenes = []

im, d = canvas()
d.text((80, 330), "Smart camera that recognises parts", font=font(FB, 76), fill=FG)
d.text((80, 430), "One parent model teaches three small child models", font=font(F, 44), fill=ACC)
bullets(d, ["Offline at run time, laptop CPU, Docker Compose",
            "Parent: Qwen2.5-VL-3B (Ollama) · Children: YOLO11n · DINOv2-small · SmolLM2-360M",
            "Every child returns a confidence; anything unsure goes to a human"], 80, 540, 1700)
scenes.append((im, "This is a smart camera that recognises workbench parts, looks them up in a local catalogue, "
                   "and logs them. Everything runs offline, on a laptop C P U. One large parent model taught three "
                   "small child models, and a plain Python orchestrator chains them together."))

im, d = canvas("Architecture", "1 · how it fits together")
arch = Image.open(PROJ / "docs" / "architecture.png").convert("RGB")
s = min(1760 / arch.width, 800 / arch.height); arch = arch.resize((int(arch.width * s), int(arch.height * s)))
im.paste(arch, ((W - arch.width) // 2, 180))
scenes.append((im, "The parent is Qwen 2.5 V L, three billion parameters, running locally in Ollama. It labelled four "
                   "hundred and sixty seven raw photos, and wrote decision examples. Child one, See, is YOLO eleven "
                   "nano, trained on the parent's boxes. Child two, Recognise, is DINO v2 small, with a similarity "
                   "index over parent labelled crops. Child three, Decide, is Smol L M 2, 360 million parameters, "
                   "fine tuned on the parent's decision traces to make tool calls against a SQLite catalogue. "
                   "Every child is at least ten times smaller than the parent."))

im, d = canvas("Offline by design, safe by default", "2 · run time")
y = bullets(d, ["4 containers: orchestrator + see + recognise + decide (docker compose up)",
                "Children sit on an internal Docker network: no route to the internet",
                "offline_guard blocks every non-private socket; weights load only from ./artifacts",
                "Children talk only to the orchestrator, through versioned JSON schemas"], 80, 200, 1760)
d.text((80, y + 20), "Safety gates (orchestrator)", font=font(FB, 40), fill=ACC)
table(d, [["Gate", "Rule", ""], ["G1", "detection confidence ≥ 0.5", ""], ["G2", "known object: similarity ≥ 0.59 (calibrated on val)", ""],
          ["G3", "P(correct match) ≥ 0.72", ""], ["G4", "P(decision) ≥ 0.80", ""],
          ["G5", "any child error, timeout or bad JSON → fail closed", ""]], 80, y + 90, [140, 1400, 10])
scenes.append((im, "At run time the children are separate containers on an internal Docker network, with no route to "
                   "the internet, and an offline guard blocks outbound sockets. Every child returns a confidence. Five "
                   "gates decide whether the system may act on its own. Anything unsure, unknown, or broken goes to a "
                   "human review queue."))

o = R["1_normal"]["objects"][0]
scenes.append((frame_panel("1_normal", "Normal case: logged autonomously", "3 · demo", "LOGGED · correct", GREEN,
                           ["Decide called lookup_part, read the record (active, not restricted), then log_part."]),
               f"Normal case. The detector finds a screwdriver with confidence {o['det_confidence']:.2f}. Recognise "
               f"matches it to part P S C R 0 2, with similarity {o['similarity']:.2f}. Decide looks the part up, sees "
               f"that it is active and not restricted, and logs it, with probability {o['decide_confidence']:.3f}. "
               "Perception took about a hundred milliseconds. The decision took about three seconds."))

o = R["2_low_confidence"]["objects"][0]
scenes.append((frame_panel("2_low_confidence", "Low confidence: escalated to a human", "4 · demo",
                           "ESCALATED · human queue", AMBER,
                           ["Not in the catalogue. It never reaches the language model."]),
               f"Low confidence case. This apple is not in the catalogue. Its similarity is {o['similarity']:.2f}, far "
               "below the threshold calibrated on validation data, so it never reaches the language model. It goes "
               "straight to the human review queue, in about ninety milliseconds."))

c = R["corrupt"]
scenes.append((frame_panel("3_failure", "Failure case: a phone logged as a calculator", "5 · demo",
                           "WRONG autonomous action", RED,
                           [f"Corrupted frame → status '{c['status']}', {len(c['objects'])} objects, nothing logged "
                            "(fails closed)."]),
               "Failure case. This mobile phone is not in the catalogue, but it matched the calculator with similarity "
               "0.74, above both thresholds, and it was logged. This is the only wrong autonomous action on the whole "
               "test set. A phone and a calculator are both flat rectangles with buttons. The fix is near miss "
               "negatives in the gallery. A corrupted frame, on the other hand, fails closed. Its status is degraded, "
               "and nothing is logged."))

im, d = canvas("The hardest part: distilling child 3", "6 · what the evaluation caught")
table(d, [["Version", "Change", "Accuracy", "Attention notes", "To human"],
          ["v1", "teacher answers in one step", "0.825", "0.00", "–"],
          ["v2", "teacher answers note_requires_check first", "0.850", "0.74", "58%"],
          ["v3", "clean parent notes (first version)", "0.765", "0.26", "61%"],
          ["final", "fixed cleaning + 360 focused parent traces", "0.982", "0.96", "4.5%"]],
      80, 200, [180, 820, 240, 300, 200])
bullets(d, ["The parent's own text contradicted its labels: 25 of 84 'routine' notes asked for a check",
            "The cleaning first removed status-flag examples, so the student logged a quarantined drill",
            "The student now beats its teacher: 0.982 vs 0.555 against the written policy"], 80, 560, 1760)
scenes.append((im, "The hardest part was child three. The first version learned to log parts that needed a check, "
                   "because the teacher rarely flagged them. Later, in the full chain, the model was unsure, and I found "
                   "the parent's own notes contradicted their labels. Cleaning them first caused a new bug, which the "
                   "evaluation also caught. After fixing that, and asking the parent for more examples where the "
                   "student was weak, accuracy reached 0.98, against 0.56 for the teacher itself."))

im, d = canvas("Results on the held-out test set", "7 · numbers")
table(d, [["Target", "Result"],
          ["Child 1 · detection mAP@0.5 vs parent labels", "0.528"],
          ["Child 2 · top-1 match (vs human labels)", "0.831  (0.907)"],
          ["Child 3 · tool-call accuracy vs policy", "0.982"],
          ["Unknown objects escalated", "99% of crops · 97% end to end"],
          ["Latency per frame, CPU (perception)", "79 ms p50 · 155 ms p95"],
          ["New decision (Decide child)", "2.7 s"],
          ["Precision of autonomous actions", "0.967"],
          ["INT8 accuracy loss (stretch)", "−0.002 mAP, 2.4× smaller"]], 80, 210, [1000, 800], size=36)
scenes.append((im, "On the held out test set: the detector reaches 0.53 m A P against the parent's labels. Recognition "
                   "top one is 0.83, and 0.91 against human labels, slightly better than the parent itself. Ninety nine "
                   "percent of unknown object crops are escalated. Perception runs in 79 milliseconds per frame on C P U. "
                   "A new decision takes 2.7 seconds, which misses the 300 millisecond target, and the report says so. "
                   "INT8 export costs almost no accuracy."))

im, d = canvas("Robustness, and what I would not ship yet", "8 · honest limits")
bullets(d, ["Under 9 image corruptions, wrong autonomous actions stay at 0 or 1: worse images mean more escalation, not guessing",
            ("Not shipping yet: never tested on the real bench camera", AMBER),
            ("Not shipping yet: detector misses about a third of objects; decisions take 2.7 s", AMBER),
            "Next 3 months: real bench footage with human-verified labels, near-miss negatives, faster Decide (llama.cpp Q4), shadow deployment"],
        80, 210, 1760, size=36, gap=30)
scenes.append((im, "Under nine kinds of image corruption, wrong actions stay at zero or one. Worse images mean more "
                   "escalation, not guessing. I would not ship this yet. It has never seen the real bench camera, the "
                   "detector misses about a third of objects, and decisions are slow. The next three months would bring "
                   "real footage with human verified labels, near miss negatives, a faster decision model, and a shadow "
                   "deployment. Thank you."))

parts = []
for i, (img, text) in enumerate(scenes):
    png, aiff, mp4 = WORK / f"s{i}.png", WORK / f"s{i}.aiff", WORK / f"s{i}.mp4"
    img.save(png)
    if args.narrate:
        subprocess.run(["say"] + (["-v", VOICE] if VOICE else []) + ["-r", "175", "-o", str(aiff), text], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-framerate", "25", "-i", str(png),
                        "-i", str(aiff), "-af", "apad=pad_dur=0.8", "-c:v", "libx264", "-tune", "stillimage",
                        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-shortest", str(mp4)],
                       check=True)
    else:  # silent: hold each slide about as long as the narration would take (~175 words/min)
        secs = max(5.0, len(text.split()) / 175 * 60 + 0.8)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-framerate", "25", "-i", str(png),
                        "-t", f"{secs:.2f}", "-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p",
                        str(mp4)], check=True)
    parts.append(mp4)
lst = WORK / "list.txt"; lst.write_text("".join(f"file '{p}'\n" for p in parts))
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                "-movflags", "+faststart", str(OUT)], check=True)
dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(OUT)],
                     capture_output=True, text=True).stdout.strip()
print("narration:", VOICE if args.narrate else "none", "duration_s:", dur, "->", OUT)
