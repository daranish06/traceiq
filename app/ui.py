#!/usr/bin/env python3
"""
TraceIQ operator dashboard (Gradio, runs in a browser; on the Pi open http://traceiq.local:7860).

Flow per board: capture or upload -> detection result shown immediately -> Llama advice added
a few seconds later -> logged to output/inspections.csv (+ annotated image, + optional GPIO alert).

  python app/ui.py                                  # laptop, template advice
  python app/ui.py --backend inproc                 # laptop, Llama kept loaded in-process (ExecuTorch)
  python app/ui.py --pi --backend llama_main --gpio # Raspberry Pi (NCNN models, llama_main, buzzer/LEDs)

The operator picks Stage 1 (bare board) or Stage 2 (assembled board) in the dashboard;
each stage's model is loaded on first use and then kept in memory.
"""
from __future__ import annotations

import argparse, csv, json, os, socket, sys, time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "advisor"))
sys.path.insert(0, str(ROOT / "app"))
import advisor as A  # noqa: E402
import qc_assistant as QC  # noqa: E402
import teach as T  # noqa: E402
from inspect_board import STAGES, Detector, annotate, append_logs, one_type_per_place, stage_paths  # noqa: E402

VERDICT_CSS = {"PASS": "#1a7f37", "REVIEW": "#b26b00", "FAIL": "#c62828"}


# ---------------------------------------------------------------- camera (Pi camera, else USB webcam)
class Camera:
    def __init__(self, focus: int | None = None):
        """focus: fixed lens position for a USB webcam (1-1023 on the Kreo Owl Lite), found with
        pi/focus_sweep.py for the bench height. None keeps autofocus (unreliable at close range)."""
        self.kind, self.cam, self.focus = None, None, focus

    def _open(self):
        # Pi ribbon (CSI) camera -> Picamera2. USB webcams -> OpenCV/V4L2: the webcam runs its own
        # auto-exposure and autofocus, which libcamera's USB path does not settle before the first frame.
        try:
            from picamera2 import Picamera2
            csi = [c for c in Picamera2.global_camera_info() if "usb" not in str(c.get("Id", "")).lower()]
            if csi:
                self.cam = Picamera2(csi[0]["Num"])
                self.cam.configure(self.cam.create_still_configuration(main={"format": "RGB888"}))
                self.cam.start()
                time.sleep(1.0)  # let auto-exposure / autofocus settle
                self.kind = "picamera2"
                return
        except Exception:  # noqa: BLE001
            pass
        cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)
        if cap.isOpened():
            if self.focus:  # lock focus at the bench distance (V4L2 controls; harmless if unsupported)
                import subprocess
                subprocess.run(f"v4l2-ctl -d /dev/video0 -c focus_automatic_continuous=0 "
                               f"-c focus_absolute={int(self.focus)}", shell=True, capture_output=True)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # 1080p at full frame rate over USB
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            t0 = time.time()
            while time.time() - t0 < 2.0:  # ~2 s of frames so exposure, white balance and focus settle
                cap.read()
            self.cam, self.kind = cap, "opencv"

    def capture_bgr(self) -> np.ndarray | None:
        if self.cam is None:
            self._open()
        if self.kind == "picamera2":
            try:
                self.cam.autofocus_cycle()
            except Exception:  # noqa: BLE001
                pass
            return self.cam.capture_array()  # Picamera2 "RGB888" is BGR byte order
        if self.kind == "opencv":
            for _ in range(5):  # drop frames buffered before the click
                self.cam.read()
            ok, frame = self.cam.read()
            return frame if ok else None
        return None


# ---------------------------------------------------------------- optional GPIO alert
class Alert:
    def __init__(self, enabled: bool, buzzer=17, red=27, green=22):
        self.ok = False
        if not enabled:
            return
        try:
            from gpiozero import Buzzer, LED
            self.buzzer, self.red, self.green = Buzzer(buzzer), LED(red), LED(green)
            self.ok = True
        except Exception as e:  # noqa: BLE001
            print("GPIO alert disabled:", e)

    def show(self, verdict: str):
        if not self.ok:
            return
        self.red.off(); self.green.off()
        if verdict == "PASS":
            self.green.on()
        else:
            self.red.on()
            self.buzzer.beep(on_time=0.15, off_time=0.1, n=3 if verdict == "FAIL" else 1)


# ---------------------------------------------------------------- app
def network_status() -> str:
    """Shown in the dashboard so the demo can prove it runs with no network."""
    try:
        socket.create_connection(("1.1.1.1", 53), timeout=0.5).close()
        return "🌐 Network: connected (not used for inspection)"
    except OSError:
        return "✅ Offline: all detection, advice and logging run on this device"


def build_app(a):
    import gradio as gr

    out_dir = Path(a.out)
    (out_dir / "annotated").mkdir(parents=True, exist_ok=True)
    detectors: dict[int, Detector] = {}

    def detector(stage: int) -> Detector:
        if stage not in detectors:
            model, thr_file = stage_paths(stage, a.pi)
            if not Path(model).exists():
                raise gr.Error(f"{STAGES[stage]['name']} model not found: {model}")
            thr = json.loads(Path(thr_file).read_text()) if Path(thr_file).exists() else {}
            d = Detector(model, class_thresholds=thr, tile=STAGES[stage]["imgsz"], tiling=STAGES[stage]["tiling"])
            d(np.zeros((640, 640, 3), np.uint8))  # warm-up
            detectors[stage] = d
        return detectors[stage]

    detector(1)  # Stage 1 ready at start; Stage 2 loads on first use
    stage_names = {STAGES[k]["name"]: k for k in STAGES}
    cfg = {}
    if a.backend != "template":
        cfg = {k: str(Path(v).expanduser()) if isinstance(v, str) and ("/" in v or v.startswith("~")) else v
               for k, v in json.loads(Path(a.config).read_text())["native" if a.backend == "inproc" else a.backend].items()}
    camera, alert = Camera(a.focus), Alert(a.gpio)
    csv_path = out_dir / "inspections.csv"

    def next_board_id() -> str:
        n = sum(1 for _ in open(csv_path)) - 1 if csv_path.exists() else 0
        return f"B-{n + 1:04d}"

    def stats_md() -> str:
        if not csv_path.exists():
            return "No boards inspected yet."
        rows = list(csv.DictReader(open(csv_path)))
        v = Counter(r["verdict"] for r in rows)
        kinds = Counter()
        for r in rows:
            for part in filter(None, r["defects"].split("; ")):
                kinds[part.split(" (")[0].split(" x")[0]] += 1
        fail_rate = 100 * (v["FAIL"] + v["REVIEW"]) / len(rows)
        top = ", ".join(f"{k} ({n})" for k, n in kinds.most_common(4)) or "-"
        return (f"**Boards inspected:** {len(rows)} &nbsp;|&nbsp; PASS {v['PASS']} · REVIEW {v['REVIEW']} · "
                f"FAIL {v['FAIL']} &nbsp;|&nbsp; **Reject/review rate:** {fail_rate:.0f}%  \n"
                f"**Most frequent defects:** {top}")

    def banner(insp: A.Inspection, extra: str = "") -> str:
        return (f"<div style='background:{VERDICT_CSS[insp.verdict]};color:white;padding:14px 18px;"
                f"border-radius:10px;font-size:28px;font-weight:700'>{insp.board_id} &nbsp; {insp.verdict}"
                f"<span style='font-size:16px;font-weight:400;color:white'> &nbsp; {len(insp.defects)} defect(s){extra}</span></div>")

    NO_DESIGN = "None (detector only)"
    taught: dict[str, T.TaughtBoard] = {}

    def add_good_photo(shots):
        bgr = camera.capture_bgr()
        if bgr is None:
            raise gr.Error("No camera found. Upload photos of good boards instead.")
        shots = (shots or []) + [bgr]
        return shots, f"{len(shots)} camera photo(s) ready. Move the board a little, then add the next one."

    def teach(name, files, shots, stage_name):
        photos = [im for im in (cv2.imread(str(f)) for f in files or []) if im is not None] + (shots or [])
        if not photos:
            raise gr.Error("Add at least one photo of a good board.")
        t0 = time.perf_counter()
        try:
            m = T.learn((name or "").strip(), photos)
        except ValueError as e:
            raise gr.Error(str(e))
        taught.pop(m["name"], None)  # reload the new version
        msg = f"**Learned '{m['name']}'** from {m['photos_used']} photo(s) in {time.perf_counter() - t0:.1f} s."
        if m["photos_used"] < m["photos_given"]:
            msg += f" {m['photos_given'] - m['photos_used']} photo(s) did not match the first one and were not used."
        if m["photos_used"] < 3:
            msg += " Use 3 to 5 photos to reduce false marks from solder shine."
        if m["ignored_pct"] > 5:
            msg += (f" Warning: {m['ignored_pct']}% of the photo changes between your good boards and will not be "
                    "checked. Keep the light and position steady and teach again.")
        # a defective or marked photo taught as "good" causes wrong marks on every later board: look for it now
        golden = cv2.imread(str(T.BOARDS / m["name"] / "golden.png"))
        found, _ = detector(stage_names[stage_name])(golden)
        shown = golden.copy()
        for _, _, b in found:
            cv2.rectangle(shown, (int(b[0]) - 8, int(b[1]) - 8), (int(b[2]) + 8, int(b[3]) + 8), (0, 0, 255), 4)
        if found:
            msg += (f"\n\n**Check this board: the detector sees {len(found)} possible defect(s) on it (red boxes).** "
                    "If they are real, or the photo has drawings on it, teach again with a good board.")
        return (msg, gr.Dropdown(choices=[NO_DESIGN] + T.taught(), value=m["name"]), [], None,
                cv2.cvtColor(shown, cv2.COLOR_BGR2RGB))

    def inspect(image_rgb, source, stage_name, design):
        stage = stage_names[stage_name]
        det = detector(stage)
        if source == "Camera":
            bgr = camera.capture_bgr()
            if bgr is None:
                raise gr.Error("No camera found. Use 'Upload image' instead.")
        else:
            if image_rgb is None:
                raise gr.Error("Upload a board image first.")
            bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        H, W = bgr.shape[:2]
        t0 = time.perf_counter()
        dets, timing = det(bgr)
        design = None if design in (None, "", NO_DESIGN) else design
        note, extra = "", ""
        if design:
            if design not in taught:
                taught[design] = T.TaughtBoard(design)
            dets, info = taught[design].check(bgr, dets)
            if info["compared"]:
                note = (f" · Compared with '{design}': {info['removed']} false alarm(s) removed, "
                        f"{info['added']} unknown change(s) added")
            else:
                extra = f" · NOT compared: photo does not match '{design}'"
        if stage == 1:  # measured on bare boards only (vision/eval_golden.py)
            dets = one_type_per_place(dets)
        recs = [A.make_record(c, p, b, W, H, STAGES[stage]["area_frac"]) for c, p, b in dets if c in A.KNOWLEDGE]
        insp = A.Inspection(next_board_id(), time.strftime("%Y-%m-%dT%H:%M:%S"), A.verdict_for(recs), recs)
        timing["vision_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
        alert.show(insp.verdict)
        ann_rgb = cv2.cvtColor(annotate(bgr, insp), cv2.COLOR_BGR2RGB)
        table = [[A.KNOWLEDGE[d.defect_class]["label"], d.severity, d.region,
                  "-" if d.defect_class == "unknown_change" else round(d.confidence, 2)]
                 for d in insp.defects]
        timing_md = f"{STAGES[stage]['name']} · Vision: {timing['vision_ms']} ms ({timing['tiles']} tile(s)){note}"
        # 1) show detection immediately
        yield (ann_rgb, banner(insp, extra), table, "_Generating advice..._" if insp.defects else "No defects found.",
               timing_md, stats_md(), None)
        # 2) advice (Llama or template), then log
        A.advise(insp, a.backend, cfg)
        timing["advisor_ms"] = round(insp.advisor_seconds * 1e3, 1)
        ann_path = out_dir / "annotated" / f"{insp.board_id}.jpg"
        cv2.imwrite(str(ann_path), annotate(bgr, insp), [cv2.IMWRITE_JPEG_QUALITY, 90])
        append_logs(insp, timing, out_dir, source, str(ann_path), stage, design)
        advice_md = insp.advice.replace("\n", "  \n") + f"\n\n`LOG: {insp.log_line}`"
        if not insp.guard_passed:
            advice_md += "\n\n_(LLM answer failed the safety check; template advice shown)_"
        timing_md += f" · Advice: {insp.advisor_seconds:.1f} s ({insp.advisor_backend})"
        yield ann_rgb, banner(insp, extra), table, advice_md, timing_md, stats_md(), str(csv_path)

    jsonl_path = out_dir / "inspections.jsonl"

    def trend_html() -> str:
        ts = QC.trends(QC.load_log(jsonl_path))
        if not ts:
            return ""
        return ("<div style='background:#fff4e5;color:#5f3a00;border-left:6px solid #b26b00;padding:10px 14px;"
                "border-radius:6px'><b>Process warning:</b> " + "<br>".join(QC.trend_text(t) for t in ts[:2]) + "</div>")

    def ask_qc(question):
        if not (question or "").strip():
            return QC.HELP
        ans, _ = QC.ask(question, QC.load_log(jsonl_path), a.backend, cfg)
        note = "first line worded by Llama and checked against the log" if ans.wording == "llama" else "straight from the log"
        return ans.text.replace("\n", "\n\n") + f"\n\n_({note})_"

    with gr.Blocks(title="TraceIQ") as app:
        gr.Markdown("## TraceIQ: PCB defect inspection &nbsp;·&nbsp; on-device AI (YOLO + Llama 3.2 1B / ExecuTorch)")
        net = gr.Markdown(network_status())
        warn = gr.HTML(trend_html())
        with gr.Row():
            with gr.Column(scale=1):
                stage_in = gr.Radio(list(stage_names), value=STAGES[1]["name"], label="Inspection stage")
                design = gr.Dropdown([NO_DESIGN] + T.taught(), value=NO_DESIGN, label="Compare with taught board")
                source = gr.Radio(["Upload image", "Camera"], value="Upload image", label="Input")
                image = gr.Image(type="numpy", label="Board image (for upload)", height=280)
                run = gr.Button("Inspect board", variant="primary", size="lg")
                stats = gr.Markdown(stats_md())
                log_file = gr.File(label="Inspection log (CSV)")
            with gr.Column(scale=2):
                verdict = gr.HTML()
                result = gr.Image(label="Result", height=460, interactive=False)
                timing = gr.Markdown()
        with gr.Row():
            defects = gr.Dataframe(headers=["Defect", "Severity", "Location", "Confidence"],
                                   label="Defects", wrap=True)
            advice = gr.Markdown(label="Operator advice")
        with gr.Accordion("Teach a new board (no training needed)", open=False):
            gr.Markdown("Add 3 to 5 photos of **good** boards of the same design, name it, then press Teach.")
            shots = gr.State([])
            with gr.Row():
                files = gr.File(label="Photos of good boards", file_count="multiple", file_types=["image"], height=140)
                with gr.Column():
                    new_name = gr.Textbox(label="Board name (letters, digits, - and _)", placeholder="kit1")
                    with gr.Row():
                        shot_btn = gr.Button("Add camera photo")
                        teach_btn = gr.Button("Teach", variant="primary")
                    teach_msg = gr.Markdown()
            learned_img = gr.Image(label="What TraceIQ learned as the good board", height=320, interactive=False)
        # a page opened later must show boards taught, and warnings raised, since the app started
        app.load(lambda: (gr.Dropdown(choices=[NO_DESIGN] + T.taught()), trend_html(), stats_md()), None,
                 [design, warn, stats])
        shot_btn.click(add_good_photo, shots, [shots, teach_msg])
        teach_btn.click(teach, [new_name, files, shots, stage_in], [teach_msg, design, shots, files, learned_img])
        gr.Markdown("### Ask the QC assistant")
        with gr.Row():
            question = gr.Textbox(show_label=False, placeholder="What failed most today?", scale=4)
            ask_btn = gr.Button("Ask", scale=1)
        with gr.Row():
            quick = [gr.Button(t, size="sm") for t in ("What failed most today?", "How many boards passed today?",
                                                       "Is anything getting worse?")]
        qa_out = gr.Markdown()
        run.click(network_status, None, net)
        run.click(inspect, [image, source, stage_in, design], [result, verdict, defects, advice, timing, stats, log_file]
                  ).then(trend_html, None, warn)
        gr.on([ask_btn.click, question.submit], ask_qc, question, qa_out)
        for b in quick:
            b.click(lambda t=b.value: (t, ask_qc(t)), None, [question, qa_out])
    return app


def main():
    ap = argparse.ArgumentParser(description="TraceIQ operator dashboard")
    ap.add_argument("--pi", action="store_true", help="use the NCNN models (Raspberry Pi)")
    ap.add_argument("--backend", choices=["template", "native", "inproc", "llama_main"], default="template")
    ap.add_argument("--config", default=str(ROOT / "advisor/advisor_config.json"))
    ap.add_argument("--out", default=str(ROOT / "output"))
    ap.add_argument("--gpio", action="store_true", help="buzzer GPIO17, red LED GPIO27, green LED GPIO22")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--focus", type=int, default=int(os.environ.get("TRACEIQ_FOCUS", 0)) or None,
                    help="fixed webcam focus (pi/focus_sweep.py); default: env TRACEIQ_FOCUS, else autofocus")
    a = ap.parse_args()
    build_app(a).queue().launch(server_name="0.0.0.0", server_port=a.port)


if __name__ == "__main__":
    main()
