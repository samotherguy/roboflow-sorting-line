"""Runs the sorting Workflow on the line camera with Roboflow Inference, on the edge box.

The Workflow (RF-DETR -> belt-zone filter -> ByteTrack -> line counter -> Webhook Sink) posts each frame
to edge/decision_service.py, which moves the tray through the Cardputer. This script only drives the
Workflow and records what it saw. Start decision_service.py first.

usage (from the repo root; ./run_gpu.sh adds the CUDA libraries):
  ./run_gpu.sh edge/run_workflow.py --src 0              # live: the pipeline owns the webcam
  ./run_gpu.sh edge/run_workflow.py --src clip.mp4       # replay a recording (the tray still moves)
  ./run_gpu.sh edge/run_workflow.py --offline ...        # cached Workflow spec and weights, no network
  ./run_gpu.sh edge/run_workflow.py --model <project>/<version> ...   # A/B another model, same Workflow
Every online run refreshes edge/workflow.json, so --offline runs the latest published Workflow.
Writes out/run_<time>.mp4 (the Workflow's annotated frames + tray state and totals) and a per-frame .csv.
"""

import argparse
import csv
import json
import os
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = HERE / "workflow.json"


def env():
    for line in (HERE.parent / ".env").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


def status(url):
    try:
        return json.loads(urllib.request.urlopen(url, timeout=0.2).read())
    except Exception:
        return {}


def run(a):
    import cv2
    from inference import InferencePipeline
    from inference.core.roboflow_api import get_workflow_specification

    env()
    key, ws = os.environ["ROBOFLOW_API_KEY"], os.environ.get("ROBOFLOW_WORKSPACE")
    if a.offline:
        spec = json.loads(SPEC.read_text())
    else:
        spec = get_workflow_specification(api_key=key, workspace_id=ws, workflow_id=a.workflow)
        SPEC.write_text(json.dumps(spec, indent=1))  # cache for edge / offline runs
    if a.model:  # A/B: swap the detector in this run's copy of the spec; the published Workflow is untouched
        for st in spec["steps"]:
            if st["type"].startswith("roboflow_core/roboflow_object_detection_model"):
                st["model_id"] = a.model
    out = HERE.parent / "out"
    out.mkdir(exist_ok=True)
    path = out / f"run_{time.strftime('%Y%m%d_%H%M%S')}{'_offline' if a.offline else ''}.mp4"
    w = {"w": None, "errors": 0}
    logf = open(path.with_suffix(".csv"), "w", newline="")
    log = csv.writer(logf)
    raw = out / path.stem
    raw.mkdir(exist_ok=True)  # out/run_<time>/NNNNNN.jpg + annotations.jsonl
    jl = open(raw / "annotations.jsonl", "w")
    log.writerow(["frame_id", "video_s", "n_belt", "pos", "pistachio_total", "chickpea_total", "count_out"])

    def on_prediction(result, frame):
        if result.get("webhook_error_status"):
            w["errors"] += 1
            if w["errors"] <= 3:
                print("webhook error:", result.get("webhook_message"))
        st = status(a.status)
        ann = result.get("annotated")
        img = (ann.numpy_image if ann is not None else frame.image).copy()
        pos = st.get("pos")
        tot = st.get("totals", {})
        preds = result.get("predictions")
        log.writerow(
            [
                frame.frame_id,
                round(frame.frame_id / a.src_fps, 2),
                0 if preds is None else len(preds),
                pos,
                tot.get("pistachio", 0),
                tot.get("chickpea", 0),
                result.get("count_out"),
            ]
        )
        txt = {"fire": "TRAY: PISTACHIO -> pink", "rest": "TRAY: CHICKPEA -> teal"}.get(pos, "TRAY: -")
        cv2.putText(img, txt, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        cv2.putText(
            img,
            f"on-belt totals  pistachio {tot.get('pistachio', 0)}  chickpea {tot.get('chickpea', 0)}"
            f"{'   [OFFLINE]' if a.offline else ''}",
            (20, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
        )
        stem = f"{frame.frame_id:06d}"  # raw frame + annotations, so it can be redrawn nicely later
        cv2.imwrite(str(raw / f"{stem}.jpg"), frame.image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        dets = []
        if preds is not None and len(preds):
            names = preds.data.get("class_name", [""] * len(preds))
            tids = preds.tracker_id if preds.tracker_id is not None else [None] * len(preds)
            for (x0, y0, x1, y1), c, tid, conf in zip(
                preds.xyxy, names, tids, preds.confidence, strict=False
            ):
                dets.append(
                    {
                        "xyxy": [round(float(v), 1) for v in (x0, y0, x1, y1)],
                        "class": str(c),
                        "confidence": round(float(conf), 3),
                        "tracker_id": None if tid is None else int(tid),
                    }
                )
        jl.write(
            json.dumps(
                {
                    "frame": stem,
                    "t": round(time.time(), 3),
                    "detections": dets,
                    "tray": pos,
                    "totals": tot,
                    "count_out": result.get("count_out"),
                }
            )
            + "\n"
        )
        jl.flush()
        if w["w"] is None:
            h, wd = img.shape[:2]
            w["w"] = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (wd, h))
        w["w"].write(img)
        logf.flush()
        if frame.frame_id % 3 == 0:  # live view for the decision service page (/view.jpg)
            cv2.imwrite(str(out / "latest.tmp.jpg"), cv2.resize(img, (960, 540)))
            os.replace(out / "latest.tmp.jpg", out / "latest.jpg")

    src, props = a.src, None
    if (
        src.isdigit()
    ):  # a local camera: the pipeline owns it (MJPEG 1280x720 @15). Roboflow's VideoSource reads
        src = int(src)  # an MJPEG-over-HTTP relay at only ~2 fps, so live runs read the camera directly.
        props = {
            "frame_width": 1280,
            "frame_height": 720,
            "fps": 15,
            "fourcc": cv2.VideoWriter_fourcc(*"MJPG"),
        }
    pipe = InferencePipeline.init_with_workflow(
        api_key=key,
        workflow_specification=spec,
        video_reference=src,
        video_source_properties=props,
        on_prediction=on_prediction,
        max_fps=a.fps,
    )
    pipe.start()
    try:
        pipe.join()
    except KeyboardInterrupt:
        pipe.terminate()
    if w["w"]:
        w["w"].release()
    print(f"final: {status(a.status)} | webhook errors {w['errors']} | wrote {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="0", help="camera index (live) or a video file")
    ap.add_argument("--workflow", default="nut-sorter-1797096216848")
    ap.add_argument("--status", default="http://127.0.0.1:8099/status", help="decision service status URL")
    ap.add_argument("--fps", type=float, default=15)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument(
        "--model",
        default=None,
        help="run another model through the same Workflow, e.g. nut-sorting-line/3",
    )
    ap.add_argument(
        "--src-fps", type=float, default=15, help="source frame rate, to turn frame ids into video seconds"
    )
    run(ap.parse_args())
