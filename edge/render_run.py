"""Redraw a saved run (raw frames + annotations.jsonl from sort_host.py) as a clean demo video.

usage: python edge/render_run.py out/run_<time> out.mp4 [--fps 10]
Counts each whole item once (tracks seen >= MIN_FRAMES), at the moment it leaves view at the drop-off,
so short fragment tracks don't inflate the totals.
"""

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ZONE = np.array([[215, 300], [1279, 285], [1279, 440], [215, 445]], np.int32)  # Workflow belt_zone
EXIT_X = 260
MIN_FRAMES = 40
COL = {"pistachio": (80, 200, 255), "chickpea": (120, 230, 120)}  # BGR: amber, green


def whole_items(rows):
    """track_id -> (class by majority vote, index of last frame seen) for tracks long enough to be a item."""
    seen = {}
    for i, r in enumerate(rows):
        for d in r["detections"]:
            if d["tracker_id"] is not None:
                seen.setdefault(d["tracker_id"], []).append((i, d["class"]))
    return {
        t: (Counter(c for _, c in v).most_common(1)[0][0], v[-1][0])
        for t, v in seen.items()
        if len(v) >= MIN_FRAMES
    }


def main(run, out, fps):
    rows = [json.loads(line) for line in open(run / "annotations.jsonl")]
    items = whole_items(rows)
    drops = Counter((i, c) for c, i in items.values())
    tot = Counter()
    tmp = out.with_suffix(".tmp.mp4")
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720))
    for i, r in enumerate(rows):
        img = cv2.imread(str(run / f"{r['frame']}.jpg"))
        if img is None:
            continue
        lay = img.copy()
        cv2.fillPoly(lay, [ZONE], (255, 200, 0))
        img = cv2.addWeighted(lay, 0.10, img, 0.90, 0)
        cv2.polylines(img, [ZONE], True, (255, 200, 0), 1)
        cv2.line(img, (EXIT_X, 285), (EXIT_X, 455), (0, 220, 255), 3)
        for d in r["detections"]:
            x0, y0, x1, y1 = map(int, d["xyxy"])
            c = COL.get(d["class"], (255, 255, 255))
            cls = items.get(d["tracker_id"], (d["class"],))[0]  # show the locked class for whole items
            c = COL.get(cls, c)
            cv2.rectangle(img, (x0, y0), (x1, y1), c, 3)
            lab = f"{cls} #{d['tracker_id']}"
            (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img, (x0, y0 - th - 8), (x0 + tw + 6, y0), c, -1)
            cv2.putText(img, lab, (x0 + 3, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2)
        for c in ("pistachio", "chickpea"):
            tot[c] += drops[(i, c)]
        cv2.rectangle(img, (0, 0), (1280, 70), (25, 25, 25), -1)
        tray = {
            "fire": ("TRAY -> PINK (pistachio)", COL["pistachio"]),
            "rest": ("TRAY -> TEAL (chickpea)", COL["chickpea"]),
        }.get(r["tray"], ("TRAY: waiting", (200, 200, 200)))
        cv2.putText(img, tray[0], (16, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.1, tray[1], 3)
        cv2.putText(
            img,
            f"sorted  pistachio {tot['pistachio']}   chickpea {tot['chickpea']}",
            (560, 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            img,
            "LIVE - Roboflow RF-DETR + ByteTrack on edge GPU",
            (16, 705),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        vw.write(img)
    vw.release()
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(tmp),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "26",
            "-pix_fmt",
            "yuv420p",
            str(out),
        ],
        check=True,
    )
    tmp.unlink()
    print(f"{len(rows)} frames -> {out} | whole items {dict(Counter(c for c, _ in items.values()))}")


def demo():
    rows = [
        {"detections": [{"tracker_id": 1, "class": "pistachio" if k % 5 else "chickpea"}]}
        for k in range(MIN_FRAMES)
    ]
    rows += [{"detections": [{"tracker_id": 2, "class": "chickpea"}]}]  # 1-frame fragment: not a item
    assert whole_items(rows) == {1: ("pistachio", MIN_FRAMES - 1)}


if __name__ == "__main__":
    demo()
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--fps", type=float, default=10)
    a = ap.parse_args()
    main(a.run, a.out, a.fps)
