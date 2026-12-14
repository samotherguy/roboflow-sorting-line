"""Label-free check of a model on a saved live run: how often does a single frame disagree with its item?

For each item tracked in the run (tracks of >= 40 frames in annotations.jsonl), the model is re-run on the raw
frames; each recorded box is matched to the model's best box (IoU >= 0.5). Reports the share of frames whose
class disagrees with that item's majority class, and how many items have a mixed vote (10-90%). Fewer
disagreements mean fewer items whose locked class can flip. Use runs the model never trained on.
usage: python eval/live_consistency.py <model_id> out/run_<time> [every_nth_frame]
"""

import json
import os
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def summarise(per_track):
    """per_track: {tid: [class per frame]} -> (frame disagreement share, mixed-vote items, items)."""
    dis = tot = mixed = 0
    for cs in per_track.values():
        if not cs:
            continue
        top, n = Counter(cs).most_common(1)[0]
        dis += len(cs) - n
        tot += len(cs)
        mixed += 0.1 < 1 - n / len(cs) and len(set(cs)) > 1
    return dis / max(1, tot), mixed, sum(1 for c in per_track.values() if c)


def main(model_id, run, every):
    for line in (HERE.parent / ".env").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("\"'"))
    import cv2
    from inference import get_model

    m = get_model(model_id)
    rows = [json.loads(line) for line in open(run / "annotations.jsonl")]
    lengths = Counter(d["tracker_id"] for r in rows for d in r["detections"])
    per_track = {t: [] for t, n in lengths.items() if n >= 40}
    for r in rows[::every]:
        ds = [d for d in r["detections"] if d["tracker_id"] in per_track]
        if not ds:
            continue
        preds = m.infer(cv2.imread(str(run / f"{r['frame']}.jpg")), confidence=0.3)[0].predictions
        boxes = [
            ((p.x - p.width / 2, p.y - p.height / 2, p.x + p.width / 2, p.y + p.height / 2), p.class_name)
            for p in preds
        ]
        for d in ds:
            best = max(boxes, key=lambda b: iou(b[0], d["xyxy"]), default=None)
            if best and iou(best[0], d["xyxy"]) >= 0.5:
                per_track[d["tracker_id"]].append(best[1])
    share, mixed, n = summarise(per_track)
    print(
        f"{model_id} on {run.name}: {n} items | frames disagreeing with their item: {share:.1%}"
        f" | mixed-vote items: {mixed}"
    )


def demo():
    share, mixed, n = summarise(
        {1: ["pistachio"] * 9 + ["chickpea"], 2: ["chickpea"] * 5 + ["pistachio"] * 5, 3: []}
    )
    assert n == 2 and mixed == 1 and abs(share - 6 / 20) < 1e-9


if __name__ == "__main__":
    demo()
    main(sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 2)
