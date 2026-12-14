"""Belt-only accuracy of a trained model on the held-out test split, run locally.

Running it also caches the model weights for offline use.

Cup items are static across frames and inflate mAP, so this scores only items on the belt: the ones the
sorter acts on. Ground truth = reviewed labels (data/labels/test.coco.json, from labelling/grade_items.py)
on the test images of a COCO export of the dataset (data/export/test).
usage: python eval/belt_accuracy.py [model_id]
"""

import json
import os
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "labelling"))
from grade_items import where  # noqa: E402  per-session belt/cup layout

MIN_X = {
    "sort1": 500,
    "sort2": 230,
}  # belt starts past the tray: cup items at the edge are not sorter targets


def iou(a, b):
    ax0, ay0, ax1, ay1 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx0, by0, bx1, by1 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0, min(ax1, bx1) - max(ax0, bx0)), max(0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def score(gts, preds, thr=0.5):
    """gts/preds: [(box_xywh, cls)]. Greedy match by IoU ignoring class; returns counts."""
    c = Counter()
    used = set()
    for pb, pc in sorted(preds, key=lambda p: -p[2] if len(p) > 2 else 0):
        best, bi = 0, None
        for i, (gb, _gc) in enumerate(gts):
            if i not in used and iou(pb, gb) > best:
                best, bi = iou(pb, gb), i
        if bi is not None and best >= thr:
            used.add(bi)
            gc = gts[bi][1]
            c["correct" if gc == pc else "wrong_class"] += 1
            c[f"gt_{gc}->{pc}"] += 1
        else:
            c["false_pos"] += 1
    c["missed"] += len(gts) - len(used)
    return c


def main(model_id):
    for line in (HERE.parent / ".env").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("\"'"))
    import cv2
    from inference import get_model

    model = get_model(model_id)
    coco = json.loads((HERE.parent / "data/labels/test.coco.json").read_text())
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    total = Counter()
    for im in coco["images"]:
        sess = im["file_name"].split("_")[0]

        # score only where the sorter acts: the belt past the tray
        # (the Workflow's belt_zone starts at x=215 in session 2)
        def on_belt(b, sess=sess):
            cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
            return where(sess, cx, cy) == "belt" and cx >= MIN_X[sess]

        gts = [
            (a["bbox"], cats[a["category_id"]])
            for a in coco["annotations"]
            if a["image_id"] == im["id"] and on_belt(a["bbox"])
        ]
        r = model.infer(cv2.imread(str(HERE.parent / "data/export/test" / im["file_name"])), confidence=0.4)[
            0
        ]
        preds = [
            ((p.x - p.width / 2, p.y - p.height / 2, p.width, p.height), p.class_name) for p in r.predictions
        ]
        c = score(gts, [p for p in preds if on_belt(p[0])])
        total += c
        if c["wrong_class"] or c["missed"] or c["false_pos"]:
            print(
                f"  {im['file_name'].split('_jpg')[0]}: "
                + ", ".join(f"{k} {c[k]}" for k in ("wrong_class", "missed", "false_pos") if c[k])
            )
    n = total["correct"] + total["wrong_class"] + total["missed"]
    print(
        f"belt items in test: {n} | correct {total['correct']} | wrong class {total['wrong_class']} | "
        f"missed {total['missed']} | false positives {total['false_pos']}"
    )
    print("class matrix:", {k: v for k, v in total.items() if k.startswith("gt_")})
    print(f"belt accuracy (correct / all belt items): {total['correct'] / max(1, n):.1%}")


def demo():
    g = [((0, 0, 10, 10), "pistachio"), ((50, 50, 10, 10), "chickpea")]
    c = score(
        g, [((1, 1, 10, 10), "pistachio"), ((50, 50, 10, 10), "pistachio"), ((90, 90, 5, 5), "chickpea")]
    )
    assert (c["correct"], c["wrong_class"], c["false_pos"], c["missed"]) == (1, 1, 1, 0)


if __name__ == "__main__":
    demo()
    main(sys.argv[1] if len(sys.argv) > 1 else "nut-sorting-line/3")
