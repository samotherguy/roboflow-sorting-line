"""Turn SAM 3's class-agnostic boxes into pistachio / chickpea labels, and draw review sheets.

Items in the bins get their class from WHERE they are (the recording sessions were sorted by hand,
pistachios into the pink bin, chickpeas into the teal bin), which is free ground truth. Belt items get
a first guess from shape (GrabCut mask, then minAreaRect elongation: pistachio = long oval, chickpea =
round); that guess agreed with the bin ground truth only 76% of the time, so every belt item is then
checked on the numbered review sheets and corrected through overrides.json.
usage: python labelling/grade_items.py <coco_export_dir> <out_dir> [overrides.json]
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["chickpea", "pistachio"]


@dataclass
class Item:
    split: str
    ann: dict  # the COCO annotation; its category is rewritten in place
    file: str
    place: str  # "belt", "pink", "teal" or "other"
    elong: float
    segmented: bool  # False when GrabCut failed and the box ratio was used
    cls: str = ""  # "pistachio", "chickpea" or "drop"


# per session: cups as (cx, cy, r) in 1280x720 px, belt band as (x0, y0, x1, y1); read off frames
LAYOUT = {
    "sort1": {"pink": (535, 205, 95), "teal": (425, 370, 85), "belt": (440, 235, 1280, 385)},
    "sort2": {"pink": (295, 240, 125), "teal": (160, 460, 130), "belt": (190, 295, 1280, 445)},
}


def where(session, cx, cy):
    L = LAYOUT[session]
    x0, y0, x1, y1 = L["belt"]
    if x0 <= cx <= x1 and y0 <= cy <= y1:
        return "belt"
    for cup in ("pink", "teal"):
        px, py, r = L[cup]
        if (cx - px) ** 2 + (cy - py) ** 2 <= r * r:
            return cup
    return "other"


def elongation(img, box, pad=6):
    """long/short side of the min-area rect around the GrabCut item mask; bbox ratio if it fails."""
    x, y, w, h = [int(round(v)) for v in box]
    H, W = img.shape[:2]
    X0, Y0, X1, Y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
    crop = img[Y0:Y1, X0:X1]
    mask = np.zeros(crop.shape[:2], np.uint8)
    try:
        cv2.grabCut(
            crop,
            mask,
            (x - X0, y - Y0, max(2, w), max(2, h)),
            np.zeros((1, 65)),
            np.zeros((1, 65)),
            4,
            cv2.GC_INIT_WITH_RECT,
        )
        fg = np.where((mask == 1) | (mask == 3), 255, 0).astype(np.uint8)
        cs, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea)
        if cv2.contourArea(c) < 0.25 * w * h:
            raise ValueError("mask too small")
        (_, _), (a, b), _ = cv2.minAreaRect(c)
        return max(a, b) / max(1e-6, min(a, b)), True
    except Exception:
        return max(w, h) / max(1e-6, min(w, h)), False


def best_cut(es, ys):
    """threshold on elongation that best separates labelled items (ys: 1 = pistachio)."""
    es, ys = np.asarray(es), np.asarray(ys)
    cands = np.unique(es)
    accs = [((es >= t) == ys).mean() for t in cands]
    i = int(np.argmax(accs))
    return float(cands[i]), float(accs[i])


def main(src, out, ov=None):
    out.mkdir(parents=True, exist_ok=True)
    items, cocos = [], {}
    for split in ("train", "valid", "test"):
        coco = json.loads((src / split / "_annotations.coco.json").read_text())
        cocos[split] = coco
        ims = {im["id"]: im for im in coco["images"]}
        cache = {}
        for a in coco["annotations"]:
            fn = ims[a["image_id"]]["file_name"]
            if fn not in cache:
                cache = {fn: cv2.imread(str(src / split / fn))}
            x, y, w, h = a["bbox"]
            e, ok = elongation(cache[fn], a["bbox"])
            items.append(Item(split, a, fn, where(fn.split("_")[0], x + w / 2, y + h / 2), e, ok))
    cup = [(it.elong, it.place == "pink") for it in items if it.place in ("pink", "teal")]
    cut, acc = best_cut([c[0] for c in cup], [c[1] for c in cup])
    print(f"{len(items)} boxes; GrabCut fell back to bbox on {sum(not it.segmented for it in items)}")
    print(
        f"cup ground truth: {len(cup)} items, best elongation cut {cut:.2f}"
        f" -> {acc:.1%} agree with cup location"
    )
    for it in items:
        it.cls = (
            ("pistachio" if it.place == "pink" else "chickpea")
            if it.place in ("pink", "teal")
            else ("pistachio" if it.elong >= cut else "chickpea")
        )
    # manual review overrides: belt/other tiles numbered in sheet order; listed = pistachio, rest chickpea
    review = [it for it in items if it.place in ("belt", "other")]
    if ov:
        for i, it in enumerate(review):
            it.cls = "drop" if i in ov["drop"] else "pistachio" if i in ov["pistachio"] else "chickpea"
    for coco in cocos.values():
        keep = {id(it.ann) for it in items if it.cls != "drop"}
        coco["annotations"] = [a for a in coco["annotations"] if id(a) in keep]
    for split, coco in cocos.items():
        cls = {id(it.ann): it.cls for it in items if it.split == split and it.cls != "drop"}
        coco["categories"] = [{"id": i, "name": c, "supercategory": "items"} for i, c in enumerate(CLASSES)]
        for a in coco["annotations"]:
            a["category_id"] = CLASSES.index(cls[id(a)])
        (out / f"{split}.coco.json").write_text(json.dumps(coco))
    # review sheets: every belt/other crop, labelled class, elongation (* = bbox fallback), frame, place
    tiles = []
    for n, it in enumerate(review):
        img = cv2.imread(str(src / it.split / it.file))
        x, y, w, h = [int(v) for v in it.ann["bbox"]]
        p = 20
        c = cv2.resize(img[max(0, y - p) : y + h + p, max(0, x - p) : x + w + p], (128, 128))
        col = (60, 200, 255) if it.cls == "pistachio" else (90, 220, 90)
        cv2.rectangle(c, (0, 0), (127, 127), col, 3)
        cv2.putText(c, f"{n} {it.cls[0].upper()}", (4, 18), 0, 0.6, col, 2)
        cv2.putText(c, f"{it.file[:-4]} {it.place[0]}", (4, 122), 0, 0.38, (255, 255, 255), 1)
        tiles.append(c)
    per = 48
    for s in range(0, len(tiles), per):
        chunk = tiles[s : s + per] + [np.zeros((128, 128, 3), np.uint8)] * (per - len(tiles[s : s + per]))
        cv2.imwrite(
            str(out / f"review_{s // per:02d}.jpg"),
            np.vstack([np.hstack(chunk[r * 8 : (r + 1) * 8]) for r in range(6)]),
        )
    places = {}
    for it in items:
        places.setdefault(it.place, {}).setdefault(it.cls, 0)
        places[it.place][it.cls] += 1
    print("by place:", places, f"| {len(tiles)} belt/other crops on {(len(tiles) + per - 1) // per} sheets")
    (out / "grading.json").write_text(json.dumps({"cut": cut, "cup_agreement": acc, "by_place": places}))


def demo():
    assert (
        where("sort2", 295, 240) == "pink"
        and where("sort2", 160, 460) == "teal"
        and where("sort2", 990, 355) == "belt"
    )
    blank = np.full((120, 120, 3), (40, 140, 200), np.uint8)  # belt-like orange
    long_ = blank.copy()
    cv2.ellipse(long_, (60, 60), (30, 14), 35, 0, 360, (200, 225, 235), -1)
    rnd = blank.copy()
    cv2.circle(rnd, (60, 60), 18, (200, 225, 235), -1)
    assert elongation(long_, (25, 25, 70, 70))[0] > 1.6 > elongation(rnd, (38, 38, 44, 44))[0]
    assert best_cut([1.1, 1.2, 1.6, 1.8], [0, 0, 1, 1])[1] == 1.0


if __name__ == "__main__":
    demo()
    if len(sys.argv) >= 3:  # optional 3rd arg: overrides json {"pistachio": [tile ids], "drop": [tile ids]}
        main(
            Path(sys.argv[1]),
            Path(sys.argv[2]),
            json.loads(Path(sys.argv[3]).read_text()) if len(sys.argv) > 3 else None,
        )
