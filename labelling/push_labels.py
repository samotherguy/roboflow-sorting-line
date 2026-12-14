"""Write reviewed labels back onto the existing Roboflow images with the Roboflow Python SDK.

usage: python labelling/push_labels.py <graded_dir> [--only NAME]
  graded_dir holds {train,valid,test}.coco.json
Overwrites each image's annotation (SAM 3's class-agnostic boxes -> pistachio / chickpea).
Reads ROBOFLOW_API_KEY / ROBOFLOW_WORKSPACE from .env; the key is never printed.
"""

import json
import os
import re
import sys
import tempfile
from pathlib import Path

PROJECT = "nut-sorting-line"
HERE = Path(__file__).resolve().parent


def env():
    for line in (HERE.parent / ".env").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("\"'"))
    return os.environ["ROBOFLOW_API_KEY"], os.environ["ROBOFLOW_WORKSPACE"]


def project():
    from roboflow import Roboflow

    key, ws = env()
    return Roboflow(api_key=key).workspace(ws).project(PROJECT)


def image_ids(proj):
    ids = {}
    for page in proj.search_all(fields=["id", "name"], limit=250):
        ids.update({r["name"]: r["id"] for r in page})
    return ids


def source_name(export_name):
    """'sort2_t0620_jpg.rf.abc123.jpg' -> 'sort2_t0620.jpg'"""
    return re.sub(r"_jpg\.rf\.[^.]+\.jpg$", ".jpg", export_name)


def yolo_lines(anns, W, H):
    """COCO boxes -> YOLO rows 'cls cx cy w h' (normalised); class index = COCO category id."""
    rows = []
    for a in anns:
        x, y, w, h = a["bbox"]
        rows.append(f"{a['category_id']} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
    return "\n".join(rows)


def main(graded, only=None):
    proj = project()
    ids = image_ids(proj)
    print(f"{len(ids)} images in project")
    done = skip = fail = 0
    tmp = Path(tempfile.mkdtemp())
    for split in ("train", "valid", "test"):
        coco = json.loads((graded / f"{split}.coco.json").read_text())
        labelmap = {c["id"]: c["name"] for c in coco["categories"]}
        for im in coco["images"]:
            name = source_name(im["file_name"])
            if only and name != only:
                continue
            anns = [a for a in coco["annotations"] if a["image_id"] == im["id"]]
            if not anns:  # nothing to write (e.g. frames SAM 3 missed): leave as is
                skip += 1
                continue
            txt = tmp / f"{name[:-4]}.txt"
            txt.write_text(yolo_lines(anns, im["width"], im["height"]))
            try:
                proj.single_upload(
                    image_id=ids[name],
                    annotation_path=str(txt),
                    annotation_labelmap=labelmap,
                    annotation_overwrite=True,
                )
                done += 1
            except Exception as e:
                fail += 1
                print(name, type(e).__name__, str(e)[:200])
    print(f"saved {done}, skipped {skip} with no boxes, failed {fail}")


def demo():
    assert source_name("sort2_t0620_jpg.rf.abc123.jpg") == "sort2_t0620.jpg"
    assert (
        yolo_lines([{"bbox": [10, 20, 30, 40], "category_id": 1}], 100, 200)
        == "1 0.250000 0.200000 0.300000 0.200000"
    )


if __name__ == "__main__":
    demo()
    a = sys.argv[1:]
    main(Path(a[0]), a[a.index("--only") + 1] if "--only" in a else None)
