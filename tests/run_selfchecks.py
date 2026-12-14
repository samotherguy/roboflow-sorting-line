"""Run every script's demo() self-check. Needs only numpy and OpenCV, not Roboflow Inference.

usage: python tests/run_selfchecks.py
"""

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODULES = {
    "edge": ["decision_service", "render_run"],
    "labelling": ["grade_items", "push_labels"],
    "eval": ["belt_accuracy", "live_consistency"],
}

for folder in MODULES:
    sys.path.insert(0, str(ROOT / folder))
for folder, names in MODULES.items():
    for name in names:
        importlib.import_module(name).demo()
        print(f"ok  {folder}/{name}.py")
