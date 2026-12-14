# Vision sorting line on Roboflow

[![checks](https://github.com/samotherguy/roboflow-sorting-line/actions/workflows/checks.yml/badge.svg)](https://github.com/samotherguy/roboflow-sorting-line/actions/workflows/checks.yml)

A desk-scale sorting line built to show how a Roboflow deployment would run at a client's plant. A camera watches a conveyor, a Roboflow Workflow detects and tracks every item on an edge GPU, and a small decision service tells a servo tray which bin each item drops into. Nothing at run time needs the internet.

The use case is deliberately small: two products (pistachios and chickpeas) and two classes. That keeps the attention on the parts a real line needs, which are the same at any scale: labelling client footage without drawing boxes, training and evaluating on footage the model has not seen, restricting detection to the conveyor, tracking each item so it gets exactly one decision, counting, and driving an actuator from the edge.

<p align="center"><img src="docs/img/sorting.gif" width="640" alt="Live run: the Workflow tracks items on the belt and the tray swings to the right bin"></p>

| | |
|---|---|
| Walkthrough video (4.5 min) | [Watch in the browser](https://samotherguy.github.io/roboflow-sorting-line/) |
| Dataset and model | [Roboflow Universe project](https://universe.roboflow.com/abhyudays-workspace-gmgmq/nut-sorting-line) (276 images, RF-DETR Small) |
| Last live run | 52 of 53 items in the right bin |

## How it works

![Architecture](docs/img/architecture.png)

Roboflow's cloud is used at build time: upload, auto-label, review, version, train. The trained weights and the Workflow spec are then cached on the edge box, and everything at run time runs there: the camera, Roboflow Inference, the Workflow, the decision service and the tray.

### The rig

![Exploded view of the rig](docs/img/rig.png)

Each part stands in for something on a production line. The webcam is the line camera, the DIY conveyor is the client's line, the servo tray is the diverter gate, and the M5Stack Cardputer plays the PLC. The Cardputer has no model and no sorting logic; it only moves to position 1 or 2 when told to over HTTP, so changing the logic never means reflashing it.

### The Workflow

![Workflow blocks](docs/img/workflow.png)

The production logic lives in a Roboflow Workflow ([edge/workflow.json](edge/workflow.json)):

1. Object Detection runs the RF-DETR model on each 1280×720 frame.
2. A Detections Filter keeps only items whose centre is inside the belt zone, so items already sitting in the bins are ignored.
3. ByteTrack gives each item one ID as it moves along the belt.
4. A Line Counter counts each track once as it crosses the exit line.
5. A Webhook Sink posts the tracked detections to the decision service. At a plant, the PLC Writer block (EtherNet/IP or Modbus) would carry the command to the PLC instead.

The decision service ([edge/decision_service.py](edge/decision_service.py)) holds the logic a single frame can't. It locks each item's class by majority vote across frames, commits the tray to the item nearest the exit until that item has left the belt, holds the tray for 0.8 s while it drops, and counts each track once at the exit line. It also serves a small operator page with the live view and running totals.

## Data and labelling

![Data loop](docs/img/data-loop.png)

The loop above is the approach I'd propose for a client: auto-label the footage, review a sample rather than every image, train a base model, use a larger model to label the rest, then train the model that gets deployed, and feed production data back in each round. On this prototype the dataset was small enough to check every item on the belt, and RF-DETR Small was trained directly.

- 255 frames came from two recording sessions in which the items were sorted by hand.
- SAM 3 (Roboflow Auto Label) produced 1,893 boxes with no manual drawing. Prompts with the class names found nothing; a generic prompt found the items, so SAM 3 gave the boxes and the classes were assigned afterwards.
- Items in the bins took their class from the bin they were in, which is free ground truth because the sessions were sorted by hand. A shape rule for belt items (GrabCut mask, minimum-area rectangle elongation) agreed with that ground truth only 76% of the time, so all 483 belt items were checked by eye on numbered review sheets instead ([labelling/grade_items.py](labelling/grade_items.py)).
- Reviewed labels went back onto the Roboflow images through the Python SDK ([labelling/push_labels.py](labelling/push_labels.py)).
- SAM 3 missed every item in 34 early frames. For dataset version 3, the trained model labelled 29 of them, each checked by eye, and 39 hard frames from the live runs were added.

<p align="center"><img src="docs/img/sam3-boxes.jpg" width="49%" alt="SAM 3 boxes on four frames"> <img src="docs/img/review-sheet.jpg" width="40%" alt="Review sheet of belt items"></p>

Splits are contiguous in time within each session, so near-identical neighbouring frames can't land on both sides of a split.

## Results

Roboflow reported mAP50 of 98% on validation for the first model, but that number is inflated: about a dozen static items sit in the bins in every frame and repeat across splits. The more useful number is accuracy on the belt, where the sorter acts, measured on held-out test frames ([eval/belt_accuracy.py](eval/belt_accuracy.py)).

| Measure | Result |
|---|---|
| Belt items correct, each judged from a single frame (first model) | 60 of 69 (87%) |
| Live runs, items in the right bin | run 1: ~52/58, run 2: ~54/57, run 3: 56/57, run 4: 52/53 |
| End-to-end frame rate on the edge box | ~10 fps |
| Network cut (loopback only), same recording | identical totals, 0 webhook errors |

The live result is higher than the single-frame score because the decision service votes on each item's class across many frames. Misses in runs 1 and 2 came from the paper tray sticking, not from the model; the saved frames showed the tray had been commanded to the right position. The test sample is small, and the 87% was scored after correcting the one mislabelled pistachio described below, so treat it as a rough figure.

The four live runs used the first trained model. The Workflow now runs dataset version 3, retrained with the hard live frames and the frames SAM 3 missed; on replays of the live runs it scored the same as the first model (19/23 against 18/22 items), and [eval/live_consistency.py](eval/live_consistency.py) checks how often single frames disagree with their item's locked class without needing labels.

## What a real line raised

Even at desk scale the line ran into problems a plant would have.

| Problem | Fix |
|---|---|
| Two items side by side made the tray flip back and forth eight times in a second | Commit to one tracked item until it leaves the belt |
| Reading the camera through an HTTP relay gave 1.8 fps | Let the Inference pipeline own the camera directly (~10 fps) |
| Tracker ID switches counted 62 to 65 items for 57 to 58 | Count each track once, as it crosses the exit line |
| Items landing in the wrong bin | Step through saved frames to separate model errors from mechanical ones (a sticky tray, fixed on the rig) |
| One pistachio labelled as a chickpea across nine frames | When the model and the physical sort both disagree with a label, check the label first |

Every run saves its raw frames and detections (`out/run_<time>/`), so any run can be redrawn ([edge/render_run.py](edge/render_run.py)) or re-scored later.

## At a client site

The same flow applies with more classes and lighting conditions, hard negative mining from disagreeing tracks, an industrial camera and a model optimised for line speed, a PLC in place of the Cardputer through the PLC Writer block, and Deployment Manager to run a fleet of edge boxes.

## Repository layout

```
edge/
  run_workflow.py       runs the Workflow on the camera or a video with Roboflow Inference; saves frames and detections
  decision_service.py   webhook receiver: class lock, tray commitment, counting, operator page
  workflow.json         cached Workflow spec, used for offline runs
  render_run.py         redraws a saved run as a video
labelling/
  grade_items.py        assigns classes to SAM 3 boxes and draws the review sheets
  push_labels.py        writes reviewed labels back to Roboflow with the SDK
eval/
  belt_accuracy.py      belt-only accuracy on the test split
  live_consistency.py   label-free check of a model on a saved live run
firmware/               Cardputer tray controller (PlatformIO, Arduino)
tests/run_selfchecks.py runs every script's built-in self-check (also run in CI with ruff)
run_gpu.sh              runs a script with the venv's CUDA libraries
```

## Running it

Needs Python 3.12, an NVIDIA GPU for real-time inference, and a Roboflow API key.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env          # add ROBOFLOW_API_KEY and ROBOFLOW_WORKSPACE

# 1. tray controller: flash once, then calibrate both positions at http://<cardputer-ip>/
cd firmware && pio run -t upload && cd ..   # PlatformIO

# 2. decision service (runs its self-check first)
.venv/bin/python edge/decision_service.py --arm <cardputer-ip>

# 3. the Workflow on the live camera; open http://localhost:8099 for the operator view
./run_gpu.sh edge/run_workflow.py --src 0

# offline: the cached Workflow spec and model weights, no network needed
./run_gpu.sh edge/run_workflow.py --src 0 --offline

# self-checks for the sorting, counting, labelling and scoring logic (no GPU or API key needed)
.venv/bin/python tests/run_selfchecks.py
```

The belt zone and exit line are Workflow parameters in pixels, set for this camera position; a new rig needs new values. The scripts in `labelling/` and `eval/` expect a COCO export of the dataset under `data/`.

## License

MIT
