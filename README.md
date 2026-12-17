# HITL Auto-Labeler

**Calibrate for a few minutes, then label a whole video automatically.**

[![Download](https://img.shields.io/badge/Download-v1.1.0--beta-brightgreen)](https://github.com/Saavkd7/HITL/archive/refs/tags/v1.1.0-beta.zip)
[![License](https://img.shields.io/badge/License-AGPL--3.0-blue)](LICENSE)

**[Download the tool (ZIP)](https://github.com/Saavkd7/HITL/archive/refs/tags/v1.1.0-beta.zip)** or see all [releases](https://github.com/Saavkd7/HITL/releases).

HITL is an open-vocabulary auto-labeler for driving and surveillance video. **GroundingDINO** finds the
objects from a text prompt ("person", "car", ...) and **SAM 2.1** cuts out their masks. Detectors like
these are good, but their default settings rarely match what *you* consider a correct label. So HITL
shows you a handful of frames, you tune a few knobs with the keyboard until the labels look right, and
the tool applies your settings to every remaining frame. The output is a YOLO segmentation dataset.

![Calibration window](docs/images/calibrator.jpg)
*The calibration window. The panel shows the knobs of the class in focus (here: car). Each key press
redraws the masks immediately, so you see the effect before you accept.*

---

## How it works

```mermaid
flowchart LR
    A[Video or image folder] --> B[Pick ~10 diverse frames]
    B --> C[You calibrate:<br/>threshold, NMS, size, position]
    C --> D[optimal_profile.json]
    D --> E[Label every frame:<br/>GroundingDINO boxes → SAM 2.1 masks]
    E --> F{Frame similar to<br/>the calibrated ones?}
    F -- yes --> G[dataset_final/<br/>images + YOLO polygons]
    F -- no --> H[ambiguity/<br/>for a human to check]
```

1. **Frame selection.** The input is split into 10 time buckets and one diverse frame is taken from each.
2. **Calibration (you, a few minutes).** For each class you set the confidence threshold, NMS, maximum
   box area and the vertical band where objects may appear (useful to ignore your own car's hood).
3. **Labeling (automatic).** Every frame (for videos, one every 0.5 s) goes through GroundingDINO, then your
   filters, then SAM 2.1. Masks become YOLO polygons. Objects split by an occlusion are joined into one
   polygon through zero-width bridges.
4. **Safety gate.** Frames that look unlike anything you calibrated on are not labeled blindly. They are set
   aside in `ambiguity/` for a human to check.

![Labeling results](docs/images/results_grid.jpg)
*Raw output on dashcam frames that were never shown during calibration (orange: car, green: person). Bottom
right is a hard case kept on purpose: the tool gets the cars in the tunnel, but it also labels a wall poster
as a car and a graffiti figure as a person.*

---

## Quick start

**You need:** Linux, an NVIDIA GPU (tested on an RTX 3050 Laptop, 4 GB), Docker with the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html),
and a desktop session (the calibration window uses X11).

```bash
git clone https://github.com/Saavkd7/HITL.git && cd HITL
docker build -f docker/Dockerfile -t hitl:latest .   # once; downloads the official model weights
./run.sh /path/to/video.mp4 ./my_dataset              # or a folder of .jpg/.png images
```

If you downloaded the ZIP, unzip it, open a terminal in that folder and skip the `git clone` line.

The calibration window opens. Tune the labels with the keys below and press **ENTER**. Labeling then
runs on its own.

| Key | Action |
|---|---|
| `TAB` | Switch the class you are tuning |
| `W` / `S` | Confidence threshold up / down (the most important knob) |
| `E` / `D` | NMS overlap up / down (merges duplicate boxes) |
| `R` / `F` | Maximum box area up / down (drops huge false boxes) |
| `T` / `G`, `Y` / `H` | Lower / upper limit of the vertical band where objects may be |
| `U` / `J` | Maximum solidity (only for a water class) |
| `L` or `→`, `K` or `←` | Next / previous calibration frame |
| `ENTER` or `Q` | Accept and start labeling |

### What you get

```
my_dataset/
├── optimal_profile.json        # your calibration; delete it to calibrate again
└── output/
    ├── dataset_final/
    │   ├── *.jpg               # labeled images
    │   ├── labels/*.txt        # YOLO segmentation: class x1 y1 x2 y2 ... (normalized)
    │   └── annotated/          # the same images with the masks drawn, for a quick check
    ├── ambiguity/              # frames the safety gate did not trust: check these by hand
    └── skipped/<reason>/       # frames with nothing to label after your filters
```

Every input frame ends up in exactly one of these folders, and the run prints the count of each.

**Classes:** 0 = person, 1 = car (car, truck, bus, van...). The text prompts are in
`DEFAULT_CLASS_CONFIG` in [`hitl/engine.py`](hitl/engine.py). Add a class by adding an entry there.

**Calibrate once per camera.** The profile is stored in the output folder and reused if it is already
there. Use a new output folder, or delete `optimal_profile.json`, when the camera or the scene changes.

---

## What we measured

All numbers below come from our own experiments, on 130 dashcam frames whose people and cars we labeled by
hand (474 cars, 31 people), from 10 GoPro videos.

### 1. A short calibration pays off, and the frames you see matter

A real user calibrated blind (without knowing which frame-selection method was being used) in four sessions:

![Human calibration](docs/images/exp02_human_calibration.png)

- Calibrating takes **3–9 minutes**. Labeling the same frames by hand takes about 20.
- Calibrating on **"boundary" frames** (frames where detections sit right at the decision threshold)
  gave the best labels: macro F1 **0.79–0.81**, against 0.73 without calibration. The user's own
  session-to-session noise (0.015) is smaller than that gain.
- In simulation, **5 boundary frames reach 99 %** of the quality you would get by looking at every frame.
  Random frames need 20 or more and still fall short.
- **Honest note:** the selector in the current code (energy buckets) did *worse* than no calibration
  with a real user (0.698). It shows obvious objects the detector cannot reach, and the user overreacts.
  Replacing it with the boundary selector is the next step (see Roadmap).

### 2. Which version of the engine to ship

We ran every engine version this project produced over the same 130 frames, with the same prompts and the
same post-processing:

![Engine versions](docs/images/exp04_engine_versions.png)

- **The engine in this repo (PRO) is the one to use.** It has the highest recall ceiling among the fast
  versions, and the same quality as the others at 2.8 s per frame.
- The tiled versions (v3.x: 5 crops + full frame, made to find small, far-away objects) were
  **9× slower and found fewer cars** (recall ceiling −0.076, 95 % CI [−0.089, −0.055]). Their F1 is not
  measurably better.
- The "recall ceiling" is the fraction of hand-labeled objects that get at least one candidate box. No
  threshold can label an object the detector never proposed. For PRO, 8 % of cars are out of reach.
  This, not calibration, is the current limit.

<details>
<summary>Exact numbers</summary>

| engine | recall ceiling person / car | F1 at best threshold person / car | s / frame |
|---|---|---|---|
| June (Docker) | 0.968 / 0.905 | 0.714 / 0.798 | 2.7 |
| Fixes_F | 0.968 / 0.920 | 0.714 / 0.798 | 2.8 |
| **PRO (this repo)** | **0.968 / 0.920** | 0.714 / 0.798 | 2.8 |
| v3.0 | 0.968 / 0.932 | 0.629 / 0.746 | 16.6 |
| v3.1 / v3.2 (tiles) | 0.871 / 0.844 | 0.800 / 0.790 | 26.0 |

F1 uses the best single threshold per class: an optimistic bound, equal for all engines. Matching is at
IoU ≥ 0.5. The confidence intervals are cluster bootstrap by video. With only 31 people, the
person numbers are very uncertain.
</details>

### Limitations

- Evaluated on one domain (a moving dashcam) and two classes. Fixed CCTV cameras are the next domain.
- Box quality only. The SAM 2.1 masks were checked by eye, not measured.
- About 8 % of cars are never proposed by GroundingDINO, and no calibration can recover them.

## Roadmap

- [ ] Replace the energy-bucket frame selector with the boundary selector (best in the user study).
- [ ] Recover the ~8 % of objects the detector never proposes (prompts, other open-vocabulary detectors).
- [ ] Draw a missing box with the mouse during calibration.
- [ ] Evaluate on fixed CCTV cameras.

## Repository layout

```
hitl/framework.py   calibrator (OpenCV window) + labeling loop + YOLO export
hitl/engine.py      GroundingDINO + SAM 2.1 wrapper, class prompts (DEFAULT_CLASS_CONFIG)
docker/Dockerfile   PyTorch 2.3.1 / CUDA 12.1 image; downloads the official weights
run.sh              starts the container with your input, output folder and display
tools/              make_readme_figures.py: regenerates the screenshots above without a display
```

Older experiments (K-Means, HDBSCAN and semantic frame selectors, water detection) remain in the other
branches of this repository.

## Credits and license

Built on [GroundingDINO](https://github.com/IDEA-Research/GroundingDINO) (IDEA Research) and
[SAM 2](https://github.com/facebookresearch/sam2) (Meta AI), both Apache-2.0. Their weights are
downloaded from the official sources when the image is built. This repository does not redistribute them.

Copyright 2026 Kevin Saavedra ([@Saavkd7](https://github.com/Saavkd7)). HITL is free
software under the [GNU AGPL-3.0](LICENSE): you may use, change and share it, but if you distribute a
modified version, or let others use one over a network, you must offer them its source code under the same license.

**Commercial license.** To use HITL in a closed-source product or service, ask the author for a separate
commercial license through [GitHub](https://github.com/Saavkd7).
