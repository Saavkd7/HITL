# YOLO11-Seg Training Guide
## Water Segmentation — From Zero to Trained Model

---

## Overview

This guide walks you through training a YOLO11 segmentation model to detect **water** in images and video, using your own labeled dataset. The pipeline has 5 stages:

```
1. Install dependencies
2. Prepare labeled images
3. Split dataset (train/val)
4. Train the model
5. Test on video
```

---

## 1. Installation

### System Requirements
- Python 3.10+
- NVIDIA GPU with CUDA (recommended: 8GB+ VRAM)
- CUDA 11.8 or 12.x installed

### Install Ultralytics (YOLO11)

```bash
pip install ultralytics
```

Verify the install:
```bash
python -c "import ultralytics; ultralytics.checks()"
```

You should see your GPU listed (e.g., `CUDA:0 NVIDIA RTX ...`).

### Other dependencies

```bash
pip install opencv-python
```

---

## 2. Dataset Structure

Before running any script, your raw data must follow this layout:

```
HITL/
  dataset/
    images/          ← all your .jpg / .png photos of water
      frame_000001.jpg
      frame_000002.jpg
      ...
    labels/          ← one .txt per image (same filename, different extension)
      frame_000001.txt
      frame_000002.txt
      ...
```

### Label format (YOLO Segmentation)

Each `.txt` file contains one line per object in the image:

```
<class_id> <x1> <y1> <x2> <y2> ... <xn> <yn>
```

- `class_id` = `0` (Water is the only active class in this project)
- Coordinates are **normalized** (0.0 to 1.0 relative to image width/height)
- Each point is a vertex of the polygon that outlines the water mask

**Example** (`frame_000001.txt`):
```
0 0.12 0.88 0.45 0.76 0.67 0.91 0.30 0.99
```

If an image has no water, create an **empty** `.txt` file (zero bytes).

> To generate these labels, use a tool like **Roboflow**, **Label Studio**, or **CVAT** — export in "YOLO Segmentation" format.

---

## 3. Split Dataset — `split_dataset.py`

This script divides your raw dataset into **80% train / 20% validation** and organizes it into the folder structure that YOLO expects.

### What it does

1. Reads all images from `dataset/images/`
2. Shuffles them randomly (seed=42 for reproducibility)
3. Copies 80% → `DS/train/images/` + `DS/train/labels/`
4. Copies 20% → `DS/val/images/` + `DS/val/labels/`

### The script (`split_dataset.py`)

> **Important:** The script below is corrected to output into `/DS/`, which is what `data.yaml` expects.

```python
import os
import shutil
import random

# --- CONFIGURATION ---
src_images = "/home/kevin/Documents/HITL/dataset/images"
src_labels = "/home/kevin/Documents/HITL/dataset/labels"
output_dir = "/home/kevin/Documents/HITL/DS"   # must match data.yaml path

split_ratio = 0.8  # 80% train, 20% val
random.seed(42)

# Create YOLO folder structure
for folder in ['train', 'val']:
    os.makedirs(os.path.join(output_dir, folder, 'images'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, folder, 'labels'), exist_ok=True)

image_extensions = ('.jpg', '.jpeg', '.png')
image_files = [f for f in os.listdir(src_images) if f.lower().endswith(image_extensions)]
random.shuffle(image_files)

split_point = int(len(image_files) * split_ratio)
train_files = image_files[:split_point]
val_files   = image_files[split_point:]

def copy_files(file_list, subset):
    for image_name in file_list:
        base_name = os.path.splitext(image_name)[0]
        shutil.copy(
            os.path.join(src_images, image_name),
            os.path.join(output_dir, subset, 'images', image_name)
        )
        label_path = os.path.join(src_labels, base_name + ".txt")
        if os.path.exists(label_path):
            shutil.copy(label_path, os.path.join(output_dir, subset, 'labels', base_name + ".txt"))

copy_files(train_files, 'train')
copy_files(val_files,   'val')

print(f"Split complete — Train: {len(train_files)} | Val: {len(val_files)}")
print(f"Output: {output_dir}")
```

### Run it

```bash
cd /home/kevin/Documents/HITL
python split_dataset.py
```

### Expected output after running

```
DS/
  train/
    images/   ← 80% of your photos
    labels/   ← their corresponding .txt masks
  val/
    images/   ← 20% of your photos
    labels/   ← their corresponding .txt masks
```

---

## 4. Configure `data.yaml`

This file tells YOLO where to find your data and what classes exist.

**File:** `data.yaml`
```yaml
path: /home/kevin/Documents/HITL/DS   # root folder (must match split_dataset.py output_dir)
train: train/images                    # relative to path
val: val/images                        # relative to path

names:
  0: Water                             # class 0 = Water (only active class)
  # 1: Car                             # commented out — not used
  # 2: Person                          # commented out — not used
```

No changes needed here — it is already configured correctly as long as `split_dataset.py` writes to `/DS/`.

---

## 5. Train the Model — `train.py`

### What it does

- Loads `yolo11n-seg.pt` — the pretrained YOLO11 nano segmentation model (smallest/fastest, good for limited data)
- Fine-tunes it on your water dataset
- Saves the best weights automatically

### The script (`train.py`)

```python
from ultralytics import YOLO

model = YOLO("yolo11n-seg.pt")   # downloads automatically on first run if not present

results = model.train(
    data="data.yaml",   # path to your dataset config
    epochs=100,         # number of training cycles (100-150 is good for small datasets)
    imgsz=640,          # resize all images to 640x640
    batch=16,           # images per GPU step — lower to 8 if you run out of VRAM
    patience=20,        # stop early if no improvement for 20 consecutive epochs
    augment=True,       # applies random flips, crops, color jitter — critical with few images
    device=0            # GPU 0 (use device="cpu" if no GPU)
)
```

### Run it

```bash
cd /home/kevin/Documents/HITL
python train.py
```

### What happens during training

YOLO prints a live table each epoch:
```
Epoch    GPU_mem   box_loss  seg_loss  cls_loss  dfl_loss  Instances  Size
1/100      2.1G     1.234     0.876     1.102     1.045         12     640
...
```

Key metrics to watch:
| Metric | What it means | Good value |
|---|---|---|
| `seg_loss` | mask prediction error | decreasing over epochs |
| `box_loss` | bounding box error | decreasing |
| `mAP50` | accuracy at 50% IoU threshold | > 0.7 is solid |
| `mAP50-95` | stricter accuracy | > 0.5 is solid |

### Where are the trained weights?

```
~/.pyenv/runs/segment/train1/
  weights/
    best.pt      ← use this for inference (best validation performance)
    last.pt      ← last epoch (not always best)
  results.png    ← loss and metric curves plotted
  confusion_matrix.png
```

Each new training run increments: `train1`, `train2`, `train3`, ...

---

## 6. Test on Video — `testing.py`

Once training is done, test your model on a video file.

### The script (`testing.py`)

```python
from ultralytics import YOLO
import cv2

# Load your best trained weights
model = YOLO("/home/kevin/.pyenv/runs/segment/train1/weights/best.pt")

results = model.predict(
    source="video.mp4",   # path to your test video
    stream=True,          # stream mode — saves memory for long videos
    show=True,            # opens a live preview window
    conf=0.25,            # confidence threshold (lower = more detections, more noise)
    device=0              # GPU 0
)

for r in results:
    if cv2.waitKey(1) & 0xFF == ord('q'):   # press Q to quit
        break

cv2.destroyAllWindows()
```

### Run it

```bash
cd /home/kevin/Documents/HITL
python testing.py
```

> Update the `best.pt` path to match your latest training run number (train1, train2, etc.)

---

## 7. Complete Run Order

```bash
# Step 1 — split your labeled images
python split_dataset.py

# Step 2 — train the model (takes minutes to hours depending on GPU)
python train.py

# Step 3 — test on video
python testing.py
```

---

## 8. Troubleshooting

### "CUDA out of memory"
Lower the batch size in `train.py`:
```python
batch=8   # or batch=4
```

### "No labels found" / "0 images"
- Confirm `data.yaml` path matches where `split_dataset.py` wrote the output (`/DS/`)
- Confirm each image has a `.txt` file with the same base name
- Check labels are not empty unless the image truly has no water

### "best.pt not found" in testing.py
Update the path to match your actual run number:
```python
model = YOLO("/home/kevin/.pyenv/runs/segment/train2/weights/best.pt")
#                                                     ^^^^^
```

### Low accuracy (mAP < 0.4)
- Increase epochs: `epochs=150`
- Add more labeled images (aim for 300+ for better generalization)
- Verify label quality — incorrect polygons are the #1 cause of poor results

### Model downloads `yolo11n-seg.pt` slowly or fails
Manually download from Ultralytics and place in the project root:
```bash
wget https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt
```

---

## 9. File Summary

| File | Role |
|---|---|
| `dataset/images/` | Raw labeled images (input) |
| `dataset/labels/` | YOLO polygon mask `.txt` files |
| `split_dataset.py` | Splits raw data → DS/train and DS/val |
| `data.yaml` | Dataset config for YOLO (paths + class names) |
| `DS/` | Organized dataset consumed by trainer |
| `train.py` | Trains YOLO11n-seg on your water dataset |
| `yolo11n-seg.pt` | Pretrained base model (starting point) |
| `runs/segment/trainX/weights/best.pt` | Your trained model (output) |
| `testing.py` | Runs trained model on a video file |
