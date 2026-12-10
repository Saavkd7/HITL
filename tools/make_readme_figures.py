"""Regenerate the README screenshots without a display.

Runs the real pipeline (calibration + labeling) inside the container, but replaces the OpenCV window
calls: every frame the calibrator would show is saved to disk, and the key presses come from a
fixed script instead of a keyboard.

Usage (inside the container, cwd = output folder):
    python /app/tools/make_readme_figures.py <image_folder> <screens_dir>
"""
import os
import sys

import cv2

sys.path.insert(0, "/app/hitl")

IN_DIR, SCREENS = sys.argv[1], sys.argv[2]
os.makedirs(SCREENS, exist_ok=True)

# Key script for the calibrator: look at frame 1, lower person CONF twice, next frame,
# switch focus to cars (TAB), next frame, accept (ENTER).
KEYS = [ord("s"), ord("s"), ord("l"), 9, ord("l"), 13]
_shown, _step = {}, [0]


def _imshow(name, img):
    _shown[name] = img.copy()


def _wait_key(_delay=0):
    for name, img in _shown.items():
        tag = "viewer" if "VIEWER" in name else "controls"
        cv2.imwrite(os.path.join(SCREENS, f"calib_{_step[0]:02d}_{tag}.jpg"), img)
    key = KEYS[_step[0]] if _step[0] < len(KEYS) else 13
    _step[0] += 1
    return key


cv2.imshow, cv2.waitKey = _imshow, _wait_key
cv2.namedWindow = cv2.destroyAllWindows = cv2.destroyWindow = lambda *a, **k: None

import framework  # noqa: E402  (after the patch, so the calibrator uses it)

framework.FrameworkOrchestrator(os.path.abspath(IN_DIR), "output/temp_frames", "output/dataset_final").start_pipeline()
print(f"[FIGURES] calibrator screens saved: {_step[0]}")
