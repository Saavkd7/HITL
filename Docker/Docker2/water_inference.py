"""
water_inference.py
Detección directa de agua/inundación usando GroundingDINO + SAM2.
Uso:
    python water_inference.py --input /path/to/image_or_folder_or_video
    python water_inference.py --input video.mp4 --save_labels   # exporta YOLO seg labels
    python water_inference.py --input frames/ --conf 0.25       # ajustar confianza
"""

import argparse
import os
import sys
import cv2
import numpy as np
from pathlib import Path

import new as backend

WATER_CLASS_CONFIG = {
    2: {
        "names": ["water puddle", "wet road", "standing water", "flood water"],
        "conf":       0.25,
        "nms":        0.30,
        "max_area":   0.80,
        "min_y":      0.20,
        "max_y":      1.0,
        "max_solidity": 0.85,
    }
}

WATER_COLOR = (255, 180, 0)   # azul-cyan en BGR


def process_frame(engine, frame_bgr, conf_threshold, save_labels=False):
    """
    Corre GroundingDINO + SAM2 en un frame.
    Retorna (annotated_frame, yolo_lines).
    """
    b_norm, scores, c_ids = engine.extract_raw_boxes_from_image(frame_bgr, WATER_CLASS_CONFIG)
    h, w = frame_bgr.shape[:2]

    annotated = frame_bgr.copy()
    overlay   = frame_bgr.copy()
    yolo_lines = []

    if len(b_norm) == 0:
        return annotated, yolo_lines

    b_abs = np.array([
        [int((xc - bw/2)*w), int((yc - bh/2)*h), int(bw*w), int(bh*h)]
        for xc, yc, bw, bh in b_norm
    ])

    cfg = WATER_CLASS_CONFIG[2]
    areas   = b_norm[:, 2] * b_norm[:, 3]
    y_cents = b_norm[:, 1]

    mask_filter = (
        (c_ids == 2) &
        (scores >= conf_threshold) &
        (areas  <= cfg["max_area"]) &
        (y_cents >= cfg["min_y"]) &
        (y_cents <= cfg["max_y"])
    )

    c_boxes = b_abs[mask_filter]
    c_scores = scores[mask_filter]

    if len(c_boxes) == 0:
        return annotated, yolo_lines

    indices = cv2.dnn.NMSBoxes(
        bboxes=c_boxes.tolist(),
        scores=c_scores.tolist(),
        score_threshold=conf_threshold,
        nms_threshold=cfg["nms"]
    )

    if len(indices) == 0:
        return annotated, yolo_lines

    sam_boxes, sam_classes = [], []
    for idx in indices.flatten():
        bx, by, bw_b, bh_b = c_boxes[idx]
        sam_boxes.append([bx, by, bx + bw_b, by + bh_b])
        sam_classes.append(2)

    # Visual score filter + SAM2
    filtered_boxes, filtered_classes = [], []
    for box in sam_boxes:
        vs = engine.calculate_water_visual_score(frame_bgr, box)
        if vs >= 0.15:   # umbral bajo para no perder agua real
            filtered_boxes.append(box)
            filtered_classes.append(2)

    if not filtered_boxes:
        return annotated, yolo_lines

    masks = engine.extract_sam2_masks(frame_bgr, filtered_boxes, filtered_classes)

    for i, mask_single in enumerate(masks):
        m = mask_single[0] if mask_single.ndim == 3 else mask_single
        solidity_limit = cfg["max_solidity"]

        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        main_cnt  = max(contours, key=cv2.contourArea)
        real_area = cv2.contourArea(main_cnt)
        hull_area = cv2.contourArea(cv2.convexHull(main_cnt))
        solidity  = (real_area / hull_area) if hull_area > 0 else 1.0

        if solidity > solidity_limit or real_area < 300:
            continue

        overlay[m.astype(bool)] = WATER_COLOR
        cv2.drawContours(annotated, [main_cnt], -1, WATER_COLOR, 2)

        x, y, _, _ = cv2.boundingRect(main_cnt)
        vs = engine.calculate_water_visual_score(frame_bgr, filtered_boxes[i])
        cv2.putText(annotated, f"water {vs:.2f}", (x, max(y - 5, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, WATER_COLOR, 2)

        if save_labels:
            cnt_flat = main_cnt.flatten().astype(float)
            cnt_flat[0::2] /= w
            cnt_flat[1::2] /= h
            coords_str = " ".join([f"{v:.6f}" for v in cnt_flat])
            yolo_lines.append(f"0 {coords_str}")   # class 0 = water

    annotated = cv2.addWeighted(overlay, 0.35, annotated, 0.65, 0)
    return annotated, yolo_lines


def run(input_path, output_dir, conf_threshold, save_labels):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if save_labels:
        (output_dir / "labels").mkdir(exist_ok=True)

    print("Loading GroundingDINO + SAM2...")
    engine = backend.GroundingDINOMotor()
    print("Models ready.\n")

    input_path = Path(input_path)

    # --- Carpeta de imágenes ---
    if input_path.is_dir():
        files = sorted(input_path.glob("*.jpg")) + sorted(input_path.glob("*.png"))
        print(f"Found {len(files)} images in {input_path}")
        for i, img_path in enumerate(files):
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            annotated, yolo_lines = process_frame(engine, frame, conf_threshold, save_labels)
            out_img = output_dir / img_path.name
            cv2.imwrite(str(out_img), annotated)
            if save_labels and yolo_lines:
                label_path = output_dir / "labels" / (img_path.stem + ".txt")
                label_path.write_text("\n".join(yolo_lines))
            print(f"[{i+1}/{len(files)}] {img_path.name} — {len(yolo_lines)} water regions")

    # --- Video ---
    elif input_path.suffix.lower() in [".mp4", ".avi", ".mov", ".mkv"]:
        cap = cv2.VideoCapture(str(input_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        out_video = str(output_dir / (input_path.stem + "_water.mp4"))
        writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (1280, 720))
        frame_id = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, (1280, 720))
            annotated, yolo_lines = process_frame(engine, frame, conf_threshold, save_labels)
            writer.write(annotated)
            if save_labels and yolo_lines:
                label_path = output_dir / "labels" / f"frame_{frame_id:06d}.txt"
                img_path   = output_dir / f"frame_{frame_id:06d}.jpg"
                cv2.imwrite(str(img_path), frame)
                label_path.write_text("\n".join(yolo_lines))
            if frame_id % 30 == 0:
                print(f"[{frame_id}/{total}] {len(yolo_lines)} water regions")
            frame_id += 1
        cap.release()
        writer.release()
        print(f"Video saved: {out_video}")

    # --- Imagen única ---
    else:
        frame = cv2.imread(str(input_path))
        if frame is None:
            sys.exit(f"Cannot read: {input_path}")
        annotated, yolo_lines = process_frame(engine, frame, conf_threshold, save_labels)
        out_img = output_dir / input_path.name
        cv2.imwrite(str(out_img), annotated)
        if save_labels and yolo_lines:
            label_path = output_dir / "labels" / (input_path.stem + ".txt")
            label_path.write_text("\n".join(yolo_lines))
        print(f"Done — {len(yolo_lines)} water regions → {out_img}")

    print(f"\nResults in: {output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",       required=True, help="Image, folder, or video path")
    parser.add_argument("--output",      default="output/water_inference", help="Output directory")
    parser.add_argument("--conf",        type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--save_labels", action="store_true", help="Export YOLO segmentation labels")
    args = parser.parse_args()
    run(args.input, args.output, args.conf, args.save_labels)
