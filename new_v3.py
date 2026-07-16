# ==========================================
# new_v3.py (V3 — SAHI-style tiled inference: 5 tiles + 1 full-frame pass)
#
# WHY THIS FILE EXISTS (do not delete new.py, this is additive):
# In new.py, GroundingDINOMotor.transform_pipeline does
#   T.RandomResize([800], max_size=1333)
# which crushes every 2704x1520 GoPro frame down to <=800px on the short
# side BEFORE GroundingDINO ever sees it. A distant person/car that is
# 40x60px in the source frame becomes ~12x18px after that resize — below
# what the model can resolve. That is the real cause of missed far-away
# detections, not the text prompt (verified against IDEA-Research/
# GroundingDINO docs + arXiv:2408.11221, "On the Potential of
# Open-Vocabulary Models for Object Detection in Unusual Street Scenes").
#
# Fix: run inference on 5 overlapping crops of the frame (each close to
# the model's native 800px target, so distant objects keep far more real
# resolution) PLUS 1 pass on the full frame (so near/large objects that
# straddle a tile boundary are still caught whole), then merge all boxes
# per-class with NMS. This is the standard SAHI recipe (Akyon et al. 2022,
# arXiv:2202.06934), applied manually here because this project's
# GroundingDINO checkpoint (SwinB, raw IDEA-Research format) is not the
# HuggingFace Transformers build that the `sahi` PyPI package supports
# out of the box.
# ==========================================
import os
import cv2
import torch
import torchvision.ops as ops
from torchvision.ops import box_convert
import numpy as np
from PIL import Image
import groundingdino.datasets.transforms as T
from groundingdino.util.inference import load_model, predict
import sys
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
import hydra
from hydra import initialize_config_dir

DEFAULT_CLASS_CONFIG = {
    0: {
        "names": ["person", "pedestrian"],
        "conf": 0.25, "nms": 0.40, "max_area": 0.30, "min_y": 0.0, "max_y": 1.0
    },
    1: {
        "names": ["car", "truck", "bus", "vehicle"],
        "conf": 0.35, "nms": 0.40, "max_area": 0.60, "min_y": 0.0, "max_y": 0.90
    },
    2: {
        "names": ["tree"],
        "conf": 0.35, "nms": 0.40, "max_area": 0.60, "min_y": 0.0, "max_y": 0.90
    }

}


class GroundingDINOMotor:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Docker Internal Paths
        GD_CHECKPOINT = "/app/gdino_checkpoints/groundingdino_swinb_cogcoor.pth"
        GD_CONFIG     = "/app/GroundingDINO/groundingdino/config/GroundingDINO_SwinB_cfg.py"
        CHECKPOINT    = "/app/segment-anything-2/checkpoints/sam2.1_hiera_large.pt"
        CONFIG_DIR    = "/app/segment-anything-2/sam2/configs/sam2.1"
        CONFIG_NAME   = "sam2.1_hiera_l"

        print(f"--> [MOTOR V3] Initializing Topographer (DINO) on {self.device.upper()}.")
        self.model = load_model(
            model_config_path=GD_CONFIG,
            model_checkpoint_path=GD_CHECKPOINT,
            device=self.device
        )
        self.model = self.model.to(self.device)
        self.model.eval()

        self.transform_pipeline = T.Compose([
            T.RandomResize([800], max_size=1333),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        print(f"--> [MOTOR V3] Initializing Painter (SAM 2) on {self.device.upper()}.")
        hydra.core.global_hydra.GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=CONFIG_DIR, job_name="sam2"):
            self.sam2_model = build_sam2(CONFIG_NAME, None, device=self.device)

        sd = torch.load(CHECKPOINT, map_location=self.device)
        if "model" in sd:
            sd = sd["model"]
        self.sam2_model.load_state_dict(sd, strict=False)
        self.sam2_predictor = SAM2ImagePredictor(self.sam2_model)

    def extract_raw_boxes_from_image(self, frame_bgr, class_config):
        """Atomic Inference: one pass per class to prevent semantic confusion.
        Unchanged from new.py — this is also the per-crop worker called by
        extract_raw_boxes_from_image_sliced() below, once per tile and once
        for the full frame."""
        frame_rgb    = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image_source = Image.fromarray(frame_rgb)
        h, w         = frame_bgr.shape[:2]
        image_tensor, _ = self.transform_pipeline(image_source, None)
        image_tensor = image_tensor.to(self.device)

        out_boxes, out_scores, out_class_ids = [], [], []

        with torch.inference_mode():
            for cls_id_str, cls_data in class_config.items():
                cls_id      = int(cls_id_str)
                flat_prompt = " . ".join(cls_data["names"]).lower().strip() + "."

                boxes, confidences, _ = predict(
                    model=self.model, image=image_tensor, caption=flat_prompt,
                    box_threshold=0.05, text_threshold=0.05, device=self.device
                )

                if boxes.shape[0] > 0:
                    boxes       = boxes.to(self.device)
                    confidences = confidences.to(self.device)
                    boxes_abs   = boxes * torch.Tensor([w, h, w, h]).to(self.device)
                    boxes_xyxy  = box_convert(boxes=boxes_abs, in_fmt="cxcywh", out_fmt="xyxy")

                    keep_idx    = ops.nms(boxes_xyxy, confidences, iou_threshold=0.60)
                    boxes_xyxy  = boxes_xyxy[keep_idx]
                    confidences = confidences[keep_idx]

                    for j in range(boxes_xyxy.shape[0]):
                        x1, y1, x2, y2 = boxes_xyxy[j].tolist()
                        out_boxes.append([
                            ((x1+x2)/2)/w, ((y1+y2)/2)/h,
                            (x2-x1)/w,     (y2-y1)/h
                        ])
                        out_scores.append(confidences[j].item())
                        out_class_ids.append(cls_id)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return np.array(out_boxes), np.array(out_scores), np.array(out_class_ids)

    def _compute_five_tiles(self, w, h, overlap_ratio=0.2):
        """
        4 overlapping quadrants (full-frame coverage) + 1 centered tile.
        The 5th/center tile targets the vanishing-point region of the
        image, where a forward-facing camera (dashcam/CCTV/GoPro chest
        mount) concentrates distant, small people and cars — that region
        gets covered twice (once by whichever quadrant(s) reach it, once
        by the dedicated center tile).

        Tile size follows the SAHI slicing formula (Akyon et al. 2022,
        arXiv:2202.06934; overlap_ratio=0.2 is SAHI's own library default):
            tile_dim = full_dim / (2 - overlap_ratio)
        so that two tiles placed at the extremes of one axis jointly span
        the full axis with exactly `overlap_ratio` overlap between them.
        """
        tile_w = int(w / (2 - overlap_ratio))
        tile_h = int(h / (2 - overlap_ratio))

        tiles = [
            (0, 0, tile_w, tile_h),                      # top-left
            (w - tile_w, 0, w, tile_h),                  # top-right
            (0, h - tile_h, tile_w, h),                  # bottom-left
            (w - tile_w, h - tile_h, w, h),               # bottom-right
        ]

        cx, cy = w // 2, h // 2
        cx1, cy1 = cx - tile_w // 2, cy - tile_h // 2
        tiles.append((cx1, cy1, cx1 + tile_w, cy1 + tile_h))  # center (5th tile)

        return tiles

    def extract_raw_boxes_from_image_sliced(self, frame_bgr, class_config,
                                             overlap_ratio=0.2, merge_nms_iou=0.60):
        """
        V3 entry point: 5 overlapping tiles + 1 full-frame pass, merged
        per-class with NMS. Drop-in replacement for
        extract_raw_boxes_from_image() — same call signature, same return
        contract (boxes_norm [cx,cy,w,h] relative to the FULL frame,
        scores, class_ids) — so Framework_v3.py only needs to swap which
        method it calls.

        Cost: ~6x the GroundingDINO forward passes of the unsliced method
        per frame (5 tiles + 1 full pass, each looping over every class in
        class_config exactly like the original). SAM2 mask extraction is
        unaffected — it still runs once on the full frame using the boxes
        this function returns.
        """
        h, w = frame_bgr.shape[:2]
        tiles = self._compute_five_tiles(w, h, overlap_ratio)
        passes = [(0, 0, w, h)] + tiles  # full frame first, then the 5 tiles

        all_boxes_abs, all_scores, all_class_ids = [], [], []

        for (x1, y1, x2, y2) in passes:
            crop = frame_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            b_norm, scores, c_ids = self.extract_raw_boxes_from_image(crop, class_config)
            if len(b_norm) == 0:
                continue

            crop_h, crop_w = crop.shape[:2]
            for (xc, yc, bw, bh), score, cid in zip(b_norm, scores, c_ids):
                # tile-local normalized -> tile-local absolute -> full-frame absolute
                abs_x1 = x1 + (xc - bw / 2) * crop_w
                abs_y1 = y1 + (yc - bh / 2) * crop_h
                abs_x2 = x1 + (xc + bw / 2) * crop_w
                abs_y2 = y1 + (yc + bh / 2) * crop_h
                all_boxes_abs.append([abs_x1, abs_y1, abs_x2, abs_y2])
                all_scores.append(float(score))
                all_class_ids.append(int(cid))

        if not all_boxes_abs:
            return np.array([]), np.array([]), np.array([])

        boxes_t   = torch.tensor(all_boxes_abs, dtype=torch.float32, device=self.device)
        scores_t  = torch.tensor(all_scores, dtype=torch.float32, device=self.device)
        class_ids = np.array(all_class_ids)

        final_boxes, final_scores, final_classes = [], [], []

        # NMS per class only — a person tile-duplicate must never be
        # suppressed by a nearby car detection, or vice versa.
        for cid in np.unique(class_ids):
            idx        = np.where(class_ids == cid)[0]
            cls_boxes  = boxes_t[idx]
            cls_scores = scores_t[idx]

            keep = ops.nms(cls_boxes, cls_scores, iou_threshold=merge_nms_iou)
            for k in keep:
                final_boxes.append(cls_boxes[k].tolist())
                final_scores.append(cls_scores[k].item())
                final_classes.append(int(cid))

        out_boxes_norm = [
            [((bx1 + bx2) / 2) / w, ((by1 + by2) / 2) / h,
             (bx2 - bx1) / w,       (by2 - by1) / h]
            for bx1, by1, bx2, by2 in final_boxes
        ]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return np.array(out_boxes_norm), np.array(final_scores), np.array(final_classes)

    def extract_semantic_embedding(self, frame_bgr, class_config):
        """Semantic fingerprint for ActiveLabeler. Unchanged from new.py —
        intentionally NOT tiled: this scores how representative a whole
        frame is (for diversity sampling), not where small objects are."""
        frame_rgb    = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image_source = Image.fromarray(frame_rgb)
        image_tensor, _ = self.transform_pipeline(image_source, None)
        vectors_per_class = []

        with torch.no_grad():
            image_tensor = image_tensor.to(self.device)
            for cls_id, cls_data in class_config.items():
                flat_prompt   = " . ".join(cls_data["names"]).lower().strip() + "."
                outputs       = self.model(image_tensor[None], captions=[flat_prompt])
                logits        = outputs["pred_logits"].squeeze(0)
                max_scores, _ = torch.max(logits, dim=1)
                _, topk_idx   = torch.topk(max_scores, k=min(10, max_scores.size(0)))
                top_queries   = logits[topk_idx]
                mean_query    = torch.mean(top_queries, dim=0)
                norm_query    = torch.nn.functional.normalize(mean_query, p=2, dim=0)
                vectors_per_class.append(norm_query)

            vector_fusion = torch.cat(vectors_per_class, dim=0).cpu().numpy().astype(np.float32)
            vector_fusion = np.nan_to_num(vector_fusion, nan=0.0)

        return vector_fusion

    def extract_sam2_masks(self, frame_bgr, boxes_xyxy, class_ids):
        """
        Solids (0=person, 1=car): Standard BOX prompt mode.
        Liquids (2=water): 1 POSITIVE center point + 4 NEGATIVE points
                           at the corners + bounding box as a guide.

        The negative points trick tells SAM2: 'the center is water,
        but the corners are NOT water' → the mask won't bleed into
        rocks/edges around the puddle. Additionally, we use multimask_output=True
        and select the mask with the HIGHEST SAM2 internal confidence score.

        Unchanged from new.py — runs once on the full-resolution frame
        using whichever boxes it is given (sliced or not), so it does not
        need to know about tiling at all.
        """
        if len(boxes_xyxy) == 0:
            return []

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self.sam2_predictor.set_image(frame_rgb)
        mask_results = []

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i, box in enumerate(boxes_xyxy):
                cls_id = int(class_ids[i])

                if cls_id in [0, 1]:
                    # Solids: Box mode
                    mask, _, _ = self.sam2_predictor.predict(
                        point_coords=None,
                        point_labels=None,
                        box=np.array([box]),
                        multimask_output=False
                    )
                    mask_results.append(mask)

                else:
                    # ── WATER: Central positive + Corner negative points ──
                    x1, y1, x2, y2 = box[0], box[1], box[2], box[3]
                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0

                    # 15% Inset to ensure negative points aren't exactly on the DINO edge
                    inset_x = (x2 - x1) * 0.15
                    inset_y = (y2 - y1) * 0.15

                    point_coords = np.array([
                        [cx, cy],                       # + Water (Center)
                        [x1 + inset_x, y1 + inset_y],   # - Top-Left corner
                        [x2 - inset_x, y1 + inset_y],   # - Top-Right corner
                        [x1 + inset_x, y2 - inset_y],   # - Bottom-Left corner
                        [x2 - inset_x, y2 - inset_y],   # - Bottom-Right corner
                    ], dtype=np.float32)
                    point_labels = np.array([1, 0, 0, 0, 0], dtype=np.int32)

                    masks, scores, _ = self.sam2_predictor.predict(
                        point_coords=point_coords,
                        point_labels=point_labels,
                        box=np.array([box]),             # Box as additional guide
                        multimask_output=True            # Request 3 candidates
                    )

                    # Choose the mask with the highest internal SAM2 confidence score
                    if scores is not None and len(scores) > 0:
                        best_idx     = int(np.argmax(scores))
                        best_mask    = masks[best_idx:best_idx+1]   # Keep batch dim
                        mask_results.append(best_mask)
                    else:
                        mask_results.append(masks[:1])

        return mask_results

    def calculate_water_visual_score(self, frame_bgr: np.ndarray, box_xyxy: list) -> float:
        """
        Visual score [0,1] determining how 'water-like' a region is.
          Sub-score 1: Smooth texture → low local standard deviation.
          Sub-score 2: Reflectivity   → high Value + low Saturation in HSV.
          Sub-score 3: Uniformity     → low chromatic variance.

        Unchanged from new.py.
        """
        x1, y1, x2, y2 = [int(v) for v in box_xyxy]
        h, w = frame_bgr.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        roi = frame_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return 0.0

        gray_roi      = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
        texture_score = max(0.0, 1.0 - float(np.std(gray_roi)) / 50.0)

        hsv_roi             = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        v_mean              = float(np.mean(hsv_roi[:, :, 2])) / 255.0
        s_mean              = float(np.mean(hsv_roi[:, :, 1])) / 255.0
        reflectivity_score  = v_mean * (1.0 - s_mean)

        std_color         = float(np.mean([np.std(roi[:, :, c]) for c in range(3)]))
        uniformity_score  = max(0.0, 1.0 - std_color / 60.0)

        return float(np.clip(
            (texture_score + reflectivity_score + uniformity_score) / 3.0,
            0.0, 1.0
        ))
