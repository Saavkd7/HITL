# Copyright 2026 Kevin Saavedra
# SPDX-License-Identifier: AGPL-3.0-only
# ==========================================
# engine.py: GroundingDINO (boxes) + SAM 2.1 (masks). Was PRO/new.py.
# ==========================================
import os
import cv2
import torch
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
        # Kept to concrete entity/pose phrases only. Vague scale/distance attributes
        # ("distant person", "small person far away") were removed: per Kalluri Krishna
        # Lohitsa & Wardhana (2024, arXiv:2406.19057) false positives with appreciable
        # confidence tend to occupy large image areas, and per Yang et al. (2023, arXiv
        # community reports on IDEA-Research/GroundingDINO#84) attribute-laden prompts
        # measurably raise false-detection risk versus plain entity names. Confirmed
        # empirically here: those phrases produced a dirt-road mask labeled "person" in
        # real footage from this pipeline.
        "names": [
            "person", "pedestrian", "person walking", "person from behind"
        #    "person crossing the street"
        ],
        "conf": 0.25, "nms": 0.40, "max_area": 0.15, "min_y": 0.0, "max_y": 1.0
    },
    1: {
        "names": [
            "car", "vehicle", "truck", "bus", "van", "profile bus",
            "car from behind", "parked car"
        ],
        "conf": 0.35, "nms": 0.40, "max_area": 0.60, "min_y": 0.0, "max_y": 0.90
    #},
    #2: {
    #    "names": ["tree"],
    #    "conf": 0.35, "nms": 0.40, "max_area": 0.60, "min_y": 0.0, "max_y": 0.90
    #},
    #3: {
    #    "names": ["liquid water puddle", "standing water", "water reflection"],
    #    "conf": 0.35, "nms": 0.40, "max_area": 0.60, "min_y": 0.3, "max_y": 1.0,
    #    "max_solidity": 0.88
    }
}


class GroundingDINOMotor:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Docker Internal Paths
        # Defaults match docker/Dockerfile; override with env vars to run elsewhere.
        GD_CHECKPOINT = os.getenv("HITL_GDINO_CKPT", "/app/gdino_checkpoints/groundingdino_swinb_cogcoor.pth")
        GD_CONFIG     = os.getenv("HITL_GDINO_CFG", "/app/GroundingDINO/groundingdino/config/GroundingDINO_SwinB_cfg.py")
        CHECKPOINT    = os.getenv("HITL_SAM2_CKPT", "/app/segment-anything-2/checkpoints/sam2.1_hiera_large.pt")
        CONFIG_DIR    = os.getenv("HITL_SAM2_CFG_DIR", "/app/segment-anything-2/sam2/configs/sam2.1")
        CONFIG_NAME   = "sam2.1_hiera_l"

        print(f"--> [MOTOR] Initializing Topographer (DINO) on {self.device.upper()}.")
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

        print(f"--> [MOTOR] Initializing Painter (SAM 2) on {self.device.upper()}.")
        hydra.core.global_hydra.GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=CONFIG_DIR, job_name="sam2"):
            self.sam2_model = build_sam2(CONFIG_NAME, None, device=self.device)

        sd = torch.load(CHECKPOINT, map_location=self.device)
        if "model" in sd:
            sd = sd["model"]
        self.sam2_model.load_state_dict(sd, strict=False)
        self.sam2_predictor = SAM2ImagePredictor(self.sam2_model)

    def extract_raw_boxes_from_image(self, frame_bgr, class_config):
        """Atomic Inference: one pass per class to prevent semantic confusion."""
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

                    # NMS is intentionally NOT applied here: `cfg["nms"]` is user-tunable live in the
                    # calibrator, and this function's output gets cached once per session. Suppressing
                    # here with a fixed threshold would permanently discard boxes the calibrated
                    # per-class threshold (Framework.py's cv2.dnn.NMSBoxes) could otherwise keep.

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

    def extract_semantic_embedding(self, frame_bgr, class_config):
        """Per-class presence fingerprint, used both for calibration frame selection
        and for ActiveLabeler's similarity gate.

        Returns a fixed-size vector of shape (num_classes,), in class_config order,
        where element i is the norm of class i's raw top-k mean query -- "how
        strongly does the model believe class i is present in this frame."

        This replaces an earlier design that concatenated each class's full mean
        query vector. Two problems with that: first, it normalized each class's
        block to unit norm before concatenating, which forces the total vector
        norm to always equal sqrt(num_classes) regardless of frame content --
        carrying no usable signal at all. Second, even without that bug, each
        class's block length depends on how many tokens its prompt happens to
        tokenize to (a class with three name phrases produces a longer block than
        one with a single name), so a verbose class would silently outweigh a
        terse one in any downstream distance computation, for reasons that have
        nothing to do with how visually distinct the class actually is. Reducing
        each class to a single scalar removes both problems: the vector is always
        exactly num_classes long, and every class gets exactly one, equal say in
        whatever compares two of these fingerprints.
        """
        frame_rgb    = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image_source = Image.fromarray(frame_rgb)
        image_tensor, _ = self.transform_pipeline(image_source, None)
        per_class_energy = []

        with torch.no_grad():
            image_tensor = image_tensor.to(self.device)
            for cls_id, cls_data in class_config.items():
                flat_prompt   = " . ".join(cls_data["names"]).lower().strip() + "."
                outputs       = self.model(image_tensor[None], captions=[flat_prompt])
                # pred_logits are raw, unbounded pre-sigmoid scores -- groundingdino's own
                # predict() (used in extract_raw_boxes_from_image) always calls .sigmoid()
                # on them before doing anything else. Skipping that here let raw logits
                # overflow float32 during the norm below (confirmed empirically against
                # real images: every frame produced inf). Sigmoid bounds everything to
                # (0, 1), matches the library's own convention, and is monotonic so top-k
                # selection is unaffected.
                logits        = outputs["pred_logits"].squeeze(0).sigmoid()
                max_scores, _ = torch.max(logits, dim=1)
                _, topk_idx   = torch.topk(max_scores, k=min(10, max_scores.size(0)))
                top_queries   = logits[topk_idx]
                mean_query    = torch.mean(top_queries, dim=0)
                per_class_energy.append(float(torch.linalg.norm(mean_query).item()))

        return np.nan_to_num(np.array(per_class_energy, dtype=np.float32), nan=0.0)

    @staticmethod
    def _resolve_water_class_ids(class_config):
        """Water-specific mask logic must only fire for a class actually named water/agua."""
        water_ids = set()
        if not class_config:
            return water_ids
        for cls_id, cfg in class_config.items():
            names_joined = " ".join(cfg.get("names", [])).lower()
            if "water" in names_joined or "agua" in names_joined:
                water_ids.add(int(cls_id))
        return water_ids

    def extract_sam2_masks(self, frame_bgr, boxes_xyxy, class_ids, class_config=None):
        """
        Solids: Standard BOX prompt mode.
        Water (only if a class in class_config is named water/agua): 1 POSITIVE
                           center point + 4 NEGATIVE points at the corners +
                           bounding box as a guide.

        The negative points trick tells SAM2: 'the center is water,
        but the corners are NOT water' → the mask won't bleed into
        rocks/edges around the puddle. Additionally, we use multimask_output=True
        and select the mask with the HIGHEST SAM2 internal confidence score.

        Any class not identified as water is processed normally (box mode),
        so unrelated classes (e.g. "tree") never get the water-only treatment.
        """
        if len(boxes_xyxy) == 0:
            return []

        water_ids = self._resolve_water_class_ids(class_config)

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self.sam2_predictor.set_image(frame_rgb)
        mask_results = []

        with torch.inference_mode(), torch.autocast(self.device, dtype=torch.bfloat16):
            for i, box in enumerate(boxes_xyxy):
                cls_id = int(class_ids[i])

                if cls_id not in water_ids:
                    # Solids (default): Box mode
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
