# ==========================================
# Framework.py (Refactored for Docker - Video/Image Hybrid)
# ==========================================
import os
import cv2
import json
import numpy as np
from dataclasses import dataclass, field
import sys
import torch 
from pathlib import Path

try: 
    import new as backend_dino
    print(" Backend 'new.py' Loaded Successfully.")
except ImportError as e: 
    sys.exit(f" ERROR: Could not load 'new'. Detail: {e}")

# ==========================================
# 2. DATA STRUCTURE
# ==========================================
@dataclass
class ProfileConfig:
    video_path: str
    class_config: dict = field(default_factory=lambda: backend_dino.DEFAULT_CLASS_CONFIG.copy())
    centroids: list = field(default_factory=list)
    # Derived during calibration as the p95 of real distance-to-nearest-centroid
    # over the candidate frames seen along the way (see _extract_frames_energy).
    # 0.85 here is only the pre-calibration fallback -- empirically, on real
    # footage, 0.85 turned out to be a full no-op (100% of frames accepted, real
    # distances topped out around 0.18), so this must never be treated as a
    # tuned value, only as "no calibration ran yet".
    confidence_threshold: float = 0.85

    def __post_init__(self):
        if self.class_config:
            # Ensure keys are integers for processing
            self.class_config = {int(k): v for k, v in self.class_config.items()}

    @classmethod
    def load_or_default(cls, filepath, video_path):
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
                return cls(**data)
        except Exception:
            return cls(video_path=video_path, class_config=backend_dino.DEFAULT_CLASS_CONFIG.copy())

    def save(self, filepath="optimal_profile.json"):
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump({
                "video_path": self.video_path,
                "class_config": self.class_config,
                "centroids": self.centroids,
                "confidence_threshold": self.confidence_threshold
            }, f, indent=4)

COLOR_PALETTE = [(0, 255, 0), (0, 165, 255), (255, 0, 255), (255, 255, 0), (0, 0, 255)]

# ==========================================
# 2b. OCCLUSION-AWARE POLYGON EXTRACTION
# ==========================================
# min_index / merge_multi_segment vendored verbatim from
# ultralytics.data.converter (v8.4.14). Same bridging Ultralytics' official
# COCO->YOLO converter applies to occlusion-split instances, so YOLO
# pretrained weights have already seen polygons of this shape. Vendored
# (not imported) because they are private internals with no semver guarantee
# and this repo has no CI to catch an upstream rename.

def min_index(arr1, arr2):
    """Index pair (i in arr1, j in arr2) of the closest points between two (N,2) arrays."""
    dis = ((arr1[:, None, :] - arr2[None, :, :]) ** 2).sum(-1)
    return np.unravel_index(np.argmin(dis, axis=None), dis.shape)


def merge_multi_segment(segments):
    """Merge multiple (N,2) segments into one polygon, bridging consecutive
    segments at their closest point pair with a zero-area back-and-forth line."""
    s = []
    segments = [np.array(i).reshape(-1, 2) for i in segments]
    idx_list = [[] for _ in range(len(segments))]

    for i in range(1, len(segments)):
        idx1, idx2 = min_index(segments[i - 1], segments[i])
        idx_list[i - 1].append(idx1)
        idx_list[i].append(idx2)

    for k in range(2):
        if k == 0:
            for i, idx in enumerate(idx_list):
                if len(idx) == 2 and idx[0] > idx[1]:
                    idx = idx[::-1]
                    segments[i] = segments[i][::-1, :]

                segments[i] = np.roll(segments[i], -idx[0], axis=0)
                segments[i] = np.concatenate([segments[i], segments[i][:1]])
                if i in {0, len(idx_list) - 1}:
                    s.append(segments[i])
                else:
                    idx = [0, idx[1] - idx[0]]
                    s.append(segments[i][idx[0]: idx[1] + 1])
        else:
            for i in range(len(idx_list) - 1, -1, -1):
                if i not in {0, len(idx_list) - 1}:
                    idx = idx_list[i]
                    nidx = abs(idx[1] - idx[0])
                    s.append(segments[i][nidx:])
    return s


def extract_instance_polygon(mask_u8, allow_bridge, min_area=300):
    """One SAM2 instance mask -> one YOLO polygon contour.

    Returns (contour (N,1,2) int32, n_parts_kept, bridged, area) or
    (None, 0, False, 0.0) when the mask has no contours. `area` is the sum of
    the kept parts' individual contour areas — cv2.contourArea on the bridged
    polygon itself is WRONG (signed areas of opposite-orientation parts cancel
    under Green's formula; measured 0.40x the true area on a 3-part split), so
    callers must use this value for area/solidity gates, never recompute.

    allow_bridge=True (solids): every connected component above min_area is
    kept and bridged into a single polygon — an instance split in two by an
    occluder (pole) stays ONE label line instead of losing the smaller piece.
    allow_bridge=False (water): separate blobs are separate real puddles, not
    one occluded instance; keep the largest only (previous behavior).

    merge_multi_segment chains parts in list order, so parts are pre-ordered
    by greedy centroid proximity (findContours order is not spatial). If the
    bridged polygon does not rasterize back to a single connected region
    (pathological self-intersection), fall back to the largest part.
    """
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0, False, 0.0
    largest = max(contours, key=cv2.contourArea)

    if not allow_bridge:
        return largest, 1, False, cv2.contourArea(largest)

    parts = [c for c in contours if cv2.contourArea(c) > min_area and len(c) >= 3]
    if len(parts) < 2:
        return largest, 1, False, cv2.contourArea(largest)

    cents = [c.reshape(-1, 2).mean(axis=0) for c in parts]
    order = [int(np.argmax([cv2.contourArea(c) for c in parts]))]
    remaining = set(range(len(parts))) - {order[0]}
    while remaining:
        last = cents[order[-1]]
        nxt = min(remaining, key=lambda j: float(((cents[j] - last) ** 2).sum()))
        order.append(nxt)
        remaining.remove(nxt)

    segs = [parts[i].reshape(-1, 2).astype(np.float64) for i in order]
    merged = np.concatenate(merge_multi_segment(segs), axis=0)
    cnt = merged.round().astype(np.int32).reshape(-1, 1, 2)

    x, y, w, h = cv2.boundingRect(cnt)
    canvas = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.fillPoly(canvas, [cnt - np.array([x - 1, y - 1])], 1)
    n_labels, _ = cv2.connectedComponents(canvas)
    if n_labels - 1 != 1:
        return largest, len(parts), False, cv2.contourArea(largest)

    return cnt, len(parts), True, float(sum(cv2.contourArea(p) for p in parts))

# ==========================================
# 3. THE CALIBRATOR (VIEWER WITH SAM 2)
# ==========================================
class ZeroLatencyCalibrator:
    def __init__(self, engine, config):
        self.engine, self.config, self.cache = engine, config, []

    def _extract_frames_energy(self, source_path, k):
        """
         Sampling Energy cubics (Replaces K-Means)
        Supports both videos and folders.

        Each bucket is assigned a class to champion, round robin over class_config,
        so a rare class (e.g. water) gets guaranteed dedicated buckets instead of
        being crowded out by whichever class happens to vary more overall. Within a
        bucket, among candidates whose overall energy clears the bucket's own
        median, the winner is the one that scores highest on its assigned class,
        breaking ties by novelty (max-min distance) against frames already chosen.
        This is what keeps the reference set from converging on near-duplicate
        frames when the scene is mostly static, and from a single dominant class
        crowding a rarer one out of the reference set entirely.

        Also derives self.config.confidence_threshold from real data: every
        candidate frame seen while sampling buckets (not just the k winners) has
        its distance-to-nearest-selected-centroid recorded, and the threshold is
        set to the 95th percentile of that distribution. This replaces a
        hardcoded guess (0.85) that, checked empirically against real footage,
        turned out to accept 100% of frames -- a no-op -- because real distances
        for in-distribution frames topped out around 0.18.
        """
        final_image_selection = []
        reference_vectors = []
        all_candidate_vecs = []
        anchor_counter = 0

        is_folder = os.path.isdir(source_path)

        if is_folder:
            files = sorted([
                os.path.join(source_path, f)
                for f in os.listdir(source_path)
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
            ])
            total_frames = len(files)
            if total_frames == 0:
                sys.exit(f" Folder {source_path} contains no valid images.")
        else:
            cap = cv2.VideoCapture(source_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        bucket_size = max(1, total_frames // k)
        print(f"Sampling source in {k} buckets (DIVERSITY-AWARE SELECTION)...")

        def sample_bucket(start, end, allow_low_quality=False):
            candidates = []
            step = max(1, (end - start) // 8)
            for idx in range(start, end, step):
                if idx >= total_frames: continue

                if is_folder:
                    frame = cv2.imread(files[idx])
                    if frame is None: continue
                else:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ret, frame = cap.read()
                    if not ret: continue

                if not allow_low_quality and (cv2.mean(frame)[0] < 20 or np.var(frame) < 200):
                    continue

                vec = self.engine.extract_semantic_embedding(frame, self.config.class_config)
                candidates.append((float(np.linalg.norm(vec)), frame.copy(), vec))
            return candidates

        class_ids_order = list(self.config.class_config.keys())
        n_classes = max(1, len(class_ids_order))

        for i in range(k):
            start, end = i * bucket_size, min((i + 1) * bucket_size, total_frames)
            if start >= end:
                continue

            candidates = sample_bucket(start, end)
            all_candidate_vecs.extend(v for _, _, v in candidates)

            anchor_counter += len(candidates)
            if candidates and anchor_counter % 50 < len(candidates):
                print(f"   [VRAM SECURE] Extracted {anchor_counter} TIGHT FUSION anchors...")

            if not candidates:
                continue

            target_idx = i % n_classes
            energies = np.array([c[0] for c in candidates])
            floor = np.median(energies)
            pool = [c for c in candidates if c[0] >= floor] or candidates

            if not reference_vectors:
                # No reference yet: just chase this bucket's assigned class as hard as possible.
                best_frame, best_vec = max(
                    ((f, v) for _, f, v in pool), key=lambda fv: fv[1][target_idx]
                )
            else:
                def novelty(vec):
                    return min(np.linalg.norm(vec - ref) for ref in reference_vectors)

                best_frame, best_vec = max(
                    ((f, v) for _, f, v in pool),
                    key=lambda fv: (fv[1][target_idx], novelty(fv[1]))
                )

            final_image_selection.append(best_frame)
            reference_vectors.append(best_vec.tolist())

        if not final_image_selection:
            # Every bucket came up empty (e.g. a short or uniformly dark/flat source) --
            # fall back to evenly spaced frames with no quality filter rather than
            # crashing the calibrator with an empty cache downstream.
            print(" No candidate passed the quality filter in any bucket. Falling back to raw evenly-spaced sampling.")
            fallback_step = max(1, total_frames // k)
            for idx in range(0, total_frames, fallback_step):
                if is_folder:
                    frame = cv2.imread(files[idx])
                    if frame is None: continue
                else:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ret, frame = cap.read()
                    if not ret: continue
                vec = self.engine.extract_semantic_embedding(frame, self.config.class_config)
                all_candidate_vecs.append(vec)
                final_image_selection.append(frame.copy())
                reference_vectors.append(vec.tolist())
                if len(final_image_selection) >= k:
                    break

        if not is_folder: cap.release()

        self.config.centroids = reference_vectors

        if reference_vectors and all_candidate_vecs:
            ref_arr = np.array(reference_vectors)
            nearest_dists = [
                float(np.min(np.linalg.norm(ref_arr - v, axis=1)))
                for v in all_candidate_vecs
            ]
            self.config.confidence_threshold = float(np.percentile(nearest_dists, 95))
            print(f" [THRESHOLD] Derived confidence_threshold={self.config.confidence_threshold:.4f} "
                  f"from p95 of {len(nearest_dists)} real candidate distances.")

        return final_image_selection

    def run(self, video_path, k=5):
        frames = self._extract_frames_energy(video_path, k=k)
        print(f"\n Caching tensors for {len(frames)} frames...")
        
        for f in frames:
            b_norm, scores, c_ids = self.engine.extract_raw_boxes_from_image(f, self.config.class_config)
            h, w = f.shape[:2]
            # Convert normalized boxes to absolute coordinates
            b_abs = [
                [int((xc-bw/2)*w), int((yc-bh/2)*h), int(bw*w), int(bh*h)] 
                for xc, yc, bw, bh in b_norm
            ] if len(b_norm) > 0 else []
            
            self.cache.append({
                "frame": f,
                "boxes_abs": np.array(b_abs),
                "scores": scores,
                "class_ids": c_ids
            })

        if not self.cache:
            sys.exit(f" No usable frames could be read from {video_path}. "
                     f"Check the source is not empty, corrupted, or unreadable.")

        class_list = list(self.config.class_config.keys())
        frame_idx, active_cls_index = 0, 0
        
        while True:
            data, active_cls_id, total_detected = self.cache[frame_idx], class_list[active_cls_index], 0
            img = data["frame"].copy()
            h, w = img.shape[:2]
            
            sam_boxes = []
            sam_colors = []
            sam_names = []
            sam_classes = []
            
            for cls_id in class_list:
                cfg = self.config.class_config[cls_id]
                areas = (data["boxes_abs"][:, 2] * data["boxes_abs"][:, 3]) / (w * h) if len(data["boxes_abs"]) > 0 else np.array([])
                y_cents = (data["boxes_abs"][:, 1] + (data["boxes_abs"][:, 3] / 2)) / h if len(data["boxes_abs"]) > 0 else np.array([])
                
                mask = (data["class_ids"] == cls_id) & (data["scores"] >= cfg["conf"]) & \
                       (areas <= cfg["max_area"]) & (y_cents >= cfg["min_y"]) & (y_cents <= cfg["max_y"])
                
                c_boxes, c_scores = data["boxes_abs"][mask], data["scores"][mask]
                indices = cv2.dnn.NMSBoxes(
                    bboxes=c_boxes.tolist(), 
                    scores=c_scores.tolist(), 
                    score_threshold=cfg["conf"], 
                    nms_threshold=cfg["nms"]
                )
                
                if len(indices) > 0:
                    for idx in indices.flatten():
                        bx, by, bw_b, bh_b = c_boxes[idx]
                        x1, y1, x2, y2 = bx, by, bx + bw_b, by + bh_b
                        sam_boxes.append([x1, y1, x2, y2])
                        color = COLOR_PALETTE[cls_id % len(COLOR_PALETTE)]
                        sam_colors.append(color)
                        prefix = ">> " if cls_id == active_cls_id else ""
                        sam_names.append(f"{prefix}{cfg['names'][0]}")
                        sam_classes.append(cls_id)
                        total_detected += 1
            
            if sam_boxes:
                masks = self.engine.extract_sam2_masks(data["frame"], sam_boxes, sam_classes, self.config.class_config)
                preview_water_ids = self.engine._resolve_water_class_ids(self.config.class_config)
                overlay = img.copy()
                for i, mask_single in enumerate(masks):
                    cls_target = sam_classes[i]
                    cfg_class = self.config.class_config[cls_target]
                    solidity_limit = cfg_class.get("max_solidity", 1.0)

                    m = mask_single[0] if mask_single.ndim == 3 else mask_single
                    color = sam_colors[i]

                    main_cnt, _, _, real_area = extract_instance_polygon(
                        m.astype(np.uint8), allow_bridge=cls_target not in preview_water_ids
                    )
                    if main_cnt is not None:
                        hull = cv2.convexHull(main_cnt)
                        hull_area = cv2.contourArea(hull)
                        live_solidity = (real_area / hull_area) if hull_area > 0 else 1.0
                        
                        if live_solidity > solidity_limit:
                            continue
                        
                        overlay[m.astype(bool)] = color
                        cv2.drawContours(img, [main_cnt], -1, color, 2)
                        x, y, _, _ = cv2.boundingRect(main_cnt)
                        cv2.putText(img, f"{sam_names[i]} (Sol: {live_solidity:.2f})", 
                                    (x, max(y - 5, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                img = cv2.addWeighted(overlay, 0.4, img, 0.6, 0)
            
            # CONTROL PANEL UI
            panel = np.zeros((280, 600, 3), dtype=np.uint8)
            cfg = self.config.class_config[active_cls_id]
            solidity_str = f"{cfg.get('max_solidity', 1.0):.2f}" if "max_solidity" in cfg else "N/A"
            
            cv2.putText(panel, f"Frame: {frame_idx+1}/{len(self.cache)} | Dets: {total_detected}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(panel, f"FOCUS: [{cfg['names'][0].upper()}] (TAB)", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_PALETTE[active_cls_id % len(COLOR_PALETTE)], 2)
            cv2.putText(panel, f"  [W/S] CONF: {cfg['conf']:.2f} | [E/D] NMS: {cfg['nms']:.2f}", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.putText(panel, f"  [R/F] MAX AREA: {cfg['max_area']:.2f}", (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.putText(panel, f"  [T/G] MIN Y: {cfg['min_y']:.2f} | [Y/H] MAX Y: {cfg['max_y']:.2f}", (10, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.putText(panel, f"  [U/J] MAX SOLIDITY: {solidity_str}", (10, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 200, 255), 2)
            
            cv2.imshow("Omnipotent Physics Calibrator - VIEWER", cv2.resize(img, (1280, 720)))
            cv2.imshow("Omnipotent Physics Calibrator - CONTROLS", panel)
            
            k = cv2.waitKey(0) & 0xFF
            if k == 9: # TAB
                active_cls_index = (active_cls_index + 1) % len(class_list)
            elif k == ord('w'): cfg["conf"] = min(0.99, cfg["conf"] + 0.02)
            elif k == ord('s'): cfg["conf"] = max(0.01, cfg["conf"] - 0.02)
            elif k == ord('e'): cfg["nms"] = min(0.99, cfg["nms"] + 0.05)
            elif k == ord('d'): cfg["nms"] = max(0.01, cfg["nms"] - 0.05)
            elif k == ord('r'): cfg["max_area"] = min(1.00, cfg["max_area"] + 0.02)
            elif k == ord('f'): cfg["max_area"] = max(0.01, cfg["max_area"] - 0.02)
            elif k == ord('t'): cfg["min_y"] = min(1.00, cfg["min_y"] + 0.05)
            elif k == ord('g'): cfg["min_y"] = max(0.00, cfg["min_y"] - 0.05)
            elif k == ord('y'): cfg["max_y"] = min(1.00, cfg["max_y"] + 0.05)
            elif k == ord('h'): cfg["max_y"] = max(0.00, cfg["max_y"] - 0.05)
            elif k == ord('u'): 
                if "max_solidity" in cfg: cfg["max_solidity"] = min(1.00, cfg["max_solidity"] + 0.02)
            elif k == ord('j'): 
                if "max_solidity" in cfg: cfg["max_solidity"] = max(0.01, cfg["max_solidity"] - 0.02)
            elif k in [83, ord('l')]: # Arrow Right or L
                frame_idx = (frame_idx + 1) % len(self.cache)
            elif k in [81, ord('h')]: # Arrow Left or H
                frame_idx = (frame_idx - 1) % len(self.cache)
            elif k == 13 or k in [ord('q'), ord('Q')]: # ENTER or Q
                break
        
        cv2.destroyAllWindows()
        return self.config

# ==========================================
# 4. THE GUARDIAN (Active Labeler)
# ==========================================
class ActiveLabeler:
    def __init__(self, profile_json_path, engine, confidence_threshold=0.85):
        self.engine = engine
        with open(profile_json_path, 'r') as f:
            data = json.load(f)
        # The profile's own confidence_threshold (derived during calibration from real
        # candidate distances, see ZeroLatencyCalibrator._extract_frames_energy) always
        # wins. The constructor argument is only a fallback for a profile saved before
        # this field existed.
        self.threshold = data.get("confidence_threshold", confidence_threshold)
        self.centroids = np.array(data.get("centroids", []))
        self.class_config = data.get("class_config", {})

    def evaluate_frame(self, frame) -> bool:
        if len(self.centroids) == 0: return True
        frame_features = self.engine.extract_semantic_embedding(frame, self.class_config)
        distances = np.linalg.norm(self.centroids - frame_features, axis=1)
        return np.min(distances) <= self.threshold

# ==========================================
# 5. THE ORCHESTRATOR (Dataset Factory)
# ==========================================
class FrameworkOrchestrator:
    def __init__(self, source_path, frames_dir, dataset_dir):
        self.vp, self.fd, self.dd = source_path, frames_dir, dataset_dir
        self.amb_dir = os.path.join(os.path.dirname(os.path.normpath(frames_dir)), "ambiguity")
        os.makedirs(frames_dir, exist_ok=True)
        os.makedirs(dataset_dir, exist_ok=True)
        os.makedirs(self.amb_dir, exist_ok=True)

        self.dino = backend_dino.GroundingDINOMotor()
        self.base_config = ProfileConfig(video_path=self.vp) 

    def start_pipeline(self):
        print("="*60)
        print(f"{' PURE BOX-TO-MASK PIPELINE':^60}")
        print("="*60)
        print(f"{'DEVELOPED BY: Saavkd7':^60}")
        print(f"{'EMAIL: saavedrosky70@gmail.com':^60}")
        print(f"{'PHONE: +39 351 586 1652':^60}")
        print("="*60 + "\n")
        
        json_path = "optimal_profile.json"
        final_config = ProfileConfig.load_or_default(json_path, self.vp)
        
        if not final_config.centroids:
            final_config = ZeroLatencyCalibrator(self.dino, self.base_config).run(self.vp, k=10)
            final_config.save(json_path)
            
        print("\n STARTING PHASE 2: INSTANCE SEGMENTATION EXPORT...")
        labeler = ActiveLabeler(json_path, self.dino, confidence_threshold=0.85)
        water_ids = self.dino._resolve_water_class_ids(final_config.class_config)
        bridge_stats = {"bridged": 0, "fallback": 0}

        # Frame conservation: every input frame must land in exactly one sink
        # (labeled dataset, ambiguity/, or skipped/<reason>/) — never vanish.
        skip_root = os.path.join(os.path.dirname(os.path.normpath(self.fd)), "skipped")
        for reason in ("no_objects", "class_gates", "polygon_gates"):
            os.makedirs(os.path.join(skip_root, reason), exist_ok=True)
        frame_stats = {"labeled": 0, "ambiguity": 0, "no_objects": 0,
                       "class_gates": 0, "polygon_gates": 0, "unreadable": 0}

        def _sink_skip(frame_img, name, idx, reason):
            frame_stats[reason] += 1
            path = os.path.join(skip_root, reason, f"{name}_frame{idx:06d}.jpg")
            cv2.imwrite(path, frame_img)
            print(f"[SKIP] Frame {idx}/{total_frames} - {reason}. Guardado en {path}")
        
        os.makedirs(os.path.join(self.dd, "labels"), exist_ok=True)
        os.makedirs(os.path.join(self.dd, "annotated"), exist_ok=True)

        is_folder = os.path.isdir(self.vp)
        
        if is_folder:
            files = sorted([
                os.path.join(self.vp, f) 
                for f in os.listdir(self.vp) 
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
            ])
            total_frames = len(files)
            stride = 1
        else:
            cap = cv2.VideoCapture(self.vp)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            # Set stride to process every 0.5 seconds of video
            stride = max(1, int(cap.get(cv2.CAP_PROP_FPS) * 0.5))
            video_stem = Path(self.vp).stem

        frame_idx_real, dataset_id = 0, 0

        while frame_idx_real < total_frames:
            if is_folder:
                frame = cv2.imread(files[frame_idx_real])
                if frame is None:
                    frame_stats["unreadable"] += 1
                    print(f"[SKIP] Frame {frame_idx_real}/{total_frames} - unreadable file: {files[frame_idx_real]}")
                    frame_idx_real += 1
                    continue
                base_name = Path(files[frame_idx_real]).stem
            else:
                ret, frame = cap.read()
                if not ret: break
                if frame_idx_real % stride != 0:
                    frame_idx_real += 1
                    continue
                base_name = f"{video_stem}_{dataset_id:06d}"
                
            if labeler.evaluate_frame(frame):
                b_norm, scores, c_ids = self.dino.extract_raw_boxes_from_image(frame, final_config.class_config)

                if len(b_norm) > 0:
                    h, w = frame.shape[:2]
                    b_abs = np.array([
                        [int((xc-bw/2)*w), int((yc-bh/2)*h), int(bw*w), int(bh*h)] 
                        for xc, yc, bw, bh in b_norm
                    ])
                    
                    sam_boxes, sam_classes = [], []
                    
                    for cls_id_str, cfg in final_config.class_config.items():
                        cls_id = int(cls_id_str)
                        areas = (b_norm[:, 2] * b_norm[:, 3]) 
                        y_cents = b_norm[:, 1]                
                        
                        mask = (c_ids == cls_id) & (scores >= cfg["conf"]) & \
                               (areas <= cfg["max_area"]) & (y_cents >= cfg["min_y"]) & (y_cents <= cfg["max_y"])
                        
                        c_boxes_abs, c_scores = b_abs[mask], scores[mask] 
                        indices = cv2.dnn.NMSBoxes(
                            bboxes=c_boxes_abs.tolist(), 
                            scores=c_scores.tolist(), 
                            score_threshold=cfg["conf"], 
                            nms_threshold=cfg["nms"]
                        )
                        
                        if len(indices) > 0:
                            for idx in indices.flatten():
                                bx, by, bw_b, bh_b = c_boxes_abs[idx]
                                x1, y1, x2, y2 = bx, by, bx + bw_b, by + bh_b
                                sam_boxes.append([x1, y1, x2, y2])
                                sam_classes.append(cls_id)

                    if sam_boxes:
                        masks = self.dino.extract_sam2_masks(frame, sam_boxes, sam_classes, final_config.class_config)
                        yolo_lines = []
                        annotated_frame, overlay = frame.copy(), frame.copy()
                        
                        for i, mask_single in enumerate(masks):
                            cls_target = sam_classes[i]
                            cfg_class = final_config.class_config[str(cls_target) if str(cls_target) in final_config.class_config else cls_target]
                            solidity_limit = cfg_class.get("max_solidity", 1.0)

                            m = mask_single[0]
                            color = COLOR_PALETTE[cls_target % len(COLOR_PALETTE)]
                            
                            main_cnt, n_parts, bridged, real_area = extract_instance_polygon(
                                m.astype(np.uint8), allow_bridge=cls_target not in water_ids
                            )
                            if main_cnt is not None:
                                if bridged:
                                    bridge_stats["bridged"] += 1
                                elif n_parts > 1:
                                    bridge_stats["fallback"] += 1

                                hull = cv2.convexHull(main_cnt)
                                hull_area = cv2.contourArea(hull)
                                solidity = (real_area / hull_area) if hull_area > 0 else 1.0

                                if solidity > solidity_limit:
                                    continue

                                if real_area > 300:
                                    overlay[m.astype(bool)] = color
                                    cnt_flat = main_cnt.flatten().astype(float)
                                    # Normalize coordinates for YOLO format
                                    cnt_flat[0::2] /= w 
                                    cnt_flat[1::2] /= h 
                                    coords_str = " ".join([f"{val:.6f}" for val in cnt_flat])
                                    yolo_lines.append(f"{cls_target} {coords_str}")
                                    cv2.drawContours(annotated_frame, [main_cnt], -1, color, 2)
                                    
                        annotated_frame = cv2.addWeighted(overlay, 0.4, annotated_frame, 0.6, 0)
                        
                        if yolo_lines:
                            label_path = os.path.join(self.dd, "labels", f"{base_name}.txt")
                            with open(label_path, "w") as f_txt:
                                f_txt.write("\n".join(yolo_lines))

                            cv2.imwrite(os.path.join(self.dd, f"{base_name}.jpg"), frame)
                            cv2.imwrite(os.path.join(self.dd, "annotated", f"{base_name}_viz.jpg"), annotated_frame)

                            frame_stats["labeled"] += 1
                            print(f"[AUTO] Frame {frame_idx_real}/{total_frames} -> ID {dataset_id:06d} ({len(yolo_lines)} Polygons).")
                            dataset_id += 1
                        else:
                            # Masks existed but every polygon died at the
                            # solidity/area gates.
                            _sink_skip(frame, base_name, frame_idx_real, "polygon_gates")
                    else:
                        # DINO detected boxes but conf/area/min_y/max_y + NMS
                        # rejected them all.
                        _sink_skip(frame, base_name, frame_idx_real, "class_gates")
                else:
                    _sink_skip(frame, base_name, frame_idx_real, "no_objects")
            else:
                frame_stats["ambiguity"] += 1
                amb_path = os.path.join(self.amb_dir, f"{base_name}_frame{frame_idx_real:06d}_ambiguous.jpg")
                cv2.imwrite(amb_path, frame)
                print(f"[SKIP] Frame {frame_idx_real}/{total_frames} - Similarity Bypass. Guardado en {amb_path}")
            frame_idx_real += 1

        if not is_folder: cap.release()
        print(f"[BRIDGE] Occlusion-split instances merged: {bridge_stats['bridged']} | "
              f"fell back to largest part: {bridge_stats['fallback']}")
        processed = sum(frame_stats.values())
        print(f"[FRAMES] processed={processed} | labeled={frame_stats['labeled']} | "
              f"ambiguity={frame_stats['ambiguity']} | no_objects={frame_stats['no_objects']} | "
              f"class_gates={frame_stats['class_gates']} | polygon_gates={frame_stats['polygon_gates']} | "
              f"unreadable={frame_stats['unreadable']}")
        if is_folder and processed != total_frames:
            print(f"[FRAMES] WARNING: {total_frames - processed} frame(s) unaccounted for "
                  f"({total_frames} in, {processed} sunk) — this should never happen, investigate.")
        print("="*60 + "\n🏁 SEGMENTATION DATASET DONE.\n" + "="*60)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        input_path = os.path.abspath(sys.argv[1])
    else:
        input_path = os.getenv("VIDEO_INPUT_PATH", "/app/workspace/input_video/video.mp4")
    
    if not os.path.exists(input_path):
        print(f"❌ CRUCIAL ERROR: The file or folder does not exist: {input_path}")
        sys.exit(1)

    print(f"🎬 PROCESSING INPUT: {input_path}")
    
    FrameworkOrchestrator(
        input_path, 
        "output/temp_frames", 
        "output/dataset_final"
    ).start_pipeline()
