import os
import cv2
import json
import numpy as np
from dataclasses import dataclass, field
import sys
import torch 
from pathlib import Path

# ==========================================
# 1. BACKEND CONFIGURATION (Grounded-SAM-2)
# ==========================================
try: import new as backend_dino
except ImportError: sys.exit("❌ ERROR: 'new.py' not found. Please verify your backend path.")

# ==========================================
# 2. DATA STRUCTURE (Project DNA)
# ==========================================
@dataclass
class ConfigPerfil:
    video_path: str
    class_config: dict = field(default_factory=lambda: backend_dino.DEFAULT_CLASS_CONFIG.copy())
    centroids: list = field(default_factory=list) 

    def __post_init__(self):
        if not self.video_path or not isinstance(self.video_path, str):
            raise ValueError("Profile MUST have a valid video path string.")
        if not isinstance(self.centroids, list):
            raise TypeError(f"Centroids must be a list, received: {type(self.centroids)}")
        if self.class_config:
            self.class_config = {int(k): v for k, v in self.class_config.items()}
        
    @classmethod
    def load_or_default(cls, filepath, video_path):
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
                if not isinstance(data, dict):
                    raise TypeError("Loaded JSON is not valid.")
                return cls(**data)
        except (FileNotFoundError, json.JSONDecodeError, TypeError) as e:
            print(f"⚠️ [PROFILE] Error/Not Found ({e}). Starting with 'Blank Slate'.")
            return cls(video_path=video_path, class_config=backend_dino.DEFAULT_CLASS_CONFIG.copy())
    
    def save(self, filepath="perfil_optimo.json"):
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f: 
            json.dump({
                "video_path": self.video_path, 
                "class_config": self.class_config,
                "centroids": self.centroids 
            }, f, indent=4)

# UI Color Palette
PALETA_COLORES = [(0, 255, 0), (0, 165, 255), (255, 0, 255), (255, 255, 0), (0, 0, 255)]

# ==========================================
# 3. THE CALIBRATOR (K-Means + Outliers Magic)
# ==========================================
class ZeroLatencyCalibrator:
    def __init__(self, engine, config):
        self.engine, self.config, self.cache = engine, config, []

    def _extraer_frames_kmeans(self, video_path, k):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened(): return [np.zeros((720, 1280, 3), dtype=np.uint8)] * k
        
        stride = max(1, int(cap.get(cv2.CAP_PROP_FPS))) 
        print(f"Sampling video every {stride} frames...")
        valid_frames, features = [], []
        
        for idx in range(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), stride):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret: continue
            valid_frames.append(frame)
            hist = cv2.calcHist([cv2.cvtColor(cv2.resize(frame, (128, 128)), cv2.COLOR_BGR2HSV)], [0, 1], None, [16, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
            features.append(hist.flatten())
        cap.release()
        
        num_validos = len(valid_frames)
        if num_validos == 0:
            raise ValueError(f"Could not extract any valid frames from {video_path}")
        
        if num_validos <= k * 2:
            self.config.centroids = [f.tolist() for f in features] 
            return valid_frames

        features_np = np.float32(features)
        _, labels, centers = cv2.kmeans(features_np, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2), 10, cv2.KMEANS_PP_CENTERS)
        
        seleccion_final_imgs = []
        referencias_espaciales = [] 

        labels_flat = labels.flatten()
        
        for i in range(k):
            indices_cluster = np.where(labels_flat == i)[0]
            if len(indices_cluster) > 0:
                puntos_cluster = features_np[indices_cluster]
                distancias = np.linalg.norm(puntos_cluster - centers[i], axis=1)
                
                idx_centro = indices_cluster[np.argmin(distancias)]
                seleccion_final_imgs.append(valid_frames[idx_centro])
                referencias_espaciales.append(features[idx_centro].tolist()) 
                
                idx_lejos = indices_cluster[np.argmax(distancias)]
                if idx_lejos != idx_centro:
                    seleccion_final_imgs.append(valid_frames[idx_lejos])
                    referencias_espaciales.append(features[idx_lejos].tolist()) 

        self.config.centroids = referencias_espaciales 
        print(f"📐 [TOPOLOGY] K-Means generated {len(seleccion_final_imgs)} representative samples (Centroids + Outliers).")
        return seleccion_final_imgs

    def ejecutar(self, video_path, k=5):
        frames = self._extraer_frames_kmeans(video_path, k=k)
        
        if not frames:
            raise RuntimeError(f"Critical Failure: Video '{video_path}' yielded no valid frames.")
            
        print(f"\n🔬 [LAB] Caching tensors for {len(frames)} frames...")
        for f in frames:
            b_norm, scores, c_ids = self.engine.extraer_cajas_crudas_de_imagen(f, self.config.class_config)
            h, w = f.shape[:2]
            b_abs = [[int((xc-bw/2)*w), int((yc-bh/2)*h), int(bw*w), int(bh*h)] for xc, yc, bw, bh in b_norm] if len(b_norm) > 0 else []
            self.cache.append({"frame": f, "boxes_abs": np.array(b_abs), "scores": scores, "class_ids": c_ids})
            
        limite_real = len(self.cache)
        if limite_real == 0:
            raise RuntimeError("CRITICAL FAILURE: Cache is empty.")
            
        lista_clases = list(self.config.class_config.keys())
        if not lista_clases:
            raise ValueError("Critical Failure: class_config is empty. No classes to detect.")
        
        frame_idx, active_cls_index = 0, 0
        
        while True:
            data, active_cls_id, total_detectados = self.cache[frame_idx], lista_clases[active_cls_index], 0
            img = data["frame"].copy()
            h, w = img.shape[:2]
            
            for cls_id in lista_clases:
                cfg = self.config.class_config[cls_id]
                areas = (data["boxes_abs"][:, 2] * data["boxes_abs"][:, 3]) / (w * h) if len(data["boxes_abs"]) > 0 else np.array([])
                y_cents = (data["boxes_abs"][:, 1] + (data["boxes_abs"][:, 3] / 2)) / h if len(data["boxes_abs"]) > 0 else np.array([])
                
                mask = (data["class_ids"] == cls_id) & (data["scores"] >= cfg["conf"]) & (areas <= cfg["max_area"]) & (y_cents >= cfg["min_y"]) & (y_cents <= cfg["max_y"])
                c_boxes, c_scores = data["boxes_abs"][mask], data["scores"][mask]
                indices = cv2.dnn.NMSBoxes(bboxes=c_boxes.tolist(), scores=c_scores.tolist(), score_threshold=cfg["conf"], nms_threshold=cfg["nms"])
                
                if len(indices) > 0:
                    for bx, by, bw_b, bh_b in c_boxes[indices.flatten()]:
                        cv2.rectangle(img, (bx, by), (bx + bw_b, by + bh_b), PALETA_COLORES[cls_id % len(PALETA_COLORES)], 3 if cls_id == active_cls_id else 1)
                        cv2.putText(img, cfg["names"][0], (bx, by - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, PALETA_COLORES[cls_id % len(PALETA_COLORES)], 1)
                    total_detectados += len(indices)
            
            # --- SEPARACIÓN DE PANTALLAS ---
            # Creamos una imagen independiente para actuar como Consola de Comandos
            panel = np.zeros((250, 600, 3), dtype=np.uint8)
            cfg = self.config.class_config[active_cls_id]
            cv2.putText(panel, f"Frame: {frame_idx+1}/{limite_real} (Norm+Out) | Dets: {total_detectados}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(panel, f"FOCUS: [{cfg['names'][0].upper()}] (TAB=Change)", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, PALETA_COLORES[active_cls_id % len(PALETA_COLORES)], 2)
            cv2.putText(panel, f"  [W/S] CONF: {cfg['conf']:.2f} | [E/D] NMS: {cfg['nms']:.2f}", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.putText(panel, f"  [R/F] MAX AREA: {cfg['max_area']:.2f}", (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.putText(panel, f"  [T/G] MIN Y (Sky):   {cfg['min_y']:.2f}", (10, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.putText(panel, f"  [Y/H] MAX Y (Floor): {cfg['max_y']:.2f}", (10, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            
            # Mostramos el lienzo de visión limpio y el panel de telemetría en dos ventanas flotantes.
            cv2.imshow("Omnipotent Physics Calibrator - VISOR", cv2.resize(img, (1280, 720)))
            cv2.imshow("Omnipotent Physics Calibrator - CONTROLES", panel)
            
            k = cv2.waitKey(0) & 0xFF
            
            if k == 9: active_cls_index = (active_cls_index + 1) % len(lista_clases)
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
            elif k in [83, ord('l')]: frame_idx = (frame_idx + 1) % limite_real
            elif k in [81, ord('j')]: frame_idx = (frame_idx - 1) % limite_real
            elif k == 13: break
            elif k in [ord('q'), ord('Q')]: break
        cv2.destroyAllWindows()
        return self.config

# ==========================================
# 4. THE GUARDIAN (Active Labeler)
# ==========================================
class ActiveLabeler:
    def __init__(self, profile_json_path, confidence_threshold=0.85):
        self.threshold = confidence_threshold
        with open(profile_json_path, 'r') as f:
            data = json.load(f)
        self.centroids = np.array(data.get("centroids", []))
        self.class_config = data.get("class_config", {})

    def evaluar_frame(self, frame) -> bool:
        if len(self.centroids) == 0: return True 
        hist = cv2.calcHist([cv2.cvtColor(cv2.resize(frame, (128, 128)), cv2.COLOR_BGR2HSV)], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
        frame_features = hist.flatten()
        
        distances = np.linalg.norm(self.centroids - frame_features, axis=1)
        best_dist = np.min(distances)
        
        if best_dist > self.threshold:
            return False 
        return True 

# ==========================================
# 5. THE ORCHESTRATOR (The Boss)
# ==========================================
class FrameworkOrchestrator:
    def __init__(self, video_path, frames_dir, dataset_dir):
        self.vp, self.fd, self.dd = video_path, frames_dir, dataset_dir
        os.makedirs(frames_dir, exist_ok=True); os.makedirs(dataset_dir, exist_ok=True)
        self.dino = backend_dino.GroundingDINOMotor()
        self.base_config = ConfigPerfil(video_path=self.vp) 

    def start_pipeline(self):
        print("="*60 + "\n🚀 STARTING HITL FRAMEWORK (ULTIMATE + OUTLIERS)\n" + "="*60)
        
        json_path = "perfil_optimo.json"

        cap_temp = cv2.VideoCapture(self.vp)
        if not cap_temp.isOpened(): sys.exit(f"❌ Fatal Error: Cannot read video {self.vp}")
        fps = cap_temp.get(cv2.CAP_PROP_FPS)
        total_frames = cap_temp.get(cv2.CAP_PROP_FRAME_COUNT)
        minutos = (total_frames / fps) / 60 if fps > 0 else 1
        cap_temp.release()
        
        k_dinamico = max(5, min(15, int(minutos * 2)))
        print(f"📐 [TOPOLOGY] Video length: {minutos:.1f} min. Seeking {k_dinamico} clusters (Archetypes + Anomalies).")

        config_final = ConfigPerfil.load_or_default(json_path, self.vp)
        
        if config_final.centroids:
            print("⏩ [BYPASS] Profile loaded. Spatial DNA validated.")
            self.base_config = config_final
        else:
            config_final = ZeroLatencyCalibrator(self.dino, self.base_config).ejecutar(self.vp, k=k_dinamico)
            config_final.save(json_path)
            self.base_config = config_final
        
        cantidad_centroides = len(config_final.centroids)
        print(f"✅ [PHASE 1 COMPLETE] Dimensional collapse finished.")
        print(f"🧬 [STATUS] Consolidated {cantidad_centroides} topological vectors in profile.")

        print("\n🧠 STARTING PHASE 2: DYNAMIC INFERENCE...")
        labeler = ActiveLabeler(json_path, confidence_threshold=0.85)
        
        os.makedirs(os.path.join(self.dd, "labels"), exist_ok=True)
        os.makedirs(os.path.join(self.fd, "revision_humana"), exist_ok=True)
        os.makedirs(os.path.join(self.dd, "annotated"), exist_ok=True)

        cap = cv2.VideoCapture(self.vp)
        stride = max(1, int(cap.get(cv2.CAP_PROP_FPS) * 0.5)) 
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        frame_idx_real = 0 
        dataset_id = 0     
        
        while True:
            ret, frame = cap.read()
            if not ret: break
            
            if frame_idx_real % stride != 0:
                frame_idx_real += 1
                continue
            
            if labeler.evaluar_frame(frame):
                b_norm, scores, c_ids = self.dino.extraer_cajas_crudas_de_imagen(frame, config_final.class_config)

                if dataset_id % 10 == 0 and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    
                yolo_lines = []
                annotated_frame = frame.copy()

                if len(b_norm) > 0:
                    h, w = frame.shape[:2]
                    b_abs = np.array([[int((xc-bw/2)*w), int((yc-bh/2)*h), int(bw*w), int(bh*h)] for xc, yc, bw, bh in b_norm])
                    
                    for cls_id_target in config_final.class_config.keys():
                        cfg = config_final.class_config[cls_id_target]
                        areas = (b_norm[:, 2] * b_norm[:, 3]) 
                        y_cents = b_norm[:, 1]                
                        
                        mask = (c_ids == int(cls_id_target)) & (scores >= cfg["conf"]) & (areas <= cfg["max_area"]) & (y_cents >= cfg["min_y"]) & (y_cents <= cfg["max_y"])
                        c_boxes_abs, c_scores, c_boxes_norm = b_abs[mask], scores[mask], b_norm[mask] 
                        
                        indices = cv2.dnn.NMSBoxes(bboxes=c_boxes_abs.tolist(), scores=c_scores.tolist(), score_threshold=cfg["conf"], nms_threshold=cfg["nms"])
                        
                        if len(indices) > 0:
                            for idx in indices.flatten():
                                bx, by, bw, bh = c_boxes_norm[idx]
                                yolo_lines.append(f"{cls_id_target} {bx:.6f} {by:.6f} {bw:.6f} {bh:.6f}")
                                score = c_scores[idx]
                                abs_box = c_boxes_abs[idx]
                                x1, y1 = int(abs_box[0]), int(abs_box[1])
                                x2, y2 = int(abs_box[0] + abs_box[2]), int(abs_box[1] + abs_box[3])
                                color = PALETA_COLORES[int(cls_id_target) % len(PALETA_COLORES)]
                                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                                label_text = f"{cfg['names'][0]} {score:.2f}"
                                cv2.putText(annotated_frame, label_text, (x1, max(y1 - 5, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                if yolo_lines:
                    txt_path = os.path.join(self.dd, "labels", f"frame_{dataset_id:06d}.txt")
                    with open(txt_path, "w") as f_txt:
                        f_txt.write("\n".join(yolo_lines))
                    cv2.imwrite(os.path.join(self.dd, f"frame_{dataset_id:06d}.jpg"), frame)
                    cv2.imwrite(os.path.join(self.dd, "annotated", f"frame_{dataset_id:06d}_viz.jpg"), annotated_frame)
                    print(f"[AUTO] Frame {frame_idx_real}/{total_frames} -> ID {dataset_id:06d} ({len(yolo_lines)} objs).")                    
                    dataset_id += 1 
                else:
                    print(f"[SKIP] Frame {frame_idx_real}/{total_frames} did not pass Physical Cage.")            
            else:
                anomalia_path = os.path.join(self.fd, "revision_humana", f"ambiguo_{frame_idx_real:06d}.jpg")
                cv2.imwrite(anomalia_path, frame)
                print(f"[ALERT] Frame {frame_idx_real}/{total_frames} ambiguous. Diverted.")                
            frame_idx_real += 1

        cap.release()
        print("="*60 + "\n🏁 PHASE 2 COMPLETE. Pure dataset generated.\n" + "="*60)

if __name__ == "__main__":
    v = os.getenv("VIDEO_FILE", "video.mp4")
    # Apuntamos el output al volumen que acabamos de montar en el .sh
    FrameworkOrchestrator(v, "output/temp_frames", "output/dataset_final").start_pipeline()
