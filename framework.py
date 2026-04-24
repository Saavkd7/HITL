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
MODULE_PATH = "/mnt/mainvolume/Backup/PROJECTS/Grounded-SAM-2"
if os.path.exists(MODULE_PATH) and MODULE_PATH not in sys.path: sys.path.append(MODULE_PATH)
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

PALETA_COLORES = [(0, 255, 0), (0, 165, 255), (255, 0, 255), (255, 255, 0), (0, 0, 255), (255, 100, 100)]

# ==========================================
# 3. THE CALIBRATOR (Swin Embeddings + SAM 2 UI)
# ==========================================
class ZeroLatencyCalibrator:
    def __init__(self, engine, config):
        self.engine, self.config, self.cache = engine, config, []

    def _extraer_frames_kmeans(self, video_path, k):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened(): return [np.zeros((720, 1280, 3), dtype=np.uint8)] * k
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        muestras_deseadas = min(500, total_frames)
        stride = max(int(fps), total_frames // muestras_deseadas) 
        
        print(f"Sampling video every {stride} frames (SWIN SEMANTIC EXTRACTION)...")
        valid_frames, features = [], []
        
        for idx in range(0, total_frames, stride):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret: continue
            
            valid_frames.append(frame)
            swin_vector = self.engine.extraer_embedding_semantico(frame)
            features.append(swin_vector)
            
            if len(valid_frames) % 50 == 0:
                print(f"   [VRAM SECURE] Extracted {len(valid_frames)} semantic anchors...")
            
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
        print(f"📐 [TOPOLOGY] K-Means generated {len(seleccion_final_imgs)} SEMANTIC samples.")
        return seleccion_final_imgs

    def ejecutar(self, video_path, k=5):
        frames = self._extraer_frames_kmeans(video_path, k=k)
        
        if not frames: raise RuntimeError(f"Critical Failure: Video '{video_path}' yielded no valid frames.")
            
        print(f"\n🔬 [LAB] Caching DINO bounding boxes for {len(frames)} frames...")
        for f in frames:
            b_norm, scores, c_ids = self.engine.extraer_cajas_crudas_de_imagen(f, self.config.class_config)
            h, w = f.shape[:2]
            b_abs = [[int((xc-bw/2)*w), int((yc-bh/2)*h), int(bw*w), int(bh*h)] for xc, yc, bw, bh in b_norm] if len(b_norm) > 0 else []
            self.cache.append({"frame": f, "boxes_abs": np.array(b_abs), "scores": scores, "class_ids": c_ids})
            
        limite_real = len(self.cache)
        if limite_real == 0: raise RuntimeError("CRITICAL FAILURE: Cache is empty.")
            
        lista_clases = list(self.config.class_config.keys())
        if not lista_clases: raise ValueError("Critical Failure: class_config is empty.")
        
        frame_idx, active_cls_index = 0, 0
        
        while True:
            data = self.cache[frame_idx]
            active_cls_id = lista_clases[active_cls_index]
            img = data["frame"].copy()
            h, w = img.shape[:2]
            
            # ACOPIO DE CAJAS PARA SAM 2
            cajas_sobrevivientes = []
            colores_sobrevivientes = []
            nombres_sobrevivientes = []
            total_detectados = 0
            
            for cls_id in lista_clases:
                cfg = self.config.class_config[cls_id]
                areas = (data["boxes_abs"][:, 2] * data["boxes_abs"][:, 3]) / (w * h) if len(data["boxes_abs"]) > 0 else np.array([])
                y_cents = (data["boxes_abs"][:, 1] + (data["boxes_abs"][:, 3] / 2)) / h if len(data["boxes_abs"]) > 0 else np.array([])
                
                mask = (data["class_ids"] == cls_id) & (data["scores"] >= cfg["conf"]) & (areas <= cfg["max_area"]) & (y_cents >= cfg["min_y"]) & (y_cents <= cfg["max_y"])
                c_boxes, c_scores = data["boxes_abs"][mask], data["scores"][mask]
                indices = cv2.dnn.NMSBoxes(bboxes=c_boxes.tolist(), scores=c_scores.tolist(), score_threshold=cfg["conf"], nms_threshold=cfg["nms"])
                
                if len(indices) > 0:
                    for bx, by, bw_b, bh_b in c_boxes[indices.flatten()]:
                        # Formato SAM 2: xyxy
                        cajas_sobrevivientes.append([bx, by, bx + bw_b, by + bh_b])
                        colores_sobrevivientes.append(PALETA_COLORES[cls_id % len(PALETA_COLORES)])
                        # Resaltar la clase que estamos editando actualmente
                        prefix = ">> " if cls_id == active_cls_id else ""
                        nombres_sobrevivientes.append(f"{prefix}{cfg['names'][0]}")
                    total_detectados += len(indices)

            # RENDERIZADO FLUIDODINÁMICO CON SAM 2
            if cajas_sobrevivientes:
                mascaras = self.engine.extraer_mascaras_sam2(data["frame"], cajas_sobrevivientes)
                overlay = img.copy()
                
                for i, mascara in enumerate(mascaras):
                    color = colores_sobrevivientes[i]
                    nombre = nombres_sobrevivientes[i]
                    x1, y1, x2, y2 = cajas_sobrevivientes[i]
                    
                    #m = mascara[0].astype(bool)
                    #overlay[m] = color # Teñido
                    m = mascara[0] if mascara.ndim == 3 else mascara
                    # 🛡️ COERCIÓN ESTRICTA: Forzamos la matriz a Booleano Puro para pintar
                    m = m.astype(bool)
                    overlay[m] = color # Teñido
                    
                    # Contornos
                    contornos, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(img, contornos, -1, color, 2)
                    
                    # Cajas guía (finas)
                    cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 1)
                    cv2.putText(img, nombre, (int(x1), int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                # Fusión alfa
                img = cv2.addWeighted(overlay, 0.4, img, 0.6, 0)
            
            # PANTALLA INDEPENDIENTE DE CONTROLES
            panel = np.zeros((250, 600, 3), dtype=np.uint8)
            cfg = self.config.class_config[active_cls_id]
            cv2.putText(panel, f"Frame: {frame_idx+1}/{limite_real} (Norm+Out) | Dets: {total_detectados}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(panel, f"FOCUS: [{cfg['names'][0].upper()}] (TAB=Change)", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, PALETA_COLORES[active_cls_id % len(PALETA_COLORES)], 2)
            cv2.putText(panel, f"  [W/S] CONF: {cfg['conf']:.2f} | [E/D] NMS: {cfg['nms']:.2f}", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.putText(panel, f"  [R/F] MAX AREA: {cfg['max_area']:.2f}", (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.putText(panel, f"  [T/G] MIN Y (Sky):   {cfg['min_y']:.2f}", (10, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.putText(panel, f"  [Y/H] MAX Y (Floor): {cfg['max_y']:.2f}", (10, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            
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
            elif k == 13 or k == 27 or k in [ord('q'), ord('Q')]: break
            
        cv2.destroyAllWindows()
        return self.config

# ==========================================
# 4. THE GUARDIAN (Active Labeler - Updated)
# ==========================================
class ActiveLabeler:
    def __init__(self, profile_json_path, engine, confidence_threshold=0.85):
        self.engine = engine
        self.threshold = confidence_threshold
        with open(profile_json_path, 'r') as f:
            data = json.load(f)
        self.centroids = np.array(data.get("centroids", []))
        self.class_config = data.get("class_config", {})

    def evaluar_frame(self, frame) -> bool:
        if len(self.centroids) == 0: return True 
        frame_features = self.engine.extraer_embedding_semantico(frame)
        distances = np.linalg.norm(self.centroids - frame_features, axis=1)
        best_dist = np.min(distances)
        if best_dist > self.threshold: return False 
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
        print("="*60 + "\n🚀 STARTING HITL FRAMEWORK (INSTANCE SEGMENTATION)\n" + "="*60)
        
        json_path = "perfil_optimo.json"
        cap_temp = cv2.VideoCapture(self.vp)
        if not cap_temp.isOpened(): sys.exit(f"❌ Fatal Error: Cannot read video {self.vp}")
        fps = cap_temp.get(cv2.CAP_PROP_FPS)
        minutos = (cap_temp.get(cv2.CAP_PROP_FRAME_COUNT) / fps) / 60 if fps > 0 else 1
        cap_temp.release()
        
        k_dinamico = max(5, min(15, int(minutos * 2)))
        print(f"📐 [TOPOLOGY] Video length: {minutos:.1f} min. Seeking {k_dinamico} clusters.")

        config_final = ConfigPerfil.load_or_default(json_path, self.vp)
        
        if config_final.centroids:
            print("⏩ [BYPASS] Profile loaded. Semantic DNA validated.")
            self.base_config = config_final
        else:
            config_final = ZeroLatencyCalibrator(self.dino, self.base_config).ejecutar(self.vp, k=k_dinamico)
            config_final.save(json_path)
            self.base_config = config_final
        
        print(f"✅ [PHASE 1 COMPLETE] Consolidated {len(config_final.centroids)} semantic vectors.")
        print("\n🧠 STARTING PHASE 2: INSTANCE SEGMENTATION FACTORY...")
        
        labeler = ActiveLabeler(json_path, self.dino, confidence_threshold=0.85)
        
        os.makedirs(os.path.join(self.dd, "labels"), exist_ok=True)
        os.makedirs(os.path.join(self.fd, "revision_humana"), exist_ok=True)
        os.makedirs(os.path.join(self.dd, "annotated"), exist_ok=True)

        cap = cv2.VideoCapture(self.vp)
        stride = max(1, int(cap.get(cv2.CAP_PROP_FPS) * 0.5)) 
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        frame_idx_real, dataset_id = 0, 0     
        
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
                overlay = frame.copy()

                if len(b_norm) > 0:
                    h, w = frame.shape[:2]
                    b_abs = np.array([[int((xc-bw/2)*w), int((yc-bh/2)*h), int(bw*w), int(bh*h)] for xc, yc, bw, bh in b_norm])
                    
                    cajas_batch = []
                    clases_batch = []
                    
                    # 1. Aplicar la Jaula Física (Filtros del perfil JSON)
                    for cls_id_target, cfg in config_final.class_config.items():
                        areas = (b_norm[:, 2] * b_norm[:, 3]) 
                        y_cents = b_norm[:, 1]                
                        
                        mask = (c_ids == int(cls_id_target)) & (scores >= cfg["conf"]) & (areas <= cfg["max_area"]) & (y_cents >= cfg["min_y"]) & (y_cents <= cfg["max_y"])
                        c_boxes_abs, c_scores = b_abs[mask], scores[mask] 
                        
                        indices = cv2.dnn.NMSBoxes(bboxes=c_boxes_abs.tolist(), scores=c_scores.tolist(), score_threshold=cfg["conf"], nms_threshold=cfg["nms"])
                        
                        if len(indices) > 0:
                            for idx in indices.flatten():
                                bx, by, bw_b, bh_b = c_boxes_abs[idx]
                                cajas_batch.append([bx, by, bx + bw_b, by + bh_b])
                                clases_batch.append(int(cls_id_target))

                    # 2. Generación y Exportación de Polígonos SAM 2
                    if cajas_batch:
                        mascaras = self.dino.extraer_mascaras_sam2(frame, cajas_batch)
                        
                        for i, mascara in enumerate(mascaras):
                            cls_target = clases_batch[i]
                            m = mascara[0]
                            color = PALETA_COLORES[cls_target % len(PALETA_COLORES)]
                            
                            overlay[m] = color
                            contornos, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                            
                            # Exportador YOLO-Seg: Filtrar el polígono de mayor área
                            if contornos:
                                cnt_mayor = max(contornos, key=cv2.contourArea)
                                area_real = cv2.contourArea(cnt_mayor)
                                
                                # 🛡️ EL ESCUDO MORFOLÓGICO (Matemática Pura)
                                # Calculamos la Envoltura Convexa y su área
                                hull = cv2.convexHull(cnt_mayor)
                                hull_area = cv2.contourArea(hull)
                                
                                # Calcular Solidez (Protección contra división por cero)
                                solidez = (area_real / hull_area) if hull_area > 0 else 1.0
                                
                                # Leer el límite de solidez. Si la clase no lo tiene (ej. Autos), usar 1.0 (permite todo)
                                cfg_clase = config_final.class_config[cls_target]
                                limite_solidez = cfg_clase.get("max_solidity", 1.0)
                                
                                # EL VEREDICTO: Si es demasiado "recto/geométrico", es calle. Lo aniquilamos.
                                if solidez > limite_solidez:
                                    # print(f"  [X] Falso positivo destruido (Solidez: {solidez:.2f} > {limite_solidez})")
                                    continue # Salta este polígono y NO lo guarda en YOLO
                                
                                # Si sobrevivió al filtro, procedemos a guardar en YOLO
                                # Normalización [0, 1] de vértices para YOLO
                                cnt_flat = cnt_mayor.flatten().astype(float)
                                cnt_flat[0::2] /= w # Todas las X
                                cnt_flat[1::2] /= h # Todas las Y
                                
                                coords_str = " ".join([f"{val:.6f}" for val in cnt_flat])
                                yolo_lines.append(f"{cls_target} {coords_str}")
                                
                                # Anotar visualmente
                                cv2.drawContours(annotated_frame, [cnt_mayor], -1, color, 2)
                                
                        annotated_frame = cv2.addWeighted(overlay, 0.4, annotated_frame, 0.6, 0)

                if yolo_lines:
                    with open(os.path.join(self.dd, "labels", f"frame_{dataset_id:06d}.txt"), "w") as f_txt:
                        f_txt.write("\n".join(yolo_lines))
                    cv2.imwrite(os.path.join(self.dd, f"frame_{dataset_id:06d}.jpg"), frame)
                    cv2.imwrite(os.path.join(self.dd, "annotated", f"frame_{dataset_id:06d}_viz.jpg"), annotated_frame)
                    print(f"[AUTO] Frame {frame_idx_real}/{total_frames} -> ID {dataset_id:06d} ({len(yolo_lines)} Polygons).")                    
                    dataset_id += 1 
                else:
                    print(f"[SKIP] Frame {frame_idx_real}/{total_frames} - No valid objects.")            
            else:
                cv2.imwrite(os.path.join(self.fd, "revision_humana", f"ambiguo_{frame_idx_real:06d}.jpg"), frame)
                print(f"[ALERT] Frame {frame_idx_real}/{total_frames} ambiguous. Diverted.")                
            frame_idx_real += 1

        cap.release()
        print("="*60 + "\n🏁 PHASE 2 COMPLETE. Pure Polygon Dataset generated.\n" + "="*60)

if __name__ == "__main__":
    FrameworkOrchestrator("29.mp4", "temp_frames", "dataset_final").start_pipeline()
