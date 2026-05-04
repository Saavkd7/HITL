import os
import cv2
import json
import numpy as np
from dataclasses import dataclass, field
import sys
import torch 
from pathlib import Path

## ==========================================
# 1. BACKEND CONFIGURATION (Grounded-SAM-2)
# ==========================================
# Definimos la ruta exacta donde me dijiste que está el archivo
BACKEND_FOLDER = "/home/kevin/Documents/Grounded-SAM-2"

if os.path.exists(BACKEND_FOLDER):
    if BACKEND_FOLDER not in sys.path:
        sys.path.append(BACKEND_FOLDER)
    print(f"✅ Dirección encontrada: {BACKEND_FOLDER}")
else:
    sys.exit(f"❌ ERROR: La carpeta {BACKEND_FOLDER} no existe. Verifica el nombre.")

try: 
    import new as backend_dino
    print("🚀 Backend 'new.py' cargado exitosamente desde Grounded-SAM-2")
except ImportError as e: 
    print(f"❌ ERROR: No se pudo importar 'new'. ¿El archivo se llama exactamente 'new.py'?")
    print(f"Detalle del error: {e}")
    sys.exit()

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
# 2.5 THE GUARDIAN OF PHYSICS (Nuevo Módulo)
# ==========================================
class GeometriaEspacial:

    @staticmethod
    def aplicar_escudo_anti_conductores(cajas_por_clase):
        """
        Filtro de Oclusión 2D Avanzado.
        Protege a los peatones que caminan FRENTE a los coches usando el eje Y (pies).
        """
        if 0 not in cajas_por_clase or 1 not in cajas_por_clase:
            return cajas_por_clase

        personas_validas = []
        for p_box in cajas_por_clase[0]:
            px1, py1, px2, py2 = p_box
            area_p = (px2 - px1) * (py2 - py1)
            p_pies_y = py2  # Coordenada inferior de la persona (sus pies)
            adentro = False
            
            for c_box in cajas_por_clase[1]:
                cx1, cy1, cx2, cy2 = c_box
                
                ix1, iy1 = max(px1, cx1), max(py1, cy1)
                ix2, iy2 = min(px2, cx2), min(py2, cy2)
                
                if ix1 < ix2 and iy1 < iy2:
                    area_interseccion = (ix2 - ix1) * (iy2 - iy1)
                    
                    # 1. ¿Está ocupando el mismo espacio 2D? (> 60%)
                    if area_interseccion / area_p > 0.60:
                        # 2. LEY DE PROFUNDIDAD: Si los pies de la persona están "más arriba" 
                        # o igual que el borde inferior del coche, está DENTRO o DETRÁS.
                        if p_pies_y <= cy2:
                            adentro = True
                            break 
            
            if not adentro:
                personas_validas.append(p_box)
                
        cajas_por_clase[0] = personas_validas
        return cajas_por_clase


    @staticmethod
    def forjar_prompt_hibrido(cajas, shrink_factor=0.06):
        """
        Aplica Contracción de Cajas y Anclaje de Gravedad Sesgado.
        Devuelve cajas encogidas y puntos anclados al torso (30% Y).
        """
        cajas_contraidas = []
        puntos = []
        etiquetas = []
        
        for x1, y1, x2, y2 in cajas:
            w = x2 - x1
            h = y2 - y1
            
            # 1. Contracción simétrica (6% por defecto)
            nx1 = x1 + (w * shrink_factor)
            ny1 = y1 + (h * shrink_factor)
            nx2 = x2 - (w * shrink_factor)
            ny2 = y2 - (h * shrink_factor)
            cajas_contraidas.append([nx1, ny1, nx2, ny2])
            
            # 2. Anclaje de Gravedad (Torso: Centro en X, 30% desde arriba en Y)
            cx = x1 + (w / 2.0)
            cy = y1 + (h * 0.30) 
            
            # Formato estricto para batching de SAM 2: (N, 1, 2) y (N, 1)
            puntos.append([[cx, cy]])
            etiquetas.append([1]) # 1 = Etiqueta de Foreground Positivo
            
        return cajas_contraidas, puntos, etiquetas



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
            
            # ACOPIO DE CAJAS POR CLASE (Para poder aplicar el filtro físico)
            diccionario_cajas_crudas = {}
            colores_crudos = {}
            nombres_crudos = {}
            total_detectados = 0
            
            for cls_id in lista_clases:
                cfg = self.config.class_config[cls_id]
                areas = (data["boxes_abs"][:, 2] * data["boxes_abs"][:, 3]) / (w * h) if len(data["boxes_abs"]) > 0 else np.array([])
                y_cents = (data["boxes_abs"][:, 1] + (data["boxes_abs"][:, 3] / 2)) / h if len(data["boxes_abs"]) > 0 else np.array([])
                
                mask = (data["class_ids"] == cls_id) & (data["scores"] >= cfg["conf"]) & (areas <= cfg["max_area"]) & (y_cents >= cfg["min_y"]) & (y_cents <= cfg["max_y"])
                c_boxes, c_scores = data["boxes_abs"][mask], data["scores"][mask]
                indices = cv2.dnn.NMSBoxes(bboxes=c_boxes.tolist(), scores=c_scores.tolist(), score_threshold=cfg["conf"], nms_threshold=cfg["nms"])
                
                diccionario_cajas_crudas[cls_id] = []
                if len(indices) > 0:
                    for bx, by, bw_b, bh_b in c_boxes[indices.flatten()]:
                        diccionario_cajas_crudas[cls_id].append([bx, by, bx + bw_b, by + bh_b])
                        total_detectados += 1
            
            # 🛡️ APLICAMOS LA GEOMETRÍA ESPACIAL EN LA UI (El paso que faltaba)
            diccionario_cajas_filtradas = GeometriaEspacial.aplicar_escudo_anti_conductores(diccionario_cajas_crudas)
            
            # Aplanamos de nuevo para SAM 2
            cajas_sobrevivientes = []
            colores_sobrevivientes = []
            nombres_sobrevivientes = []
            
            for cls_id, cajas in diccionario_cajas_filtradas.items():
                for caja in cajas:
                    cajas_sobrevivientes.append(caja)
                    colores_sobrevivientes.append(PALETA_COLORES[cls_id % len(PALETA_COLORES)])
                    prefix = ">> " if cls_id == active_cls_id else ""
                    nombres_sobrevivientes.append(f"{prefix}{self.config.class_config[cls_id]['names'][0]}")

            # RENDERIZADO FLUIDODINÁMICO CON SAM 2
            if cajas_sobrevivientes: 
                # 🛡️ MUTACIÓN HÍBRIDA
                cajas_mutadas, pt_coords, pt_labels = GeometriaEspacial.forjar_prompt_hibrido(cajas_sobrevivientes, shrink_factor=0.06)
                
                # Ejecutamos el motor con el Prompt Híbrido
                mascaras = self.engine.extraer_mascaras_sam2(
                    data["frame"], 
                    cajas_mutadas, 
                    puntos_hibridos=pt_coords, 
                    etiquetas_puntos=pt_labels
                )
                
                # 🛡️ LA PIEZA FALTANTE: Inicializar el lienzo de Alpha Blending
                overlay = img.copy() 
                
                for i, mascara in enumerate(mascaras):
                    cls_id_actual = list(self.config.class_config.keys())[active_cls_index]
                    cfg_clase = self.config.class_config[cls_id_actual]
                    limite_solidez = cfg_clase.get("max_solidity", 1.0)
                    
                    color = colores_sobrevivientes[i]
                    nombre = nombres_sobrevivientes[i]
                    x1, y1, x2, y2 = cajas_sobrevivientes[i]
                    
                    m = mascara[0] if mascara.ndim == 3 else mascara
                    m_uint8 = m.astype(np.uint8)
                    
                    # 🛡️ CÁLCULO DE SOLIDEZ EN TIEMPO REAL
                    contornos, _ = cv2.findContours(m_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if contornos:
                        cnt_mayor = max(contornos, key=cv2.contourArea)
                        area_real = cv2.contourArea(cnt_mayor)
                        hull = cv2.convexHull(cnt_mayor)
                        hull_area = cv2.contourArea(hull)
                        
                        solidez_live = (area_real / hull_area) if hull_area > 0 else 1.0
                        
                        if solidez_live > limite_solidez:
                            continue 
                            
                        # El puntero ahora encuentra el buffer 'overlay' correctamente inicializado
                        m_bool = m.astype(bool)
                        overlay[m_bool] = color
                        cv2.drawContours(img, [cnt_mayor], -1, color, 2)
                        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 1)
                        cv2.putText(img, f"{nombre} (Sol: {solidez_live:.2f})", (int(x1), int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                # Fusión alfa
                img = cv2.addWeighted(overlay, 0.4, img, 0.6, 0)
            
            # PANTALLA INDEPENDIENTE DE CONTROLES
            # Aumentamos un poco el tamaño del panel para que quepa el nuevo texto
            panel = np.zeros((280, 600, 3), dtype=np.uint8)
            cfg = self.config.class_config[active_cls_id]
            
            # Formateo seguro: si la clase no tiene solidez (como los autos), mostramos N/A
            solidez_str = f"{cfg.get('max_solidity', 1.0):.2f}" if "max_solidity" in cfg else "N/A (No aplica)"
            
            cv2.putText(panel, f"Frame: {frame_idx+1}/{limite_real} (Norm+Out) | Dets: {total_detectados}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(panel, f"FOCUS: [{cfg['names'][0].upper()}] (TAB=Change)", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, PALETA_COLORES[active_cls_id % len(PALETA_COLORES)], 2)
            cv2.putText(panel, f"  [W/S] CONF: {cfg['conf']:.2f} | [E/D] NMS: {cfg['nms']:.2f}", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.putText(panel, f"  [R/F] MAX AREA: {cfg['max_area']:.2f}", (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.putText(panel, f"  [T/G] MIN Y (Sky):   {cfg['min_y']:.2f}", (10, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.putText(panel, f"  [Y/H] MAX Y (Floor): {cfg['max_y']:.2f}", (10, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.putText(panel, f"  [U/J] MAX SOLIDEZ: {solidez_str}", (10, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 200, 255), 2) # Nuevo Parámetro en azul
            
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
            # --- NUEVAS TECLAS PARA SOLIDEZ ---
            elif k == ord('u'): 
                if "max_solidity" in cfg: cfg["max_solidity"] = min(1.00, cfg["max_solidity"] + 0.02)
            elif k == ord('j'): 
                if "max_solidity" in cfg: cfg["max_solidity"] = max(0.01, cfg["max_solidity"] - 0.02)
            # ----------------------------------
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
                    
                    cajas_por_clase = {} 
                    
                    for cls_id_target, cfg in config_final.class_config.items():
                        cls_id_int = int(cls_id_target)
                        areas = (b_norm[:, 2] * b_norm[:, 3]) 
                        y_cents = b_norm[:, 1]                
                        
                        mask = (c_ids == cls_id_int) & (scores >= cfg["conf"]) & (areas <= cfg["max_area"]) & (y_cents >= cfg["min_y"]) & (y_cents <= cfg["max_y"])
                        c_boxes_abs, c_scores = b_abs[mask], scores[mask] 
                        
                        indices = cv2.dnn.NMSBoxes(bboxes=c_boxes_abs.tolist(), scores=c_scores.tolist(), score_threshold=cfg["conf"], nms_threshold=cfg["nms"])
                        
                        cajas_por_clase[cls_id_int] = []
                        if len(indices) > 0:
                            for idx in indices.flatten():
                                bx, by, bw_b, bh_b = c_boxes_abs[idx]
                                cajas_por_clase[cls_id_int].append([bx, by, bx + bw_b, by + bh_b])

                    # 🛡️ INVOCAMOS EL ESCUDO UNIFICADO
                    cajas_por_clase = GeometriaEspacial.aplicar_escudo_anti_conductores(cajas_por_clase)

                    cajas_batch = []
                    clases_batch = []
                    for cls_id_int, cajas in cajas_por_clase.items():
                        for caja in cajas:
                            cajas_batch.append(caja)
                            clases_batch.append(cls_id_int)

                    # 2. Generación y Exportación de Polígonos SAM 2
                    if cajas_batch:
                        # 🛡️ LA CURA APLICADA EN PRODUCCIÓN (Simetría de Pipeline)
                        cajas_mutadas, pt_coords, pt_labels = GeometriaEspacial.forjar_prompt_hibrido(cajas_batch, shrink_factor=0.06)
                        
                        mascaras = self.dino.extraer_mascaras_sam2(
                            frame, 
                            cajas_mutadas,
                            puntos_hibridos=pt_coords,
                            etiquetas_puntos=pt_labels
                        )
                        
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
