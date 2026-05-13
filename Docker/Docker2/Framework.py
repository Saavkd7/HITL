# ==========================================
# Framework.py (Refactorizado para Docker - Híbrido Video/Imágenes + Visual Proposer)
# ==========================================
import os
import cv2
import json
import numpy as np
from dataclasses import dataclass, field
import sys
import torch
from pathlib import Path

# ── IMPORTAR MÓDULO VISUAL ──
from water_proposer import WaterVisualProposer, WaterScoreFusion

try:
    import new as backend_dino
    print("🚀 Backend 'new.py' Load Successfully.")
except ImportError as e:
    sys.exit(f"❌ ERROR: It was not possible to load 'new'. Detail: {e}")

# ==========================================
# 2. DATA STRUCTURE
# ==========================================
@dataclass
class ConfigPerfil:
    video_path: str
    class_config: dict = field(default_factory=lambda: backend_dino.DEFAULT_CLASS_CONFIG.copy())
    centroids:    list = field(default_factory=list)

    def __post_init__(self):
        if self.class_config:
            self.class_config = {int(k): v for k, v in self.class_config.items()}

    @classmethod
    def load_or_default(cls, filepath, video_path):
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
                return cls(**data)
        except Exception:
            return cls(video_path=video_path, class_config=backend_dino.DEFAULT_CLASS_CONFIG.copy())

    def save(self, filepath="perfil_optimo.json"):
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump({
                "video_path":   self.video_path,
                "class_config": self.class_config,
                "centroids":    self.centroids
            }, f, indent=4)


PALETA_COLORES = [(0, 255, 0), (0, 165, 255), (255, 0, 255), (255, 255, 0), (0, 0, 255)]


# ── Helper: IoU entre dos cajas xyxy ─────────────────────────────
def _iou(a: list, b: list) -> float:
    """Retorna IoU en [0,1] entre dos cajas [x1,y1,x2,y2]."""
    ix1 = max(a[0], b[0]);  iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]);  iy2 = min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])
    union  = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


# ==========================================
# 3. THE CALIBRATOR (VISOR CON SAM 2)
# ==========================================
class ZeroLatencyCalibrator:
    def __init__(self, engine, config):
        self.engine, self.config, self.cache = engine, config, []

    def _extraer_frames_kmeans(self, source_path, k):
        """Sampling por cubetas de máxima energía semántica."""
        seleccion_final_imgs = []
        vectores_referencia  = []
        contador_anclas      = 0

        es_carpeta = os.path.isdir(source_path)

        if es_carpeta:
            archivos = sorted([
                os.path.join(source_path, f)
                for f in os.listdir(source_path)
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
            ])
            total_frames = len(archivos)
            if total_frames == 0:
                sys.exit(f"❌ La carpeta {source_path} no contiene imágenes válidas.")
        else:
            cap          = cv2.VideoCapture(source_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        tamanio_cubeta = max(1, total_frames // k)
        print(f"Sampling source in {k} buckets (MAX-ENERGY SELECTION)...")

        for i in range(k):
            inicio = i * tamanio_cubeta
            fin    = (i + 1) * tamanio_cubeta
            max_score, best_frame, best_vec = -1, None, None

            salto = max(1, (fin - inicio) // 5) if es_carpeta else 30

            for idx in range(inicio, fin, salto):
                if idx >= total_frames:
                    continue

                if es_carpeta:
                    frame = cv2.imread(archivos[idx])
                    if frame is None:
                        continue
                else:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ret, frame = cap.read()
                    if not ret:
                        continue

                if cv2.mean(frame)[0] < 20 or np.var(frame) < 200:
                    continue

                vec    = self.engine.extraer_embedding_semantico(frame, self.config.class_config)
                energia = np.linalg.norm(vec)

                contador_anclas += 1
                if contador_anclas % 50 == 0:
                    print(f"   [VRAM SECURE] Extracted {contador_anclas} anchors...")

                if energia > max_score:
                    max_score, best_frame, best_vec = energia, frame.copy(), vec

            if best_frame is not None:
                seleccion_final_imgs.append(best_frame)
                vectores_referencia.append(best_vec.tolist())

        if not es_carpeta:
            cap.release()

        self.config.centroids = vectores_referencia
        return seleccion_final_imgs

    def ejecutar(self, video_path, k=5):
        frames = self._extraer_frames_kmeans(video_path, k=k)
        print(f"\n🔬 Caching tensors for {len(frames)} frames...")

        for f in frames:
            b_norm, scores, c_ids = self.engine.extraer_cajas_crudas_de_imagen(f, self.config.class_config)
            h, w = f.shape[:2]
            b_abs = (
                [[int((xc-bw/2)*w), int((yc-bh/2)*h), int(bw*w), int(bh*h)]
                 for xc, yc, bw, bh in b_norm]
                if len(b_norm) > 0 else []
            )
            self.cache.append({
                "frame":     f,
                "boxes_abs": np.array(b_abs),
                "scores":    scores,
                "class_ids": c_ids
            })

        lista_clases      = list(self.config.class_config.keys())
        frame_idx         = 0
        active_cls_index  = 0

        while True:
            data          = self.cache[frame_idx]
            active_cls_id = lista_clases[active_cls_index]
            total_detectados = 0
            img = data["frame"].copy()
            h, w = img.shape[:2]

            cajas_para_sam  = []
            colores_para_sam = []
            nombres_para_sam = []
            clases_para_sam  = []

            for cls_id in lista_clases:
                cfg   = self.config.class_config[cls_id]
                areas   = (data["boxes_abs"][:, 2] * data["boxes_abs"][:, 3]) / (w * h) if len(data["boxes_abs"]) > 0 else np.array([])
                y_cents = (data["boxes_abs"][:, 1] + (data["boxes_abs"][:, 3] / 2)) / h if len(data["boxes_abs"]) > 0 else np.array([])

                mask = (
                    (data["class_ids"] == cls_id) &
                    (data["scores"]    >= cfg["conf"]) &
                    (areas             <= cfg["max_area"]) &
                    (y_cents           >= cfg["min_y"]) &
                    (y_cents           <= cfg["max_y"])
                )
                c_boxes, c_scores = data["boxes_abs"][mask], data["scores"][mask]
                indices = cv2.dnn.NMSBoxes(
                    bboxes=c_boxes.tolist(), scores=c_scores.tolist(),
                    score_threshold=cfg["conf"], nms_threshold=cfg["nms"]
                )

                if len(indices) > 0:
                    for idx in indices.flatten():
                        bx, by, bw_b, bh_b = c_boxes[idx]
                        x1, y1, x2, y2 = bx, by, bx + bw_b, by + bh_b
                        cajas_para_sam.append([x1, y1, x2, y2])
                        colores_para_sam.append(PALETA_COLORES[cls_id % len(PALETA_COLORES)])
                        prefix = ">> " if cls_id == active_cls_id else ""
                        nombres_para_sam.append(f"{prefix}{cfg['names'][0]}")
                        clases_para_sam.append(cls_id)
                        total_detectados += 1

            if cajas_para_sam:
                mascaras = self.engine.extraer_mascaras_sam2(data["frame"], cajas_para_sam, clases_para_sam)
                overlay  = img.copy()

                for i, mascara in enumerate(mascaras):
                    cls_target    = clases_para_sam[i]
                    # FIX: lookup con int() — las claves de class_config son siempre enteros
                    cfg_clase     = self.config.class_config[int(cls_target)]
                    limite_solidez = cfg_clase.get("max_solidity", 1.0)

                    m     = mascara[0] if mascara.ndim == 3 else mascara
                    color = colores_para_sam[i]

                    contornos, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if contornos:
                        cnt_mayor  = max(contornos, key=cv2.contourArea)
                        area_real  = cv2.contourArea(cnt_mayor)
                        hull       = cv2.convexHull(cnt_mayor)
                        hull_area  = cv2.contourArea(hull)
                        solidez    = (area_real / hull_area) if hull_area > 0 else 1.0

                        if solidez > limite_solidez:
                            continue

                        overlay[m.astype(bool)] = color
                        cv2.drawContours(img, [cnt_mayor], -1, color, 2)
                        x, y, _, _ = cv2.boundingRect(cnt_mayor)
                        cv2.putText(
                            img, f"{nombres_para_sam[i]} (Sol:{solidez:.2f})",
                            (x, max(y - 5, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
                        )

                img = cv2.addWeighted(overlay, 0.4, img, 0.6, 0)

            panel = np.zeros((280, 600, 3), dtype=np.uint8)
            cfg   = self.config.class_config[active_cls_id]
            solidez_str = f"{cfg.get('max_solidity', 1.0):.2f}" if "max_solidity" in cfg else "N/A"

            cv2.putText(panel, f"Frame: {frame_idx+1}/{len(self.cache)} | Dets: {total_detectados}", (10, 30),  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            cv2.putText(panel, f"FOCUS: [{cfg['names'][0].upper()}] (TAB)",                           (10, 70),  cv2.FONT_HERSHEY_SIMPLEX, 0.7, PALETA_COLORES[active_cls_id % len(PALETA_COLORES)], 2)
            cv2.putText(panel, f"  [W/S] CONF: {cfg['conf']:.2f} | [E/D] NMS: {cfg['nms']:.2f}",    (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
            cv2.putText(panel, f"  [R/F] MAX AREA: {cfg['max_area']:.2f}",                           (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
            cv2.putText(panel, f"  [T/G] MIN Y: {cfg['min_y']:.2f} | [Y/H] MAX Y: {cfg['max_y']:.2f}", (10, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
            cv2.putText(panel, f"  [U/I] MAX SOLIDEZ: {solidez_str}",                                (10, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100,200,255), 2)

            cv2.imshow("Omnipotent Physics Calibrator - VISOR",    cv2.resize(img, (1280, 720)))
            cv2.imshow("Omnipotent Physics Calibrator - CONTROLES", panel)

            k_pressed = cv2.waitKey(0) & 0xFF

            if   k_pressed == 9:           active_cls_index = (active_cls_index + 1) % len(lista_clases)
            elif k_pressed == ord('w'):    cfg["conf"]      = min(0.99, cfg["conf"]      + 0.02)
            elif k_pressed == ord('s'):    cfg["conf"]      = max(0.01, cfg["conf"]      - 0.02)
            elif k_pressed == ord('e'):    cfg["nms"]       = min(0.99, cfg["nms"]       + 0.05)
            elif k_pressed == ord('d'):    cfg["nms"]       = max(0.01, cfg["nms"]       - 0.05)
            elif k_pressed == ord('r'):    cfg["max_area"]  = min(1.00, cfg["max_area"]  + 0.02)
            elif k_pressed == ord('f'):    cfg["max_area"]  = max(0.01, cfg["max_area"]  - 0.02)
            elif k_pressed == ord('t'):    cfg["min_y"]     = min(1.00, cfg["min_y"]     + 0.05)
            elif k_pressed == ord('g'):    cfg["min_y"]     = max(0.00, cfg["min_y"]     - 0.05)
            elif k_pressed == ord('y'):    cfg["max_y"]     = min(1.00, cfg["max_y"]     + 0.05)
            elif k_pressed == ord('h'):    cfg["max_y"]     = max(0.00, cfg["max_y"]     - 0.05)
            # FIX: max_solidity usa U/I — 'j' ya no tiene doble rol
            elif k_pressed == ord('u'):
                if "max_solidity" in cfg:  cfg["max_solidity"] = min(1.00, cfg["max_solidity"] + 0.02)
            elif k_pressed == ord('i'):
                if "max_solidity" in cfg:  cfg["max_solidity"] = max(0.01, cfg["max_solidity"] - 0.02)
            # FIX: frame anterior/siguiente solo con flechas (81=izq, 83=der) — 'j' liberado
            elif k_pressed == 83:          frame_idx = (frame_idx + 1) % len(self.cache)
            elif k_pressed == 81:          frame_idx = (frame_idx - 1) % len(self.cache)
            elif k_pressed in [13, ord('q'), ord('Q')]:
                break

        cv2.destroyAllWindows()
        return self.config


# ==========================================
# 4. THE GUARDIAN (Active Labeler)
# ==========================================
class ActiveLabeler:
    def __init__(self, profile_json_path, engine, confidence_threshold=0.85):
        self.engine    = engine
        self.threshold = confidence_threshold
        with open(profile_json_path, 'r') as f:
            data = json.load(f)
        self.centroids    = np.array(data.get("centroids", []))
        self.class_config = data.get("class_config", {})

    def evaluar_frame(self, frame) -> bool:
        if len(self.centroids) == 0:
            return True
        frame_features = self.engine.extraer_embedding_semantico(frame, self.class_config)
        distances      = np.linalg.norm(self.centroids - frame_features, axis=1)
        return np.min(distances) <= self.threshold


# ==========================================
# 5. THE ORCHESTRATOR (Dataset Factory)
# ==========================================
class FrameworkOrchestrator:
    def __init__(self, source_path, frames_dir, dataset_dir):
        self.vp, self.fd, self.dd = source_path, frames_dir, dataset_dir
        os.makedirs(frames_dir,  exist_ok=True)
        os.makedirs(dataset_dir, exist_ok=True)

        self.dino        = backend_dino.GroundingDINOMotor()
        self.base_config = ConfigPerfil(video_path=self.vp)

        self.water_proposer = WaterVisualProposer()
        self.water_fusion   = WaterScoreFusion()
        self.WATER_CLASS_ID = 2

    def start_pipeline(self):
        print("="*60)
        print(f"{'🚀 PURE BOX-TO-MASK PIPELINE':^60}")
        print("="*60)
        print(f"{'DEVELOPED BY: Saavkd7':^60}")
        print(f"{'EMAIL: saavedrosky70@gmail.com':^60}")
        print(f"{'PHONE: +39 351 586 1652':^60}")
        print("="*60 + "\n")

        json_path    = "perfil_optimo.json"
        config_final = ConfigPerfil.load_or_default(json_path, self.vp)

        if not config_final.centroids:
            config_final = ZeroLatencyCalibrator(self.dino, self.base_config).ejecutar(self.vp, k=10)
            config_final.save(json_path)

        print("\n🧠 STARTING PHASE 2: INSTANCE SEGMENTATION EXPORT...")
        labeler = ActiveLabeler(json_path, self.dino, confidence_threshold=0.85)

        os.makedirs(os.path.join(self.dd, "labels"),    exist_ok=True)
        os.makedirs(os.path.join(self.dd, "annotated"), exist_ok=True)

        es_carpeta = os.path.isdir(self.vp)

        if es_carpeta:
            archivos     = sorted([
                os.path.join(self.vp, f)
                for f in os.listdir(self.vp)
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
            ])
            total_frames = len(archivos)
            stride       = 1
        else:
            cap          = cv2.VideoCapture(self.vp)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            stride       = max(1, int(cap.get(cv2.CAP_PROP_FPS) * 0.5))

        frame_idx_real = 0
        dataset_id     = 0
        frame_anterior = None

        while frame_idx_real < total_frames:
            # ── Leer frame ──────────────────────────────────────────
            if es_carpeta:
                frame = cv2.imread(archivos[frame_idx_real])
                if frame is None:
                    frame_idx_real += 1
                    continue
            else:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx_real % stride != 0:
                    frame_anterior = frame.copy()
                    frame_idx_real += 1
                    continue

            # ── Limpieza periódica de VRAM ───────────────────────────
            if dataset_id % 10 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

            if labeler.evaluar_frame(frame):
                b_norm, scores, c_ids = self.dino.extraer_cajas_crudas_de_imagen(frame, config_final.class_config)

                # ── Propuestas visuales de agua (independientes de DINO) ──
                boxes_visuales_agua = self.water_proposer.proponer(frame)
                if frame_anterior is not None:
                    boxes_flow, flow_score = self.water_proposer.proponer_con_flujo(frame, frame_anterior)
                else:
                    boxes_flow, flow_score = [], 0.0

                if len(b_norm) > 0 or boxes_visuales_agua or boxes_flow:
                    h, w = frame.shape[:2]
                    cajas_sam  = []
                    clases_sam = []

                    # ── Filtro de cajas DINO ──────────────────────────
                    if len(b_norm) > 0:
                        b_abs = np.array([
                            [int((xc-bw/2)*w), int((yc-bh/2)*h), int(bw*w), int(bh*h)]
                            for xc, yc, bw, bh in b_norm
                        ])

                        for cls_id_str, cfg in config_final.class_config.items():
                            cls_id  = int(cls_id_str)
                            areas   = b_norm[:, 2] * b_norm[:, 3]
                            y_cents = b_norm[:, 1]

                            mask = (
                                (c_ids  == cls_id)       &
                                (scores >= cfg["conf"])  &
                                (areas  <= cfg["max_area"]) &
                                (y_cents >= cfg["min_y"]) &
                                (y_cents <= cfg["max_y"])
                            )
                            c_boxes_abs, c_scores = b_abs[mask], scores[mask]

                            # NOTA: new.py ya hizo NMS — aquí NO se repite
                            if len(c_boxes_abs) == 0:
                                continue

                            for idx in range(len(c_boxes_abs)):
                                bx, by, bw_b, bh_b = c_boxes_abs[idx]
                                x1, y1, x2, y2 = bx, by, bx + bw_b, by + bh_b

                                # ── Fusion score: filtrar FP de agua de DINO ──
                                if cls_id == self.WATER_CLASS_ID:
                                    score_visual   = self.dino.calcular_score_visual_agua(frame, [x1, y1, x2, y2])
                                    score_fusionado = self.water_fusion.calcular(
                                        float(c_scores[idx]), score_visual, flow_score
                                    )
                                    if score_fusionado < self.water_fusion.cfg.fusion_threshold:
                                        print(f"  [FP KILLED] score={score_fusionado:.2f}")
                                        continue

                                cajas_sam.append([x1, y1, x2, y2])
                                clases_sam.append(cls_id)

                    # ── Visual rescue: agua que DINO no detectó ──────
                    # FIX: deduplicación por IoU — evita dobles anotaciones
                    for vbox in boxes_visuales_agua + boxes_flow:
                        # Saltar si ya existe una caja de agua solapada > 40%
                        ya_cubierta = any(
                            _iou(vbox, c) > 0.40
                            for c, cl in zip(cajas_sam, clases_sam)
                            if cl == self.WATER_CLASS_ID
                        )
                        if ya_cubierta:
                            continue

                        score_visual    = self.dino.calcular_score_visual_agua(frame, vbox)
                        score_fusionado = self.water_fusion.calcular(0.0, score_visual, flow_score)

                        if score_fusionado >= self.water_fusion.cfg.fusion_threshold:
                            cajas_sam.append(vbox)
                            clases_sam.append(self.WATER_CLASS_ID)
                            print(f"  [VISUAL RESCUE 💧] score={score_fusionado:.2f}")

                    # ── SAM2 + exportación YOLO ──────────────────────
                    if cajas_sam:
                        mascaras       = self.dino.extraer_mascaras_sam2(frame, cajas_sam, clases_sam)
                        yolo_lines     = []
                        annotated_frame = frame.copy()
                        overlay        = frame.copy()

                        for i, mascara in enumerate(mascaras):
                            cls_target = clases_sam[i]
                            # FIX: lookup con int() siempre
                            cfg_clase      = config_final.class_config[int(cls_target)]
                            limite_solidez = cfg_clase.get("max_solidity", 1.0)

                            m     = mascara[0]
                            color = PALETA_COLORES[cls_target % len(PALETA_COLORES)]

                            contornos, _ = cv2.findContours(
                                m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                            )
                            if not contornos:
                                continue

                            cnt_mayor = max(contornos, key=cv2.contourArea)
                            area_real = cv2.contourArea(cnt_mayor)

                            if area_real < 300:
                                continue

                            hull      = cv2.convexHull(cnt_mayor)
                            hull_area = cv2.contourArea(hull)
                            solidez   = (area_real / hull_area) if hull_area > 0 else 1.0

                            if solidez > limite_solidez:
                                continue

                            overlay[m.astype(bool)] = color
                            cnt_flat = cnt_mayor.flatten().astype(float)
                            cnt_flat[0::2] /= w
                            cnt_flat[1::2] /= h
                            coords_str = " ".join([f"{v:.6f}" for v in cnt_flat])
                            yolo_lines.append(f"{cls_target} {coords_str}")
                            cv2.drawContours(annotated_frame, [cnt_mayor], -1, color, 2)

                        annotated_frame = cv2.addWeighted(overlay, 0.4, annotated_frame, 0.6, 0)

                        if yolo_lines:
                            label_path = os.path.join(self.dd, "labels", f"frameX_{dataset_id:06d}.txt")
                            img_path   = os.path.join(self.dd,            f"frameX_{dataset_id:06d}.jpg")
                            ann_path   = os.path.join(self.dd, "annotated", f"frameX_{dataset_id:06d}_viz.jpg")

                            with open(label_path, "w") as f_txt:
                                f_txt.write("\n".join(yolo_lines))
                            cv2.imwrite(img_path, frame)
                            cv2.imwrite(ann_path, annotated_frame)
                            print(f"[AUTO] Frame {frame_idx_real}/{total_frames} -> ID {dataset_id:06d} ({len(yolo_lines)} polygons).")
                            dataset_id += 1
                    else:
                        print(f"[SKIP] Frame {frame_idx_real}/{total_frames} - No objects.")
                else:
                    print(f"[SKIP] Frame {frame_idx_real}/{total_frames} - No objects.")
            else:
                print(f"[SKIP] Frame {frame_idx_real}/{total_frames} - Similarity bypass.")

            frame_anterior = frame.copy()
            frame_idx_real += 1

        if not es_carpeta:
            cap.release()

        print("="*60 + "\n🏁 SEGMENTATION DATASET DONE.\n" + "="*60)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        input_path = os.path.abspath(sys.argv[1])
    else:
        input_path = os.getenv("VIDEO_INPUT_PATH", "/app/workspace/input_video/video.mp4")

    if not os.path.exists(input_path):
        print(f"❌ CRUCIAL ERROR: File or folder does not exist: {input_path}")
        sys.exit(1)

    print(f"🎬 PROCESSING INPUT: {input_path}")
    FrameworkOrchestrator(
        input_path,
        "output/temp_frames",
        "output/dataset_final"
    ).start_pipeline()
