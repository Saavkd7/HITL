# ==========================================
# Framework.py — HDBSCAN sobre Swin Features + Firma Hídrica + Triple Gate
# ==========================================
# CAMBIOS CLAVE en esta versión:
#   1. Calibrador usa extraer_features_swin() — NO pred_logits.
#      Esto resuelve "0 clusters, todo outlier".
#   2. HDBSCAN con métrica COSINE + PCA opcional (estabilidad en alta dim).
#   3. Si HDBSCAN sigue colapsando → fallback graceful a smart sampler puro
#      (no aborta, sigue procesando).
# ==========================================
import os
import cv2
import json
import numpy as np
from dataclasses import dataclass, field
import sys
import random
import torch
from pathlib import Path

# ── Dependencias HDBSCAN ────────────────────────────────────────
try:
    from sklearn.cluster import HDBSCAN as SkHDBSCAN
    from sklearn.decomposition import PCA
    HDBSCAN_BACKEND = "sklearn"
except ImportError:
    try:
        import hdbscan as _hdbscan_pkg
        from sklearn.decomposition import PCA
        HDBSCAN_BACKEND = "hdbscan"
    except ImportError:
        sys.exit("❌ Falta clustering. Instala: pip install scikit-learn  o  pip install hdbscan")

from water_proposer import WaterVisualProposer, WaterScoreFusion, WaterSignature

try:
    import new as backend_dino
    print("🚀 Backend 'new.py' cargado.")
except ImportError as e:
    sys.exit(f"❌ ERROR: no se pudo cargar 'new'. Detalle: {e}")


# ════════════════════════════════════════════════════════════════
#  CONFIG GLOBAL
# ════════════════════════════════════════════════════════════════
SMART_SAMPLER_CONFIG = {
    "calibration_max_anchors": 80,
    "labeling_min_stride":     10,
    "labeling_max_target":     400,
    "labeling_similarity_min": 0.12,
}

HDBSCAN_CONFIG = {
    "min_cluster_size": 5,
    "min_samples":      2,
    "metric":           "cosine",   # ← clave: cosine para features de alta dim
    "use_pca":          True,       # PCA antes de HDBSCAN para robustez
    "pca_components":   20,
    "cluster_pct":      0.20,
}

RESCUE_GATES = {
    "gate1_visual_min":         0.60,
    "gate2_firma_votos_min":    3,
    "gate3_dino_box_threshold": 0.20,
}

WATER_DINO_ADJUSTMENT = {
    "score_visual_bonus_threshold":   0.60,
    "score_visual_penalty_threshold": 0.30,
    "bonus":   0.10,
    "penalty": 0.15,
}

WATER_CLASS_ID = 2


# ════════════════════════════════════════════════════════════════
#  Helpers
# ════════════════════════════════════════════════════════════════
def calcular_diferencia_perceptual(frame_a, frame_b):
    a = cv2.resize(frame_a, (160, 90))
    b = cv2.resize(frame_b, (160, 90))
    hsv_a = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
    hsv_b = cv2.cvtColor(b, cv2.COLOR_BGR2HSV)
    hist_a = cv2.calcHist([hsv_a], [0, 1], None, [32, 32], [0, 180, 0, 256])
    hist_b = cv2.calcHist([hsv_b], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(hist_a, hist_a)
    cv2.normalize(hist_b, hist_b)
    return float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_BHATTACHARYYA))


def run_hdbscan(vectores):
    """
    Corre HDBSCAN con la configuración global.
    Aplica PCA si está activada (estabiliza alta dim).
    Retorna labels (np.array de int).
    """
    if len(vectores) < HDBSCAN_CONFIG["min_cluster_size"]:
        return np.array([-1] * len(vectores))

    X = vectores.astype(np.float64)

    # PCA para reducir dim antes de HDBSCAN
    if HDBSCAN_CONFIG["use_pca"]:
        n_comp = min(HDBSCAN_CONFIG["pca_components"], X.shape[0] - 1, X.shape[1])
        if n_comp >= 2:
            pca = PCA(n_components=n_comp)
            X = pca.fit_transform(X)
            varianza_explicada = float(pca.explained_variance_ratio_.sum())
            print(f"   📉 PCA: {X.shape[1]} dims → varianza explicada {varianza_explicada*100:.1f}%")

    # Para métrica cosine, normalizamos a vectores unitarios
    metric = HDBSCAN_CONFIG["metric"]
    if metric == "cosine":
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        X = X / norms
        # Sklearn HDBSCAN no soporta 'cosine' directo, usamos euclidean sobre
        # vectores unitarios (equivalente a 1 - cos_sim hasta factor 2)
        metric_real = "euclidean"
    else:
        metric_real = metric

    if HDBSCAN_BACKEND == "sklearn":
        clusterer = SkHDBSCAN(
            min_cluster_size=HDBSCAN_CONFIG["min_cluster_size"],
            min_samples=HDBSCAN_CONFIG["min_samples"],
            metric=metric_real,
            cluster_selection_method='eom',
        )
    else:
        clusterer = _hdbscan_pkg.HDBSCAN(
            min_cluster_size=HDBSCAN_CONFIG["min_cluster_size"],
            min_samples=HDBSCAN_CONFIG["min_samples"],
            metric=metric_real,
            cluster_selection_method='eom',
        )

    labels = clusterer.fit_predict(X)
    return labels


@dataclass
class ConfigPerfil:
    video_path:   str
    class_config: dict = field(default_factory=lambda: backend_dino.DEFAULT_CLASS_CONFIG.copy())
    centroids:    list = field(default_factory=list)
    cluster_ids:  list = field(default_factory=list)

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
            return cls(video_path=video_path,
                       class_config=backend_dino.DEFAULT_CLASS_CONFIG.copy())

    def save(self, filepath="perfil_optimo.json"):
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump({
                "video_path":   self.video_path,
                "class_config": self.class_config,
                "centroids":    self.centroids,
                "cluster_ids":  self.cluster_ids,
            }, f, indent=4)


PALETA_COLORES = [(0, 255, 0), (0, 165, 255), (255, 0, 255), (255, 255, 0), (0, 0, 255)]


def _iou(a, b):
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


# ════════════════════════════════════════════════════════════════
#  Gate 3: DINO en crop con aspect-ratio preservado
# ════════════════════════════════════════════════════════════════
def dino_confirma_agua_en_crop(motor_dino, frame_bgr, box_xyxy, threshold=0.20):
    x1, y1, x2, y2 = [int(v) for v in box_xyxy]
    h, w = frame_bgr.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    pad_x = int(bw * 0.15)
    pad_y = int(bh * 0.15)
    x1p = max(0, x1 - pad_x); y1p = max(0, y1 - pad_y)
    x2p = min(w, x2 + pad_x); y2p = min(h, y2 + pad_y)

    crop = frame_bgr[y1p:y2p, x1p:x2p]
    if crop.size == 0:
        return False

    crop_h, crop_w = crop.shape[:2]
    lado_corto = min(crop_h, crop_w)
    if lado_corto < 200:
        factor = 256.0 / lado_corto
        new_w = int(crop_w * factor)
        new_h = int(crop_h * factor)
        crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    water_config = {WATER_CLASS_ID: backend_dino.DEFAULT_CLASS_CONFIG[WATER_CLASS_ID]}
    try:
        b_norm, scores, c_ids = motor_dino.extraer_cajas_crudas_de_imagen(crop, water_config)
    except Exception as e:
        print(f"    [GATE3] Error DINO en crop: {e}")
        return False

    if len(b_norm) == 0:
        return False

    mask_agua = (c_ids == WATER_CLASS_ID) & (scores >= threshold)
    return bool(mask_agua.any())


# ════════════════════════════════════════════════════════════════
#  FASE 1 — Calibrador con Swin Features + HDBSCAN cosine
# ════════════════════════════════════════════════════════════════
class ZeroLatencyCalibrator:
    def __init__(self, engine, config):
        self.engine = engine
        self.config = config
        self.cache  = []

    def _extraer_anchors(self, source_path):
        MAX = SMART_SAMPLER_CONFIG["calibration_max_anchors"]
        es_carpeta = os.path.isdir(source_path)

        if es_carpeta:
            archivos = sorted([
                os.path.join(source_path, f)
                for f in os.listdir(source_path)
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
            ])
            total = len(archivos)
            if total == 0:
                sys.exit(f"❌ {source_path} sin imágenes.")
            cap = None
        else:
            cap = cv2.VideoCapture(source_path)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        stride = max(1, total // MAX)
        print(f"📐 Sampling: 1 cada {stride} frames (cap: {MAX} anchors)")

        frames_anchor = []
        vectores      = []

        for idx in range(0, total, stride):
            if len(vectores) >= MAX:
                break
            if es_carpeta:
                if idx >= len(archivos):
                    break
                frame = cv2.imread(archivos[idx])
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if not ret:
                    continue
            if frame is None:
                continue
            if cv2.mean(frame)[0] < 20 or np.var(frame) < 200:
                continue

            # ⭐ Cambio crítico: extraer_features_swin en lugar de embedding_semantico
            vec = self.engine.extraer_features_swin(frame)
            vectores.append(vec)
            frames_anchor.append(frame.copy())

            if len(vectores) % 20 == 0:
                print(f"   [VRAM SECURE] {len(vectores)}/{MAX} anchors (Swin features dim={len(vec)})")

        if cap is not None:
            cap.release()
        print(f"   ✅ {len(vectores)} Swin embeddings extraídos")
        return frames_anchor, np.array(vectores, dtype=np.float32)

    def _clustering(self, vectores):
        if len(vectores) < HDBSCAN_CONFIG["min_cluster_size"]:
            print(f"   ⚠️  Solo {len(vectores)} vectores. Todos → outliers.")
            return np.array([-1] * len(vectores))

        labels = run_hdbscan(vectores)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_outliers = int((labels == -1).sum())
        print(f"   🔬 HDBSCAN ({HDBSCAN_CONFIG['metric']}): {n_clusters} clusters, {n_outliers} outliers")

        # Fallback: si HDBSCAN colapsa, forzamos clusters por proximidad
        if n_clusters == 0 and len(vectores) >= 10:
            print(f"   ⚠️  HDBSCAN colapsó. Aplicando fallback K-Means con k=5.")
            from sklearn.cluster import KMeans
            X = vectores.astype(np.float64)
            norms = np.linalg.norm(X, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            X = X / norms
            k = min(5, len(vectores) // 3)
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = km.fit_predict(X)
            print(f"   ✅ Fallback K-Means: {k} clusters generados")

        return labels

    def _seleccionar_representantes(self, frames, vectores, labels):
        sel_frames, sel_vecs, sel_labels = [], [], []

        # Outliers → todos
        for i, lbl in enumerate(labels):
            if lbl == -1:
                sel_frames.append(frames[i])
                sel_vecs.append(vectores[i])
                sel_labels.append(-1)

        # Clusters → medoide
        unique = sorted(set(labels) - {-1})
        for cid in unique:
            mask = labels == cid
            cluster_vecs = vectores[mask]
            cluster_idx  = np.where(mask)[0]
            centroide = cluster_vecs.mean(axis=0)
            d = np.linalg.norm(cluster_vecs - centroide, axis=1)
            medoide = cluster_idx[int(np.argmin(d))]
            sel_frames.append(frames[medoide])
            sel_vecs.append(vectores[medoide])
            sel_labels.append(int(cid))

        n_out = sum(1 for l in sel_labels if l == -1)
        print(f"   ✅ Perfil: {len(sel_frames)} frames ({n_out} outliers + {len(unique)} medoides)")
        return sel_frames, sel_vecs, sel_labels

    def ejecutar(self, video_path):
        frames_all, vectores_all = self._extraer_anchors(video_path)
        if len(frames_all) == 0:
            sys.exit("❌ No se extrajeron frames válidos.")

        labels = self._clustering(vectores_all)
        sel_frames, sel_vecs, sel_labels = self._seleccionar_representantes(
            frames_all, vectores_all, labels
        )

        print(f"\n🔬 Caching DINO boxes para visor ({len(sel_frames)} frames)...")
        for f in sel_frames:
            b_norm, scores, c_ids = self.engine.extraer_cajas_crudas_de_imagen(
                f, self.config.class_config
            )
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

        self.config.centroids   = [v.tolist() for v in sel_vecs]
        self.config.cluster_ids = sel_labels

        self._lanzar_visor()
        return self.config

    def _lanzar_visor(self):
        lista_clases = list(self.config.class_config.keys())
        frame_idx = 0
        active_cls_index = 0

        while True:
            data = self.cache[frame_idx]
            active_cls_id = lista_clases[active_cls_index]
            total_detectados = 0
            img = data["frame"].copy()
            h, w = img.shape[:2]

            cajas, colores, nombres, clases = [], [], [], []

            for cls_id in lista_clases:
                cfg = self.config.class_config[cls_id]
                if len(data["boxes_abs"]) > 0:
                    areas = (data["boxes_abs"][:, 2] * data["boxes_abs"][:, 3]) / (w * h)
                    y_cents = (data["boxes_abs"][:, 1] + (data["boxes_abs"][:, 3] / 2)) / h
                else:
                    areas = np.array([]); y_cents = np.array([])

                mask = (
                    (data["class_ids"] == cls_id) &
                    (data["scores"]    >= cfg["conf"]) &
                    (areas             <= cfg["max_area"]) &
                    (y_cents           >= cfg["min_y"]) &
                    (y_cents           <= cfg["max_y"])
                )
                c_boxes  = data["boxes_abs"][mask]
                c_scores = data["scores"][mask]
                indices = cv2.dnn.NMSBoxes(
                    bboxes=c_boxes.tolist(), scores=c_scores.tolist(),
                    score_threshold=cfg["conf"], nms_threshold=cfg["nms"]
                )

                if len(indices) > 0:
                    for idx in indices.flatten():
                        bx, by, bw_b, bh_b = c_boxes[idx]
                        cajas.append([bx, by, bx + bw_b, by + bh_b])
                        colores.append(PALETA_COLORES[cls_id % len(PALETA_COLORES)])
                        prefix = ">> " if cls_id == active_cls_id else ""
                        nombres.append(f"{prefix}{cfg['names'][0]}")
                        clases.append(cls_id)
                        total_detectados += 1

            if cajas:
                masks = self.engine.extraer_mascaras_sam2(data["frame"], cajas, clases)
                overlay = img.copy()
                for i, mascara in enumerate(masks):
                    cls_t  = clases[i]
                    cfg_c  = self.config.class_config[int(cls_t)]
                    lim_s  = cfg_c.get("max_solidity", 1.0)
                    m = mascara[0] if mascara.ndim == 3 else mascara
                    contornos, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if contornos:
                        cnt = max(contornos, key=cv2.contourArea)
                        area = cv2.contourArea(cnt)
                        hull = cv2.convexHull(cnt)
                        ha = cv2.contourArea(hull)
                        sol = (area / ha) if ha > 0 else 1.0
                        if sol > lim_s:
                            continue
                        overlay[m.astype(bool)] = colores[i]
                        cv2.drawContours(img, [cnt], -1, colores[i], 2)
                        x, y, _, _ = cv2.boundingRect(cnt)
                        cv2.putText(img, f"{nombres[i]} (Sol:{sol:.2f})",
                                    (x, max(y - 5, 10)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, colores[i], 2)
                img = cv2.addWeighted(overlay, 0.4, img, 0.6, 0)

            cfg = self.config.class_config[active_cls_id]
            panel = np.zeros((280, 600, 3), dtype=np.uint8)
            sol_str = f"{cfg.get('max_solidity', 1.0):.2f}" if "max_solidity" in cfg else "N/A"
            cluster_lbl = self.config.cluster_ids[frame_idx] if self.config.cluster_ids else "?"
            tag = "OUTLIER" if cluster_lbl == -1 else f"cluster_{cluster_lbl}"

            cv2.putText(panel, f"Frame {frame_idx+1}/{len(self.cache)} [{tag}] | Dets: {total_detectados}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
            cv2.putText(panel, f"FOCUS: [{cfg['names'][0].upper()}] (TAB)",
                        (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        PALETA_COLORES[active_cls_id % len(PALETA_COLORES)], 2)
            cv2.putText(panel, f"  [W/S] CONF: {cfg['conf']:.2f} | [E/D] NMS: {cfg['nms']:.2f}",
                        (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
            cv2.putText(panel, f"  [R/F] MAX AREA: {cfg['max_area']:.2f}",
                        (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
            cv2.putText(panel, f"  [T/G] MIN Y: {cfg['min_y']:.2f} | [Y/H] MAX Y: {cfg['max_y']:.2f}",
                        (10, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
            cv2.putText(panel, f"  [U/I] MAX SOLIDEZ: {sol_str}",
                        (10, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100,200,255), 2)

            cv2.imshow("Calibrator - VISOR", cv2.resize(img, (1280, 720)))
            cv2.imshow("Calibrator - CONTROLES", panel)
            k = cv2.waitKey(0) & 0xFF

            if   k == 9:           active_cls_index = (active_cls_index + 1) % len(lista_clases)
            elif k == ord('w'):    cfg["conf"]     = min(0.99, cfg["conf"] + 0.02)
            elif k == ord('s'):    cfg["conf"]     = max(0.01, cfg["conf"] - 0.02)
            elif k == ord('e'):    cfg["nms"]      = min(0.99, cfg["nms"]  + 0.05)
            elif k == ord('d'):    cfg["nms"]      = max(0.01, cfg["nms"]  - 0.05)
            elif k == ord('r'):    cfg["max_area"] = min(1.00, cfg["max_area"] + 0.02)
            elif k == ord('f'):    cfg["max_area"] = max(0.01, cfg["max_area"] - 0.02)
            elif k == ord('t'):    cfg["min_y"]    = min(1.00, cfg["min_y"] + 0.05)
            elif k == ord('g'):    cfg["min_y"]    = max(0.00, cfg["min_y"] - 0.05)
            elif k == ord('y'):    cfg["max_y"]    = min(1.00, cfg["max_y"] + 0.05)
            elif k == ord('h'):    cfg["max_y"]    = max(0.00, cfg["max_y"] - 0.05)
            elif k == ord('u'):
                if "max_solidity" in cfg: cfg["max_solidity"] = min(1.00, cfg["max_solidity"] + 0.02)
            elif k == ord('i'):
                if "max_solidity" in cfg: cfg["max_solidity"] = max(0.01, cfg["max_solidity"] - 0.02)
            elif k == 83:          frame_idx = (frame_idx + 1) % len(self.cache)
            elif k == 81:          frame_idx = (frame_idx - 1) % len(self.cache)
            elif k in [13, ord('q'), ord('Q')]:
                break

        cv2.destroyAllWindows()


# ════════════════════════════════════════════════════════════════
#  FASE 2 — Etiquetador
# ════════════════════════════════════════════════════════════════
class HDBSCANLabeler:
    """
    Gate ternario para cada frame durante el etiquetado:
      - outlier real (lejos de todo en feature-space) → procesar
      - dentro de cluster representado → procesar 20%
      - cerca pero no en cluster → procesar (outlier suave)
    Fallback: si no hay perfil válido, procesar todo.
    """
    DIST_OUTLIER_COSINE = 0.30   # ángulo coseno (1 - cos_sim)
    DIST_CLUSTER_COSINE = 0.15

    def __init__(self, profile_json_path, engine, rng_seed=42):
        self.engine = engine
        with open(profile_json_path, 'r') as f:
            data = json.load(f)
        self.centroids   = np.array(data.get("centroids", []), dtype=np.float32)
        self.cluster_ids = data.get("cluster_ids", [])
        self.class_config = {int(k): v for k, v in data.get("class_config", {}).items()}
        self.rng = random.Random(rng_seed)

        # Pre-normalizar centroides para coseno rápido
        if len(self.centroids) > 0:
            norms = np.linalg.norm(self.centroids, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self.centroids_norm = self.centroids / norms
        else:
            self.centroids_norm = self.centroids

    def decidir(self, frame) -> str:
        if len(self.centroids) == 0:
            return 'outlier_procesar'

        # ⭐ usa el método nuevo de Swin features
        emb = self.engine.extraer_features_swin(frame)
        emb_norm = emb / (np.linalg.norm(emb) + 1e-9)

        # Distancia coseno = 1 - cos_sim
        sims = self.centroids_norm @ emb_norm
        dist_cosenos = 1.0 - sims
        idx_min  = int(np.argmin(dist_cosenos))
        dist_min = float(dist_cosenos[idx_min])
        cluster_match = self.cluster_ids[idx_min]

        if dist_min > self.DIST_OUTLIER_COSINE:
            return 'outlier_procesar'
        if cluster_match == -1:
            return 'outlier_procesar'
        if dist_min > self.DIST_CLUSTER_COSINE:
            return 'outlier_procesar'
        if self.rng.random() < HDBSCAN_CONFIG["cluster_pct"]:
            return 'cluster_procesar'
        return 'cluster_skip'


class FrameworkOrchestrator:
    def __init__(self, source_path, frames_dir, dataset_dir):
        self.vp, self.fd, self.dd = source_path, frames_dir, dataset_dir
        os.makedirs(frames_dir, exist_ok=True)
        os.makedirs(dataset_dir, exist_ok=True)

        self.dino = backend_dino.GroundingDINOMotor()
        self.base_config = ConfigPerfil(video_path=self.vp)
        self.water_proposer = WaterVisualProposer()
        self.water_fusion   = WaterScoreFusion()

    def _calcular_stride(self, total):
        target = SMART_SAMPLER_CONFIG["labeling_max_target"]
        min_str = SMART_SAMPLER_CONFIG["labeling_min_stride"]
        if total <= target:
            return min_str
        return max(min_str, total // target)

    def start_pipeline(self):
        print("="*60)
        print(f"{'🚀 HDBSCAN (Swin) + Firma Hídrica + Triple Gate':^60}")
        print("="*60)

        json_path = "perfil_optimo.json"
        config_final = ConfigPerfil.load_or_default(json_path, self.vp)

        if not config_final.centroids:
            self.base_config = ConfigPerfil(video_path=self.vp)
            config_final = ZeroLatencyCalibrator(self.dino, self.base_config).ejecutar(self.vp)
            config_final.save(json_path)
        else:
            print("⏩ Perfil cargado del JSON. Saltando calibración.")

        print("\n🧠 FASE 2: ETIQUETADO\n")
        labeler = HDBSCANLabeler(json_path, self.dino)

        os.makedirs(os.path.join(self.dd, "labels"), exist_ok=True)
        os.makedirs(os.path.join(self.dd, "annotated"), exist_ok=True)

        es_carpeta = os.path.isdir(self.vp)
        if es_carpeta:
            archivos = sorted([
                os.path.join(self.vp, f)
                for f in os.listdir(self.vp)
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
            ])
            total_frames = len(archivos)
            stride = 1
            cap = None
        else:
            cap = cv2.VideoCapture(self.vp)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            stride = self._calcular_stride(total_frames)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            print(f"📹 VIDEO: {total_frames/fps:.1f}s @ {fps:.1f} FPS = {total_frames} frames")
            print(f"   stride: {stride} | target: {SMART_SAMPLER_CONFIG['labeling_max_target']}\n")

        frame_idx = 0
        dataset_id = 0
        n_pos = n_neg = n_sim = n_clu = n_resc = n_fp = 0
        ultimo_proc = None
        frame_anterior = None
        sim_min = SMART_SAMPLER_CONFIG["labeling_similarity_min"]

        while frame_idx < total_frames:
            if es_carpeta:
                frame = cv2.imread(archivos[frame_idx])
                if frame is None:
                    frame_idx += 1
                    continue
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if not ret:
                    break

            if ultimo_proc is not None:
                if calcular_diferencia_perceptual(frame, ultimo_proc) < sim_min:
                    n_sim += 1
                    frame_anterior = frame.copy()
                    frame_idx += stride
                    continue

            decision = labeler.decidir(frame)
            if decision in ('cluster_skip', 'lejos_skip'):
                n_clu += 1
                frame_anterior = frame.copy()
                frame_idx += stride
                continue

            if dataset_id % 10 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

            yolo_lines = []
            annotated = frame.copy()
            h, w = frame.shape[:2]

            b_norm, scores, c_ids = self.dino.extraer_cajas_crudas_de_imagen(
                frame, config_final.class_config
            )

            boxes_visual = self.water_proposer.proponer(frame)
            if frame_anterior is not None:
                boxes_flow, flow_score = self.water_proposer.proponer_con_flujo(frame, frame_anterior)
            else:
                boxes_flow, flow_score = [], 0.0

            cajas_sam  = []
            clases_sam = []

            if len(b_norm) > 0:
                b_abs = np.array([
                    [int((xc-bw/2)*w), int((yc-bh/2)*h), int(bw*w), int(bh*h)]
                    for xc, yc, bw, bh in b_norm
                ])

                for cls_id_str, cfg in config_final.class_config.items():
                    cls_id = int(cls_id_str)
                    areas = b_norm[:, 2] * b_norm[:, 3]
                    y_cents = b_norm[:, 1]
                    mask = (
                        (c_ids == cls_id) & (scores >= cfg["conf"]) &
                        (areas <= cfg["max_area"]) &
                        (y_cents >= cfg["min_y"]) & (y_cents <= cfg["max_y"])
                    )
                    c_boxes_abs = b_abs[mask]
                    c_scores    = scores[mask]
                    if len(c_boxes_abs) == 0:
                        continue

                    for idx in range(len(c_boxes_abs)):
                        bx, by, bw_b, bh_b = c_boxes_abs[idx]
                        box_xyxy = [bx, by, bx + bw_b, by + bh_b]
                        score_dino = float(c_scores[idx])

                        if cls_id == WATER_CLASS_ID:
                            score_v = self.dino.calcular_score_visual_agua(frame, box_xyxy)
                            adj = WATER_DINO_ADJUSTMENT
                            if score_v >= adj["score_visual_bonus_threshold"]:
                                score_dino += adj["bonus"]
                            elif score_v <= adj["score_visual_penalty_threshold"]:
                                score_dino -= adj["penalty"]
                            if score_dino < cfg["conf"]:
                                n_fp += 1
                                continue

                        cajas_sam.append(box_xyxy)
                        clases_sam.append(cls_id)

            # Rescue triple-gate
            for vbox in boxes_visual + boxes_flow:
                ya_cub = any(
                    _iou(vbox, c) > 0.40
                    for c, cl in zip(cajas_sam, clases_sam)
                    if cl == WATER_CLASS_ID
                )
                if ya_cub:
                    continue
                sv = self.dino.calcular_score_visual_agua(frame, vbox)
                if sv < RESCUE_GATES["gate1_visual_min"]:
                    continue
                firma = WaterSignature.evaluar(frame, vbox)
                if firma["votos"] < RESCUE_GATES["gate2_firma_votos_min"]:
                    continue
                if not dino_confirma_agua_en_crop(
                    self.dino, frame, vbox,
                    threshold=RESCUE_GATES["gate3_dino_box_threshold"]
                ):
                    continue
                cajas_sam.append(vbox)
                clases_sam.append(WATER_CLASS_ID)
                n_resc += 1
                print(f"  [RESCUE ✓] votos={firma['votos']}/5 vis={sv:.2f}")

            if cajas_sam:
                mascaras = self.dino.extraer_mascaras_sam2(frame, cajas_sam, clases_sam)
                overlay = frame.copy()

                for i, mascara in enumerate(mascaras):
                    cls_t = clases_sam[i]
                    cfg_c = config_final.class_config[int(cls_t)]
                    lim_s = cfg_c.get("max_solidity", 1.0)
                    m = mascara[0]
                    color = PALETA_COLORES[cls_t % len(PALETA_COLORES)]
                    contornos, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if not contornos:
                        continue
                    cnt = max(contornos, key=cv2.contourArea)
                    if cv2.contourArea(cnt) < 300:
                        continue
                    hull = cv2.convexHull(cnt)
                    ha = cv2.contourArea(hull)
                    sol = (cv2.contourArea(cnt) / ha) if ha > 0 else 1.0
                    if sol > lim_s:
                        continue
                    overlay[m.astype(bool)] = color
                    cnt_flat = cnt.flatten().astype(float)
                    cnt_flat[0::2] /= w
                    cnt_flat[1::2] /= h
                    coords_str = " ".join([f"{v:.6f}" for v in cnt_flat])
                    yolo_lines.append(f"{cls_t} {coords_str}")
                    cv2.drawContours(annotated, [cnt], -1, color, 2)

                annotated = cv2.addWeighted(overlay, 0.4, annotated, 0.6, 0)

            label_path = os.path.join(self.dd, "labels", f"frameX_{dataset_id:06d}.txt")
            img_path   = os.path.join(self.dd,            f"frameX_{dataset_id:06d}.jpg")
            cv2.imwrite(img_path, frame)
            with open(label_path, "w") as f_txt:
                f_txt.write("\n".join(yolo_lines))

            tag = "OUT" if decision == 'outlier_procesar' else "CLU"
            if yolo_lines:
                ann_path = os.path.join(self.dd, "annotated", f"frameX_{dataset_id:06d}_viz.jpg")
                cv2.imwrite(ann_path, annotated)
                n_pos += 1
                print(f"[+][{tag}] Frame {frame_idx}/{total_frames} -> ID {dataset_id:06d} | {len(yolo_lines)} polys")
            else:
                n_neg += 1
                print(f"[-][{tag}] Frame {frame_idx}/{total_frames} -> ID {dataset_id:06d} | empty")

            ultimo_proc = frame.copy()
            frame_anterior = frame.copy()
            dataset_id += 1
            frame_idx += stride

        if cap is not None:
            cap.release()

        print("\n" + "="*60)
        print(f"🏁 DATASET COMPLETO")
        print(f"   Frames procesados:        {dataset_id}")
        print(f"   Positivos (con objetos):  {n_pos}")
        print(f"   Negativos (vacíos):       {n_neg}")
        if n_pos > 0:
            print(f"   Ratio neg/pos:            {n_neg/n_pos:.2f}x")
        print(f"   Skips por similitud:      {n_sim}")
        print(f"   Skips por HDBSCAN:        {n_clu}")
        print(f"   Rescues exitosos:         {n_resc}")
        print(f"   FP de agua bloqueados:    {n_fp}")
        print("="*60)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        input_path = os.path.abspath(sys.argv[1])
    else:
        input_path = os.getenv("VIDEO_INPUT_PATH", "/app/workspace/input_video/video.mp4")

    if not os.path.exists(input_path):
        sys.exit(f"❌ No existe: {input_path}")

    print(f"🎬 INPUT: {input_path}")
    FrameworkOrchestrator(
        input_path,
        "output/temp_frames",
        "output/dataset_final"
    ).start_pipeline()
