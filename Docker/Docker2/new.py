# ==========================================
# new.py (Refactorizado para Docker + Water Score + Puntos Negativos)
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
        "names": ["water puddle", "wet road", "standing water"],
        "conf":  0.35,
        "nms":   0.30,
        "max_area":     0.50,
        "min_y":        0.30,
        "max_y":        1.0,
        "max_solidity": 0.70
    }
}


class GroundingDINOMotor:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        GD_CHECKPOINT = "/app/gdino_checkpoints/groundingdino_swinb_cogcoor.pth"
        GD_CONFIG     = "/app/GroundingDINO/groundingdino/config/GroundingDINO_SwinB_cfg.py"
        CHECKPOINT    = "/app/segment-anything-2/checkpoints/sam2.1_hiera_large.pt"
        CONFIG_DIR    = "/app/segment-anything-2/sam2/configs/sam2.1"
        CONFIG_NAME   = "sam2.1_hiera_l"

        print(f"--> [MOTOR] Inicializando Topógrafo (DINO) en {self.device.upper()}.")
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

        print(f"--> [MOTOR] Inicializando Pintor (SAM 2) en {self.device.upper()}.")
        hydra.core.global_hydra.GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=CONFIG_DIR, job_name="sam2"):
            self.sam2_model = build_sam2(CONFIG_NAME, None, device=self.device)

        sd = torch.load(CHECKPOINT, map_location=self.device)
        if "model" in sd:
            sd = sd["model"]
        self.sam2_model.load_state_dict(sd, strict=False)
        self.sam2_predictor = SAM2ImagePredictor(self.sam2_model)

    def extraer_cajas_crudas_de_imagen(self, frame_bgr, class_config):
        """Inferencia atómica: una pasada por clase para evitar confusión semántica."""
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

    def extraer_embedding_semantico(self, frame_bgr, class_config):
        """Huella digital semántica para el ActiveLabeler."""
        frame_rgb    = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image_source = Image.fromarray(frame_rgb)
        image_tensor, _ = self.transform_pipeline(image_source, None)
        vectores_por_clase = []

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
                vectores_por_clase.append(norm_query)

            vector_fusion = torch.cat(vectores_por_clase, dim=0).cpu().numpy().astype(np.float32)
            vector_fusion = np.nan_to_num(vector_fusion, nan=0.0)

        return vector_fusion

    def extraer_mascaras_sam2(self, frame_bgr, cajas_xyxy, class_ids):
        """
        Sólidos (0=persona, 1=carro):  modo CAJA estándar.
        Líquidos (2=agua):              1 punto POSITIVO al centro + 4 NEGATIVOS
                                        en las esquinas + bounding box como guía.

        El truco de puntos negativos le dice a SAM2: 'el centro es agua,
        pero las esquinas NO son agua' → la máscara no se expande hacia
        las piedras/bordes alrededor del charco. Adicionalmente activamos
        multimask_output=True y elegimos la máscara con MAYOR score de
        confianza interno de SAM2 (no la más grande).
        """
        if len(cajas_xyxy) == 0:
            return []

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self.sam2_predictor.set_image(frame_rgb)
        resultados_mascaras = []

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i, box in enumerate(cajas_xyxy):
                cls_id = int(class_ids[i])

                if cls_id in [0, 1]:
                    # Sólidos: modo caja
                    mask, _, _ = self.sam2_predictor.predict(
                        point_coords=None,
                        point_labels=None,
                        box=np.array([box]),
                        multimask_output=False
                    )
                    resultados_mascaras.append(mask)

                else:
                    # ── AGUA: puntos positivo central + negativos en esquinas ──
                    x1, y1, x2, y2 = box[0], box[1], box[2], box[3]
                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0

                    # Inset 8% para que los negativos no caigan justo en el borde
                    inset_x = (x2 - x1) * 0.15
                    inset_y = (y2 - y1) * 0.15

                    point_coords = np.array([
                        [cx, cy],                       # + agua (centro)
                        [x1 + inset_x, y1 + inset_y],   # - esquina sup-izq
                        [x2 - inset_x, y1 + inset_y],   # - esquina sup-der
                        [x1 + inset_x, y2 - inset_y],   # - esquina inf-izq
                        [x2 - inset_x, y2 - inset_y],   # - esquina inf-der
                    ], dtype=np.float32)
                    point_labels = np.array([1, 0, 0, 0, 0], dtype=np.int32)

                    masks, scores, _ = self.sam2_predictor.predict(
                        point_coords=point_coords,
                        point_labels=point_labels,
                        box=np.array([box]),            # caja como guía adicional
                        multimask_output=True            # pide 3 candidatas
                    )

                    # Elegir la máscara con mayor score de confianza de SAM2
                    if scores is not None and len(scores) > 0:
                        best_idx     = int(np.argmax(scores))
                        best_mask    = masks[best_idx:best_idx+1]   # mantener dim batch
                        resultados_mascaras.append(best_mask)
                    else:
                        resultados_mascaras.append(masks[:1])

        return resultados_mascaras

    def calcular_score_visual_agua(self, frame_bgr: np.ndarray, box_xyxy: list) -> float:
        """
        Score visual [0,1] de qué tan acuosa es una región.
          sub-score 1: textura suave  → std local bajo
          sub-score 2: reflectividad  → V alto + S bajo en HSV
          sub-score 3: uniformidad    → poca varianza cromática
        """
        x1, y1, x2, y2 = [int(v) for v in box_xyxy]
        h, w = frame_bgr.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        roi = frame_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return 0.0

        gray_roi      = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
        score_textura = max(0.0, 1.0 - float(np.std(gray_roi)) / 50.0)

        hsv_roi             = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        v_mean              = float(np.mean(hsv_roi[:, :, 2])) / 255.0
        s_mean              = float(np.mean(hsv_roi[:, :, 1])) / 255.0
        score_reflectividad = v_mean * (1.0 - s_mean)

        std_color         = float(np.mean([np.std(roi[:, :, c]) for c in range(3)]))
        score_uniformidad = max(0.0, 1.0 - std_color / 60.0)

        return float(np.clip(
            (score_textura + score_reflectividad + score_uniformidad) / 3.0,
            0.0, 1.0
        ))
