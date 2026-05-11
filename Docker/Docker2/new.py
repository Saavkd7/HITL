# ==========================================
# new.py (Refactorizado para Docker)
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
        # 💧 LÉXICO PLANO: Eliminamos palabras que activen volumen (humo/ropa)
        "names": ["transparent water on ground", "shallow water puddle", "wet street puddle"],
        
        "conf": 0.35,       # Bajamos un poco para que no ignore los charcos reales
        "nms": 0.30, 
        "max_area": 0.15,   # Un charco real NO es el 100% de la calle.
        "min_y": 0.65,      # 🛡️ BLOQUEO RADICAL: El agua no vuela. Solo mira el tercio inferior.
        "max_y": 1.0, 
        
        # 🛡️ POR QUÉ DEBES USAR ESTO:
        # En la imagen 36fe41, el hombre es una columna vertical (Solidez 0.90).
        # El asfalto es un trapecio (Solidez 0.95).
        # El agua es una mancha (Solidez 0.50). 
        # Si pones 0.70, el hombre y el asfalto mueren. El agua vive.
        "max_solidity": 0.70 
    },
    
    
    ###potencial para prubea
    #2: {
    #    # 💧 EXCLUSIÓN LÉXICA: Solo volumen físico, cero contexto de carretera.
    #    # "Deep standing liquid" obliga a DINO a buscar masa, no solo brillo.
    #    "names": ["deep standing liquid", "pool of liquid water", "flooded water mass"],
    #    
    #    "conf": 0.45,       # 🛡️ Sube a 0.45. Es preferible no detectar nada que detectar asfalto.
    #    "nms": 0.30, 
    #    "max_area": 0.10,   # 🛡️ UN CHARCO NO ES EL 100% DEL MUNDO. Baja esto a 0.10 (10%).
    #    "min_y": 0.60,      # 🛡️ El agua está en el suelo. Ignora el 60% superior (humo y letreros fuera).
    #    "max_y": 1.0, 
    #    
    #    # 🛡️ EL ESCUDO DEFINITIVO:
    #    # El asfalto mojado es una forma sólida (Rectángulo/Trapecio).
    #    # El agua real tiene bordes "rotos" y orgánicos.
    #    "max_solidity": 0.68 
    #},
    
    
    ###bueno pero no tanto
    
    #2: {
        # 💧 SOLO ANOMALÍAS ESPECULARES: Ignoramos la palabra "carretera" para evitar el asfalto.
    #    "names": ["water puddle with reflection", "mirror-like standing water", "isolated pool of water"],
    #    "conf": 0.40,      # 🛡️ Subimos el listón: si no está seguro, que no lo pinte.
    #    "nms": 0.30, 
    #    "max_area": 0.15,  # 🛡️ Un charco real no ocupa el 40% del POV. Reducimos a 15%.
    #    "min_y": 0.40, "max_y": 1.0, 
    #    "max_solidity": 0.75 # 🛡️ El asfalto es muy sólido (0.90+). El agua es irregular (<0.75).



	#podria ser
    #}
#    2: {
#        "names": ["reflective standing water", "liquid puddle", "flooded road surface"],
#        "conf": 0.22, "nms": 0.40, "max_area": 0.40, "min_y": 0.40, "max_y": 1.0, 
#        "max_solidity": 0.82
#    }
}



class GroundingDINOMotor:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # 1. Rutas DINO
        GD_CHECKPOINT = "/app/gdino_checkpoints/groundingdino_swinb_cogcoor.pth" 
        GD_CONFIG = "/app/GroundingDINO/groundingdino/config/GroundingDINO_SwinB_cfg.py"
        
        # 2. Rutas SAM 2
        CHECKPOINT = "/app/segment-anything-2/checkpoints/sam2.1_hiera_large.pt"
        CONFIG_DIR = "/app/segment-anything-2/sam2/configs/sam2.1"
        CONFIG_NAME = "sam2.1_hiera_l"

        # --- [RESTAURACIÓN] CARGA DE GROUNDING DINO ---
        print(f"--> [MOTOR] Inicializando Topógrafo (DINO) en {self.device.upper()}.")
        self.model = load_model(model_config_path=GD_CONFIG, model_checkpoint_path=GD_CHECKPOINT, device=self.device)
        self.model = self.model.to(self.device) 
        self.model.eval()

        # --- [RESTAURACIÓN] PIPELINE DE TRANSFORMACIÓN ---
        # Este es el que te daba el AttributeError
        self.transform_pipeline = T.Compose([
            T.RandomResize([800], max_size=1333), 
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        # 3. Inicialización de SAM 2 (Tu código actual)
        print(f"--> [MOTOR] Inicializando Pintor (SAM 2) en {self.device.upper()}.")
        hydra.core.global_hydra.GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=CONFIG_DIR, job_name="sam2"):
            self.sam2_model = build_sam2(CONFIG_NAME, None, device=self.device)
        
        sd = torch.load(CHECKPOINT, map_location=self.device)
        if "model" in sd: sd = sd["model"]
        self.sam2_model.load_state_dict(sd, strict=False)
        self.sam2_predictor = SAM2ImagePredictor(self.sam2_model)

    def extraer_cajas_crudas_de_imagen(self, frame_bgr, class_config):
        """🚀 INFERENCIA ATÓMICA: Una pasada por clase para evitar confusión semántica."""
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image_source = Image.fromarray(frame_rgb)
        h, w = frame_bgr.shape[:2]
        image_tensor, _ = self.transform_pipeline(image_source, None)
        image_tensor = image_tensor.to(self.device)

        out_boxes, out_scores, out_class_ids = [], [], []

        with torch.inference_mode():
            for cls_id_str, cls_data in class_config.items():
                cls_id = int(cls_id_str)
                flat_prompt = " . ".join(cls_data["names"]).lower().strip() + "."

                boxes, confidences, _ = predict(
                    model=self.model, image=image_tensor, caption=flat_prompt,
                    box_threshold=0.05, text_threshold=0.05, device=self.device
                )

                if boxes.shape[0] > 0:
                    boxes = boxes.to(self.device)
                    confidences = confidences.to(self.device)
                    boxes_abs = boxes * torch.Tensor([w, h, w, h]).to(self.device)
                    boxes_xyxy = box_convert(boxes=boxes_abs, in_fmt="cxcywh", out_fmt="xyxy")

                    keep_idx = ops.nms(boxes_xyxy, confidences, iou_threshold=0.60)
                    boxes_xyxy = boxes_xyxy[keep_idx]
                    confidences = confidences[keep_idx]

                    for j in range(boxes_xyxy.shape[0]):
                        x1, y1, x2, y2 = boxes_xyxy[j].tolist()
                        out_boxes.append([((x1+x2)/2)/w, ((y1+y2)/2)/h, (x2-x1)/w, (y2-y1)/h])
                        out_scores.append(confidences[j].item())
                        out_class_ids.append(cls_id)

        if torch.cuda.is_available(): torch.cuda.empty_cache()
        return np.array(out_boxes), np.array(out_scores), np.array(out_class_ids)

    def extraer_embedding_semantico(self, frame_bgr, class_config):
        """🚀 HUELLA DIGITAL (Restaurado): Necesario para el ActiveLabeler."""
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image_source = Image.fromarray(frame_rgb)
        image_tensor, _ = self.transform_pipeline(image_source, None)
        vectores_por_clase = [] 
        
        with torch.no_grad():
            image_tensor = image_tensor.to(self.device)
            for cls_id, cls_data in class_config.items():
                flat_prompt = " . ".join(cls_data["names"]).lower().strip() + "."
                outputs = self.model(image_tensor[None], captions=[flat_prompt])
                logits = outputs["pred_logits"].squeeze(0) 
                max_scores, _ = torch.max(logits, dim=1)
                _, topk_idx = torch.topk(max_scores, k=min(10, max_scores.size(0)))
                top_queries = logits[topk_idx]
                mean_query = torch.mean(top_queries, dim=0)
                norm_query = torch.nn.functional.normalize(mean_query, p=2, dim=0)
                vectores_por_clase.append(norm_query)
                
            vector_fusion = torch.cat(vectores_por_clase, dim=0).cpu().numpy().astype(np.float32)
            vector_fusion = np.nan_to_num(vector_fusion, nan=0.0)
            
        return vector_fusion

    def extraer_mascaras_sam2(self, frame_bgr, cajas_xyxy, class_ids):
        """🚀 HIBRIDISMO GEOMÉTRICO: Cajas para sólidos, Puntos para líquidos."""
        if len(cajas_xyxy) == 0: return []
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self.sam2_predictor.set_image(frame_rgb)
        resultados_mascaras = []

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        
            #for i, box in enumerate(cajas_xyxy):
            #    cls_id = int(class_ids[i])
            #    if cls_id in [0, 1]:
            #        mask, _, _ = self.sam2_predictor.predict(
            #            point_coords=None, point_labels=None,
            #            box=np.array([box]), multimask_output=False
            #        )
            #    else:
            #        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            #        mask, _, _ = self.sam2_predictor.predict(
            #            point_coords=np.array([[cx, cy]]), point_labels=np.array([1]),
            #            box=None, multimask_output=False
            #        )
            #    resultados_mascaras.append(mask)
            for i, box in enumerate(cajas_xyxy):
                cls_id = int(class_ids[i])
                
                # 🛡️ ACTUALIZACIÓN: 0, 1 y 3 usan MODO CAJA (Sólidos)
                if cls_id in [0, 1, 3]: 
                    mask, _, _ = self.sam2_predictor.predict(
                        point_coords=None, point_labels=None,
                        box=np.array([box]), multimask_output=False
                    )
                else: # Solo la Clase 2 (Agua) usa MODO PUNTO
                    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                    mask, _, _ = self.sam2_predictor.predict(
                        point_coords=np.array([[cx, cy]]), point_labels=np.array([1]),
                        box=None, multimask_output=False
                    )
                resultados_mascaras.append(mask)
        return resultados_mascaras
        #return resultados_mascaras
