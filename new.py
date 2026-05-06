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
# Importaciones de SAM 2
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
import hydra
from hydra import initialize_config_dir

# 1. Primero configuramos la ruta para que Python sepa dónde buscar 
sys.path.append('/home/kevin/Documents/Grounded-SAM-2')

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
        # 💧 SOLO AGUA: Descriptores de estado líquido y reflectancia
        "names": ["reflective standing water", "liquid puddle", "flooded road surface"],
        "conf": 0.22, 
        "nms": 0.40, 
        "max_area": 0.40, 
        "min_y": 0.40, "max_y": 1.0, 
        "max_solidity": 0.82 # Mantenemos esto para matar la "humedad rectangular"
    }
}
class GroundingDINOMotor:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        MODULE_ROOT = "/home/kevin/Documents/Grounded-SAM-2"
        
        # 1. INICIALIZAR DINO
        GD_CHECKPOINT = os.path.join(MODULE_ROOT, "gdino_checkpoints/groundingdino_swinb_cogcoor.pth") 
        GD_CONFIG = os.path.join(MODULE_ROOT, "grounding_dino/groundingdino/config/GroundingDINO_SwinB_cfg.py")
        print(f"--> [MOTOR] Inicializando Topógrafo (DINO) en {self.device.upper()}.")
        
        # 🛡️ LA GRAVEDAD RESTAURADA: Forzamos el modelo a la GPU inmediatamente
        self.model = load_model(model_config_path=GD_CONFIG, model_checkpoint_path=GD_CHECKPOINT, device=self.device)
        self.model = self.model.to(self.device) 
        self.model.eval()
        self.transform_pipeline = T.Compose([
            T.RandomResize([800], max_size=1333), T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        # 2. INICIALIZAR SAM 2
        print(f"--> [MOTOR] Inicializando Pintor (SAM 2) en {self.device.upper()}.")
        CHECKPOINT = os.path.join(MODULE_ROOT, "checkpoints/sam2.1_hiera_large.pt")
        CONFIG_DIR = os.path.join(MODULE_ROOT, "sam2/configs/sam2.1")
        CONFIG_NAME = "sam2.1_hiera_l"

        hydra.core.global_hydra.GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=CONFIG_DIR, job_name="sam2"):
            self.sam2_model = build_sam2(CONFIG_NAME, None, device=self.device)
        sd = torch.load(CHECKPOINT, map_location=self.device)
        if "model" in sd: sd = sd["model"]
        self.sam2_model.load_state_dict(sd, strict=False)
        self.sam2_predictor = SAM2ImagePredictor(self.sam2_model)

    def extraer_cajas_crudas_de_imagen(self, frame_bgr, class_config):
        """
        🚀 INFERENCIA ATÓMICA (Mega Precisión)
        Elimina la competencia semántica ejecutando una pasada por cada clase.
        """
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image_source = Image.fromarray(frame_rgb)
        h, w = frame_bgr.shape[:2]
        image_tensor, _ = self.transform_pipeline(image_source, None)
        image_tensor = image_tensor.to(self.device)

        out_boxes, out_scores, out_class_ids = [], [], []

        with torch.inference_mode():
            # Iteramos clase por clase para que no haya confusión en el prompt
            for cls_id_str, cls_data in class_config.items():
                cls_id = int(cls_id_str)
                
                # Prompt exclusivo para ESTA clase
                flat_prompt = " . ".join(cls_data["names"]).lower().strip() + "."

                boxes, confidences, _ = predict(
                    model=self.model, image=image_tensor, caption=flat_prompt,
                    box_threshold=0.05, text_threshold=0.05, device=self.device
                )

                if boxes.shape[0] > 0:
                    boxes = boxes.to(self.device)
                    confidences = confidences.to(self.device)
                    # Convertimos coordenadas
                    boxes_abs = boxes * torch.Tensor([w, h, w, h]).to(self.device)
                    boxes_xyxy = box_convert(boxes=boxes_abs, in_fmt="cxcywh", out_fmt="xyxy")

                    # NMS por clase
                    keep_idx = ops.nms(boxes_xyxy, confidences, iou_threshold=0.60)
                    boxes_xyxy = boxes_xyxy[keep_idx]
                    confidences = confidences[keep_idx]

                    for j in range(boxes_xyxy.shape[0]):
                        x1, y1, x2, y2 = boxes_xyxy[j].tolist()
                        # Normalizamos para YOLO
                        out_boxes.append([((x1+x2)/2)/w, ((y1+y2)/2)/h, (x2-x1)/w, (y2-y1)/h])
                        out_scores.append(confidences[j].item())
                        out_class_ids.append(cls_id) # Ya sabemos la ID, no hay que buscar frases

        if torch.cuda.is_available(): torch.cuda.empty_cache()
        return np.array(out_boxes), np.array(out_scores), np.array(out_class_ids)
    def extraer_mascaras_sam2(self, frame_bgr, cajas_xyxy, class_ids):
            """
            🚀 HIBRIDISMO GEOMÉTRICO (Mega Precisión): 
            - Sólidos (0, 1): Box Prompting para respetar la estructura rígida.
            - Líquidos/Huecos (2, 3): Point Prompting para permitir el flujo natural.
            """
            if len(cajas_xyxy) == 0: return []
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            
            # Preparamos el predictor
            self.sam2_predictor.set_image(frame_rgb)
            
            resultados_mascaras = []

            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for i, box in enumerate(cajas_xyxy):
                    cls_id = int(class_ids[i])
                    
                    if cls_id in [0, 1]:
                        # MODO CAJA: Para coches y peatones.
                        input_box = np.array([box]) # SAM espera [N, 4]
                        mask, _, _ = self.sam2_predictor.predict(
                            point_coords=None, point_labels=None,
                            box=input_box, multimask_output=False
                        )
                    else:
                        # MODO PUNTO (Punto de Infección): Para Charcos y Baches.
                        # Calculamos el centro de la caja de DINO [x1, y1, x2, y2]
                        cx = (box[0] + box[2]) / 2
                        cy = (box[1] + box[3]) / 2
                        
                        input_point = np.array([[cx, cy]]) # Coordenada del centro
                        input_label = np.array([1])        # 1 = Punto de inclusión positiva
                        
                        mask, _, _ = self.sam2_predictor.predict(
                            point_coords=input_point, point_labels=input_label,
                            box=None, multimask_output=False
                        )
                    
                    resultados_mascaras.append(mask)
            
            return resultados_mascaras
