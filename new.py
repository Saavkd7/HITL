import os
import cv2
import torch
import torchvision.ops as ops
from torchvision.ops import box_convert
import numpy as np
from PIL import Image 
import grounding_dino.groundingdino.datasets.transforms as T 
from grounding_dino.groundingdino.util.inference import load_model, predict
from grounding_dino.groundingdino.util.misc import nested_tensor_from_tensor_list

# El cerebro de segmentación de fluidos y sólidos
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
os.environ["TRANSFORMERS_OFFLINE"] = "1"
DEFAULT_CLASS_CONFIG = {
    0: {
        "names": ["person", "pedestrian", "individual person", "human", "person from behind", "person walking", "back of a person", "small person far away", "distant person"],
        "conf": 0.15, "nms": 0.60, "max_area": 0.15, "min_y": 0.0, "max_y": 1.0
    },
    1: {
        "names": ["car", "one vehicle", "truck", "bus" , "taxi"],
        "conf": 0.30, "nms": 0.40, "max_area": 0.60, "min_y": 0.0, "max_y": 0.85
    },
    #2: {
     #   "names": ["puddle", "water on the ground", "wet spot on asphalt"],
      #  "conf": 0.20, "nms": 0.30, "max_area": 0.50, "min_y": 0.4, "max_y": 1.0
    #},
    2: {
        # Prompts quirúrgicos: Solo mencionan el agua, nunca el entorno.
        "names": ["liquid water puddle", "standing water", "water reflection"],
        # Exigimos más seguridad para evitar los brillos falsos del asfalto.
        "conf": 0.35, 
        "nms": 0.40, 
        # Un charco real (instancia) casi nunca ocupa más del 60% de tu cámara.
        "max_area": 0.60, 
        "min_y": 0.3, 
        "max_y": 1.0
    }

class GroundingDINOMotor:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        MODULE_ROOT = os.path.dirname(os.path.abspath(__file__))
        
        # 1. INICIALIZACIÓN DE GROUNDING DINO (Float32 Puro)
        GD_CHECKPOINT = os.path.join(MODULE_ROOT, "gdino_checkpoints/groundingdino_swinb_cogcoor.pth")
        GD_CONFIG = os.path.join(MODULE_ROOT, "grounding_dino/groundingdino/config/GroundingDINO_SwinB_cfg.py")
        
        print(f"--> [MOTOR] Inicializando Buscador Semántico (DINO) en {self.device.upper()}.")
        self.model = load_model(model_config_path=GD_CONFIG, model_checkpoint_path=GD_CHECKPOINT, device=self.device)
        self.model = self.model.to(self.device) 
        self.model.eval() 

        self.transform_pipeline = T.Compose([
            T.RandomResize([800], max_size=1333),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        # 2. INICIALIZACIÓN DE SAM 2
        print(f"--> [MOTOR] Inicializando Perfilador Geométrico (SAM 2) en {self.device.upper()}.")
        
        # 🛡️ CORRECCIÓN TERMODINÁMICA: Activamos TF32 para acelerar multiplicaciones de matrices,
        # pero ELIMINAMOS el `autocast().__enter__()` global para no envenenar a DINO con BFloat16.
        if self.device == "cuda" and torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
                
        SAM2_CHECKPOINT = os.path.join(MODULE_ROOT, "checkpoints/sam2_hiera_large.pt") 
        SAM2_CONFIG = "configs/sam2/sam2_hiera_l.yaml" 
        
        self.sam2_model = build_sam2(SAM2_CONFIG, SAM2_CHECKPOINT, device=self.device)
        self.sam2_predictor = SAM2ImagePredictor(self.sam2_model)

    def extraer_cajas_crudas_de_imagen(self, frame_bgr, class_config):
        flat_prompt = " . ".join([name for cls in class_config.values() for name in cls["names"]])
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image_source = Image.fromarray(frame_rgb)
        h, w = frame_bgr.shape[:2]
        image_tensor, _ = self.transform_pipeline(image_source, None)

        # 🛡️ Ejecuta en Float32 nativo, el kernel MS Deform Attn de C++ no colapsará.
        with torch.inference_mode():
            boxes, confidences, phrases = predict(
                model=self.model, image=image_tensor, caption=flat_prompt,
                box_threshold=0.05, text_threshold=0.05, device=self.device
            )

        out_boxes, out_scores, out_class_ids = [], [], []
        if boxes.shape[0] > 0:
            boxes_abs = boxes * torch.Tensor([w, h, w, h])
            boxes_xyxy = box_convert(boxes=boxes_abs, in_fmt="cxcywh", out_fmt="xyxy")
            for j in range(boxes_xyxy.shape[0]):
                phrase = phrases[j].lower()
                detected_cls = None
                for cls_id, cls_data in class_config.items():
                    if any(k in phrase for k in cls_data["names"]):
                        detected_cls = int(cls_id)
                        break
                if detected_cls is not None:
                    x1, y1, x2, y2 = boxes_xyxy[j].tolist()
                    out_boxes.append([((x1+x2)/2)/w, ((y1+y2)/2)/h, (x2-x1)/w, (y2-y1)/h])
                    out_scores.append(confidences[j].item())
                    out_class_ids.append(detected_cls)
        return np.array(out_boxes), np.array(out_scores), np.array(out_class_ids)

    def extraer_embedding_semantico(self, frame_bgr):
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image_source = Image.fromarray(frame_rgb)
        image_tensor, _ = self.transform_pipeline(image_source, None)
        
        with torch.no_grad():
            image_tensor = image_tensor.to(self.device)
            samples = nested_tensor_from_tensor_list([image_tensor])
            
            features, _ = self.model.backbone(samples)
            
            top_features = features[-1].tensors
            global_embed = torch.mean(top_features, dim=(2, 3)).squeeze(0)
            global_embed = torch.nn.functional.normalize(global_embed, p=2, dim=0)
            
            vector_limpio = global_embed.detach().cpu().clone().numpy().astype(np.float32)
            del image_tensor, samples, features, top_features, global_embed
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        return vector_limpio

    def extraer_mascaras_sam2(self, frame_bgr, cajas_filtradas_xyxy):
        if len(cajas_filtradas_xyxy) == 0: 
            return []
            
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        
        # 🛡️ AISLAMIENTO DE PRECISIÓN: Encendemos BFloat16 SOLO para SAM 2
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            self.sam2_predictor.set_image(frame_rgb)
            input_boxes = np.array(cajas_filtradas_xyxy)
            
            masks, _, _ = self.sam2_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=input_boxes,
                multimask_output=False, 
            )
            
        return masks
