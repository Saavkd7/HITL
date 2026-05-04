import sys  
import os
import cv2
import torch
import torchvision.ops as ops
from torchvision.ops import box_convert
import numpy as np
from PIL import Image 

# 1. Primero configuramos la ruta para que Python sepa dónde buscar
sys.path.append('/home/kevin/Documents/Grounded-SAM-2')

# 2. Ahora sí, importamos lo que vive dentro de esa carpeta
import grounding_dino.groundingdino.datasets.transforms as T 
from grounding_dino.groundingdino.util.inference import load_model, predict
from grounding_dino.groundingdino.util.misc import nested_tensor_from_tensor_list

# El cerebro de segmentación de fluidos y sólidos
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

os.environ["TRANSFORMERS_OFFLINE"] = "1"
DEFAULT_CLASS_CONFIG = {
    0: {
        "names": ["pedestrian", "person walking on street", "human standing"],
        "conf": 0.35, "nms": 0.40, "max_area": 0.15, "min_y": 0.15, "max_y": 1.0 
        # (Subimos el min_y para ignorar a la gente en los puentes lejanos)
    },
    1: {
        "names": ["car", "truck", "bus", "vehicle"],
        "conf": 0.35, "nms": 0.40, "max_area": 0.70, "min_y": 0.0, "max_y": 0.90
    },
    2: {
        # CLASE 2: SOLO ANOMALÍAS LOCALES (Baches con agua)
        "names": ["liquid water puddle", "small puddle", "standing water"],
        "conf": 0.35, "nms": 0.40, "max_area": 0.40, "min_y": 0.3, "max_y": 1.0,
        "max_solidity": 0.88  # Filtro ESTRICTO activado. Destruye calles falsas.
    },
    #3: {
    #    # CLASE 3: INUNDACIONES MASIVAS (Ríos, Vados)
    #    "names": ["flooded road", "turbulent flood water", "splashing white water", "massive flood"],
    #    "conf": 0.25, "nms": 0.40, "max_area": 1.00, "min_y": 0.0, "max_y": 1.0,
    #    "max_solidity": 1.00  # Filtro APAGADO. Permite masas gigantes de agua rectangulares.
    #}
}

class GroundingDINOMotor:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        MODULE_ROOT = "/home/kevin/Documents/Grounded-SAM-2"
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
        print(f"--> [MOTOR] Inicializando Perfilador Geométrico (SAM 2.1) en {self.device.upper()}.")
        
        # Rutas absolutas para que no haya pérdida
        # MODULE_ROOT es /home/kevin/Documents/Grounded-SAM-2/ según tu log
        CHECKPOINT = os.path.join(MODULE_ROOT, "checkpoints/sam2.1_hiera_large.pt")
        
        # 📂 Forzamos la ruta de la carpeta de configs
        # Según tu 'ls', están en sam2/configs/sam2.1/ dentro de Grounded-SAM-2
        CONFIG_DIR = os.path.join(MODULE_ROOT, "sam2/configs/sam2.1")
        CONFIG_NAME = "sam2.1_hiera_l" # Sin el .yaml

        from hydra import initialize_config_dir, compose

        try:
            # 1. Reiniciamos Hydra apuntando a tu carpeta real de Documentos
            import hydra
            hydra.core.global_hydra.GlobalHydra.instance().clear()
            
            with initialize_config_dir(config_dir=CONFIG_DIR, job_name="sam2"):
                # Cargamos la arquitectura
                self.sam2_model = build_sam2(CONFIG_NAME, None, device=self.device)
            
            # 2. Carga de pesos manual con strict=False (para ignorar lo de video)
            sd = torch.load(CHECKPOINT, map_location=self.device)
            if "model" in sd: sd = sd["model"]
            
            self.sam2_model.load_state_dict(sd, strict=False)
            print("✅ SAM 2.1 cargado con éxito forzando ruta de configuración.")

        except Exception as e:
            print(f"❌ Falló la carga manual: {e}")
            # Último recurso: intentar el nombre que Hydra espera internamente
            self.sam2_model = build_sam2("sam2.1_hiera_l.yaml", CHECKPOINT, device=self.device)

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

    def extraer_mascaras_sam2(self, frame_bgr, cajas_filtradas_xyxy, puntos_hibridos=None, etiquetas_puntos=None):
        if len(cajas_filtradas_xyxy) == 0: 
            return []
            
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        
        # 🛡️ Conversión de tensores híbridos con blindaje de dimensionalidad nula
        input_boxes = np.array(cajas_filtradas_xyxy)
        
        # Solo inyectamos puntos si la lista existe y NO está vacía
        if puntos_hibridos and len(puntos_hibridos) > 0:
            input_points = np.array(puntos_hibridos)
            input_labels = np.array(etiquetas_puntos)
        else:
            input_points = None
            input_labels = None
        
        # 🛡️ AISLAMIENTO DE PRECISIÓN: Encendemos BFloat16 SOLO para SAM 2
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            self.sam2_predictor.set_image(frame_rgb)
            
            masks, _, _ = self.sam2_predictor.predict(
                point_coords=input_points,
                point_labels=input_labels,
                box=input_boxes,
                multimask_output=False, 
            )
            
        return masks
        
