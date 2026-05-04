import os
import cv2
import torch
import torchvision.ops as ops
from torchvision.ops import box_convert
import numpy as np
from PIL import Image # ➕ NUEVO: Requerido para manipular imágenes en memoria
import groundingdino.datasets.transforms as T
from groundingdino.util.inference import load_model, predict

DEFAULT_CLASS_CONFIG = {
    0: {
        "names": ["person", "man", "woman"],
        "conf": 0.15, "nms": 0.60, "max_area": 0.15, "min_y": 0.0, "max_y": 1.0
    },
    1: {
        "names": ["car", "one vehicle", "truck", "bus" , "taxi"],
        "conf": 0.30, "nms": 0.40, "max_area": 0.60, "min_y": 0.0, "max_y": 0.85
    }
}

class GroundingDINOMotor:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        MODULE_ROOT = os.path.dirname(os.path.abspath(__file__))
        GD_CHECKPOINT = "/app/gdino_checkpoints/groundingdino_swinb_cogcoor.pth"
        GD_CONFIG = "/app/GroundingDINO/groundingdino/config/GroundingDINO_SwinB_cfg.py"
        
        print(f"--> [MOTOR] Inicializando Física en {self.device.upper()}.")
        try:
            self.model = load_model(model_config_path=GD_CONFIG, model_checkpoint_path=GD_CHECKPOINT, device=self.device)
        except Exception as e:
            print(f"❌ Error: {e}")
            raise

        # ➕ NUEVO: Pre-compilamos el pipeline de transformación matricial de DINO
        self.transform_pipeline = T.Compose([
            T.RandomResize([800], max_size=1333),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def extraer_cajas_crudas_de_imagen(self, frame_bgr, class_config):
        """Fase 1: Extracción Ultra-Rápida 100% en RAM. Cero I/O de disco."""
        flat_prompt = " . ".join([name for cls in class_config.values() for name in cls["names"]])
        
        # 1. Transmutación de color (OpenCV usa BGR, PyTorch espera RGB)
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        
        # 2. Encapsulación virtual (creamos la imagen en RAM, no en disco)
        image_source = Image.fromarray(frame_rgb)
        h, w = frame_bgr.shape[:2]

        # 3. Transformación matemática a Tensor normalizado
        image_tensor, _ = self.transform_pipeline(image_source, None)

        # 4. Inferencia en VRAM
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

    # He eliminado run_labeling porque es código muerto. Nuestro Orquestador es superior.
    # def run_labeling(self, input_dir, output_dir, class_config):

    #     """Fase 2: Ejecución masiva aplicando la Jaula Física 1:1 original."""

    #     print(f"--> [FÁBRICA] Procesando {len(os.listdir(input_dir))} frames...")

    #     os.makedirs(output_dir, exist_ok=True)

    #     flat_prompt = " . ".join([name for cls in class_config.values() for name in cls["names"]])

    #     files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    #     count_ok = 0

        

    #     for image_name in files:

    #         image_path = os.path.join(input_dir, image_name)

    #         try: image_source, image_tensor = load_image(image_path)

    #         except: continue



    #         h, w, _ = image_source.shape

    #         img_viz = cv2.imread(image_path)

    #         boxes, confidences, phrases = predict(

    #             model=self.model, image=image_tensor, caption=flat_prompt,

    #             box_threshold=0.05, text_threshold=0.05, device=self.device

    #         )

    #         if boxes.shape[0] == 0: continue



    #         boxes_abs = boxes * torch.Tensor([w, h, w, h])

    #         boxes_xyxy = box_convert(boxes=boxes_abs, in_fmt="cxcywh", out_fmt="xyxy")

    #         class_boxes_dict = {cls_id: [] for cls_id in class_config.keys()}

    #         class_conf_dict = {cls_id: [] for cls_id in class_config.keys()}



    #         for j in range(boxes_xyxy.shape[0]):

    #             conf, phrase = confidences[j].item(), phrases[j].lower()

    #             detected_cls = next((int(c) for c, d in class_config.items() if any(k in phrase for k in d["names"])), None)

    #             if detected_cls is None: continue



    #             config = class_config[detected_cls]

    #             if conf < config["conf"]: continue

                

    #             x1, y1, x2, y2 = boxes_xyxy[j]

    #             if ((x2-x1)/w * (y2-y1)/h) > config["max_area"] or not (config["min_y"] <= ((y1+y2)/2)/h <= config["max_y"]): continue



    #             class_boxes_dict[detected_cls].append(boxes_xyxy[j].tolist())

    #             class_conf_dict[detected_cls].append(conf)



    #         yolo_lines = []

    #         for cls_id in class_config.keys():

    #             if not class_boxes_dict[cls_id]: continue

    #             keep_indices = ops.nms(torch.tensor(class_boxes_dict[cls_id], dtype=torch.float32), 

    #                                    torch.tensor(class_conf_dict[cls_id], dtype=torch.float32), 

    #                                    class_config[cls_id]["nms"])

    #             for i in keep_indices.tolist():

    #                 x1, y1, x2, y2 = class_boxes_dict[cls_id][i]

    #                 f_conf = class_conf_dict[cls_id][i]

    #                 xc, yc, bw, bh = max(0, min(1, ((x1+x2)/2)/w)), max(0, min(1, ((y1+y2)/2)/h)), max(0, min(1, (x2-x1)/w)), max(0, min(1, (y2-y1)/h))

    #                 yolo_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

    #                 color = ((cls_id*50)%255, (cls_id*50+100)%255, (cls_id*50+200)%255)

    #                 cv2.rectangle(img_viz, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)

    #                 cv2.putText(img_viz, f"ID:{cls_id} {f_conf:.2f}", (int(x1), int(y1)-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)



    #         if yolo_lines:

    #             base = os.path.splitext(image_name)[0]

    #             with open(os.path.join(output_dir, f"{base}.txt"), 'w') as f: f.write("\n".join(yolo_lines))

    #             cv2.imwrite(os.path.join(output_dir, f"{base}_annotated.jpg"), img_viz)

    #             count_ok += 1

    #     print(f"✅ [FÁBRICA] {count_ok} frames exportados.")
    
 
