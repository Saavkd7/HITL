"""
2_synth_water_controlnet.py — Inyecta charcos sintéticos en frames REALES
==========================================================================
Usa Stable Diffusion 1.5 Inpaint + ControlNet Canny para añadir agua
respetando la geometría del frame original.

🎯 LA CLAVE: La máscara de inpainting ES la etiqueta YOLO-seg.
            CERO dependencia de DINO+SAM2 para etiquetar el agua sintética.

PIPELINE:
  Frame real → Canny edges → ControlNet
                    +
            Máscara aleatoria en el suelo → SD Inpaint
                    ↓
            Frame con charco + label YOLO

USO:
    python 2_synth_water_controlnet.py \
        --frames_dir   ./synthetic_factory/base_frames \
        --output_dir   ./synthetic_factory/synth_water \
        --n_per_frame  3
"""
import os
import cv2
import argparse
import random
import numpy as np
from pathlib import Path
from PIL import Image

import torch
from diffusers import StableDiffusionControlNetInpaintPipeline, ControlNetModel
from diffusers.utils import logging as dlogs
dlogs.set_verbosity_error()


# ─────────────────────────────────────────────────────────────────
#  Prompts variados → diversidad visual del agua sintética
# ─────────────────────────────────────────────────────────────────
PROMPTS_AGUA = [
    "a realistic water puddle on the ground, reflecting surroundings, photorealistic, detailed",
    "shallow rainwater puddle on cobblestone, mirror reflection, urban setting, 4k",
    "wet street with standing water, realistic reflections, daylight, ultra detailed",
    "irregular water puddle on pavement, sky reflection, photo realistic, sharp focus",
    "muddy water puddle after rain, urban ground, realistic texture, high detail",
    "small water accumulation on asphalt, glossy surface, natural lighting, photorealistic"
]

NEGATIVE_PROMPT = (
    "cartoon, painting, drawing, illustration, 3d render, cgi, "
    "people, person, human, car, vehicle, animal, "
    "low quality, blurry, distorted, oversaturated, fake"
)

WATER_CLASS_ID = 2


# ─────────────────────────────────────────────────────────────────
#  Generador de máscaras de charco con forma natural
# ─────────────────────────────────────────────────────────────────
def generar_mascara_charco(h: int, w: int) -> np.ndarray:
    """
    Genera una máscara binaria con forma irregular tipo charco.
    Restricción: solo en el tercio inferior (zona suelo plausible).
    """
    mask = np.zeros((h, w), dtype=np.uint8)

    # Posición central del charco (en el suelo)
    cy = random.randint(int(h * 0.55), int(h * 0.85))
    cx = random.randint(int(w * 0.15), int(w * 0.85))

    # Tamaño aleatorio
    radio_base = random.randint(int(min(h, w) * 0.06), int(min(h, w) * 0.20))

    # Generar polígono irregular alrededor del centro
    n_vertices = random.randint(8, 16)
    angulos    = np.linspace(0, 2 * np.pi, n_vertices, endpoint=False)
    puntos = []

    for ang in angulos:
        # Radio variable por vértice → forma orgánica
        r_jitter = radio_base * random.uniform(0.6, 1.4)
        # Charcos son más anchos que altos (perspectiva del suelo)
        x = int(cx + r_jitter * np.cos(ang) * 1.4)
        y = int(cy + r_jitter * np.sin(ang) * 0.7)
        x = max(5, min(w - 5, x))
        y = max(5, min(h - 5, y))
        puntos.append([x, y])

    puntos = np.array(puntos, dtype=np.int32)
    cv2.fillPoly(mask, [puntos], 255)

    # Suavizar bordes para que ControlNet integre mejor
    mask = cv2.GaussianBlur(mask, (15, 15), 0)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    return mask


def mascara_a_yolo_polygon(mask: np.ndarray, cls_id: int) -> str:
    """Convierte máscara binaria en línea YOLO-seg normalizada."""
    h, w = mask.shape[:2]
    contornos, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return None

    cnt = max(contornos, key=cv2.contourArea)
    if cv2.contourArea(cnt) < 100:
        return None

    # Simplificar polígono para que YOLO no se atragante con miles de puntos
    epsilon = 0.002 * cv2.arcLength(cnt, True)
    cnt = cv2.approxPolyDP(cnt, epsilon, True)

    if len(cnt) < 3:
        return None

    pts = cnt.flatten().astype(float)
    pts[0::2] /= w
    pts[1::2] /= h
    coords = " ".join(f"{v:.6f}" for v in pts)
    return f"{cls_id} {coords}"


# ─────────────────────────────────────────────────────────────────
#  Pipeline de inferencia
# ─────────────────────────────────────────────────────────────────
def cargar_pipeline(device: str = "cuda"):
    """ControlNet Canny + SD 1.5 Inpaint. Optimizado para 8GB VRAM."""
    print("🔧 Cargando ControlNet Canny...")
    controlnet = ControlNetModel.from_pretrained(
        "lllyasviel/control_v11p_sd15_canny",
        torch_dtype=torch.float16
    )

    print("🔧 Cargando SD 1.5 Inpaint...")
    pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
        "runwayml/stable-diffusion-inpainting",
        controlnet=controlnet,
        torch_dtype=torch.float16,
        safety_checker=None,
        requires_safety_checker=False
    )

    # Optimizaciones para 8GB
    pipe.enable_model_cpu_offload()
    try:
        pipe.enable_xformers_memory_efficient_attention()
        print("   ✅ xformers activado")
    except Exception:
        print("   ⚠️ xformers no disponible, usando atención estándar")

    pipe.scheduler.set_timesteps(25)
    return pipe


def procesar_frame(pipe, frame_bgr: np.ndarray, prompt: str, mask: np.ndarray,
                   inference_steps: int = 25, cn_strength: float = 0.85):
    """Ejecuta inpainting con guía de ControlNet Canny."""
    h, w = frame_bgr.shape[:2]

    # SD 1.5 funciona mejor con resoluciones múltiplo de 8 cercanas a 512-768
    target_w = 768 if w >= h else 512
    target_h = int(h * (target_w / w))
    target_h = (target_h // 8) * 8
    target_w = (target_w // 8) * 8

    frame_resized = cv2.resize(frame_bgr, (target_w, target_h))
    mask_resized  = cv2.resize(mask,        (target_w, target_h),
                               interpolation=cv2.INTER_NEAREST)

    # Canny edges para ControlNet
    canny = cv2.Canny(frame_resized, 100, 200)
    canny = cv2.cvtColor(canny, cv2.COLOR_GRAY2RGB)

    # Convertir a PIL RGB
    frame_pil = Image.fromarray(cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB))
    mask_pil  = Image.fromarray(mask_resized)
    canny_pil = Image.fromarray(canny)

    out = pipe(
        prompt=prompt,
        negative_prompt=NEGATIVE_PROMPT,
        image=frame_pil,
        mask_image=mask_pil,
        control_image=canny_pil,
        num_inference_steps=inference_steps,
        controlnet_conditioning_scale=cn_strength,
        strength=0.99,                   # inpaint agresivo en la zona
        guidance_scale=7.5
    ).images[0]

    # Volver a tamaño original
    out_bgr = cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)
    out_bgr = cv2.resize(out_bgr, (w, h))

    return out_bgr


# ─────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames_dir",   required=True, help="Frames base del Script 1")
    ap.add_argument("--output_dir",   required=True, help="Destino del dataset sintético")
    ap.add_argument("--n_per_frame",  type=int, default=3, help="Variantes por frame base")
    ap.add_argument("--seed",         type=int, default=42)
    ap.add_argument("--steps",        type=int, default=25)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_images = Path(args.output_dir) / "images"
    out_labels = Path(args.output_dir) / "labels"
    out_viz    = Path(args.output_dir) / "annotated"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)
    out_viz.mkdir(parents=True, exist_ok=True)

    frames = sorted([
        os.path.join(args.frames_dir, f)
        for f in os.listdir(args.frames_dir)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ])

    if not frames:
        raise SystemExit(f"❌ Sin frames en {args.frames_dir}. Corre primero el Script 1.")

    pipe = cargar_pipeline()

    total = 0
    fallos = 0

    for i, fp in enumerate(frames):
        frame = cv2.imread(fp)
        if frame is None:
            continue

        for variante in range(args.n_per_frame):
            try:
                h, w = frame.shape[:2]
                mask = generar_mascara_charco(h, w)

                # Saltar si la máscara es trivialmente pequeña
                if mask.sum() < 5000:
                    continue

                prompt = random.choice(PROMPTS_AGUA)

                out = procesar_frame(pipe, frame, prompt, mask, args.steps)

                # ── Guardar imagen + label + visualización ──
                stem    = f"synth_{i:05d}_v{variante:02d}"
                img_p   = out_images / f"{stem}.jpg"
                lbl_p   = out_labels / f"{stem}.txt"
                viz_p   = out_viz    / f"{stem}_viz.jpg"

                cv2.imwrite(str(img_p), out, [cv2.IMWRITE_JPEG_QUALITY, 95])

                yolo_line = mascara_a_yolo_polygon(mask, WATER_CLASS_ID)
                if yolo_line:
                    with open(lbl_p, "w") as f_lbl:
                        f_lbl.write(yolo_line)
                else:
                    fallos += 1
                    continue

                # Visualización con contorno verde sobre la imagen sintética
                viz = out.copy()
                contornos, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(viz, contornos, -1, (0, 255, 0), 3)
                cv2.imwrite(str(viz_p), viz, [cv2.IMWRITE_JPEG_QUALITY, 90])

                total += 1
                print(f"  ✅ [{total}] {stem}")

                if total % 5 == 0 and torch.cuda.is_available():
                    torch.cuda.empty_cache()

            except Exception as e:
                fallos += 1
                print(f"  ⚠️ Fallo en {fp} v{variante}: {e}")

    print(f"\n🏁 Generadas {total} imágenes sintéticas | {fallos} fallos")


if __name__ == "__main__":
    main()
