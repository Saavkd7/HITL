"""
synth_image_generator.py — Generador puro de imágenes sintéticas con SDXL
==========================================================================
Genera 500 imágenes realistas de escenas de calle (Cosenza + urbano moderno)
con presencia variada de carros, personas y charcos.

⚠️ ESTE SCRIPT SOLO GENERA IMÁGENES. NO GENERA ETIQUETAS.
   Pásalas después por tu pipeline de GroundingDINO + SAM2 para etiquetar.

USO BÁSICO:
    python synth_image_generator.py

USO AVANZADO:
    python synth_image_generator.py \\
        --output_dir ./synth_images \\
        --n_images 500 \\
        --steps 30 \\
        --seed 42

Tiempo estimado en RTX 3060 Ti: ~6-8h para 500 imágenes a 30 steps.
"""
import os
import argparse
import random
import gc
from pathlib import Path

import torch
from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler
from diffusers.utils import logging as dlogs
dlogs.set_verbosity_error()


# ════════════════════════════════════════════════════════════════
#  BANCO DE PROMPTS — Diversidad controlada
# ════════════════════════════════════════════════════════════════
# Estructura: cada imagen combina aleatoriamente:
#   1. Escenario base (Cosenza/urbano moderno)
#   2. Composición (qué objetos aparecen)
#   3. Iluminación / clima
#   4. Modificadores de calidad
# ════════════════════════════════════════════════════════════════

ESCENARIOS = [
    # Cosenza / sur de Italia
    "narrow cobblestone street in Cosenza southern Italy, old stone buildings",
    "historic Italian town alley with cobblestones, weathered facades",
    "Calabria village street, ancient pavement, mediterranean architecture",
    "small Italian piazza with cobblestone ground, old buildings",
    "winding old town street with stone pavement, southern Italy",

    # Urbano moderno
    "modern urban street with asphalt road, contemporary buildings",
    "wide city avenue with smooth asphalt, urban environment",
    "downtown street with concrete sidewalks and asphalt road",
    "modern european city street, asphalt pavement, mixed architecture",
    "urban intersection with asphalt road and pedestrian crossing",
]

COMPOSICIONES = [
    # Mix completo (más probable)
    "with parked cars on both sides, several pedestrians walking, large rain puddles on the ground",
    "two cars driving slowly, a few people on the sidewalk, water puddles reflecting the surroundings",
    "one car in the foreground, pedestrians crossing the street, standing water on the pavement",
    "multiple cars and pedestrians, wet street after rain with several puddles",
    "cars parked along the curb, people walking by, scattered water puddles on cobblestones",

    # Variantes con menos elementos
    "with a few parked cars and a couple of pedestrians, puddles of water on the ground",
    "one car visible, two people walking, rainwater accumulated on the street",
    "pedestrians and a single vehicle, wet pavement with puddles",

    # Énfasis en agua (para reforzar la clase débil)
    "with large rain puddles reflecting buildings, a car and pedestrians in the background",
    "water puddle", "wet road", "standing water",
    "extensive water puddles on the wet street, with parked cars and people nearby",
    "deep rain puddles in the foreground, vehicles and pedestrians visible behind",
]

ILUMINACION = [
    "after heavy rain, overcast sky, soft diffused light",
    "early morning light, wet ground glistening",
    "late afternoon sunlight, long shadows on wet pavement",
    "cloudy day after rainfall, even ambient light",
    "golden hour lighting, reflections on wet surfaces",
    "midday natural light, wet ground from recent rain",
    "soft daylight, post-rain atmosphere",
]

CALIDAD = [
    "photorealistic, ultra detailed, 8k photography",
    "high quality photo, sharp focus, professional photography",
    "documentary photography style, realistic, detailed textures",
    "DSLR photo, natural colors, high resolution",
    "street photography, candid, realistic detail",
]

# Negative prompt: lo que NUNCA queremos
NEGATIVE_PROMPT = (
    "cartoon, illustration, painting, drawing, 3d render, cgi, anime, "
    "oversaturated, fake, plastic, low quality, blurry, distorted, "
    "deformed people, deformed cars, extra limbs, mutated, ugly, "
    "watermark, text, signature, frame, border, "
    "aerial view, bird eye view, top down view, drone shot, "
    "indoor, interior, close-up portrait, macro"
)


def construir_prompt(rng: random.Random) -> str:
    """Compone un prompt aleatorio combinando los bancos."""
    escenario   = rng.choice(ESCENARIOS)
    composicion = rng.choice(COMPOSICIONES)
    iluminacion = rng.choice(ILUMINACION)
    calidad     = rng.choice(CALIDAD)

    return f"{escenario}, {composicion}, {iluminacion}, {calidad}"


# ════════════════════════════════════════════════════════════════
#  PIPELINE
# ════════════════════════════════════════════════════════════════
def cargar_sdxl(device: str = "cuda"):
    """Carga SDXL base. Optimizaciones para 8GB VRAM."""
    print("🔧 Cargando SDXL base (esto tarda la primera vez, ~7GB descarga)...")

    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
    )

    # Scheduler más rápido y estable
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

    # Optimizaciones críticas para 8GB
    pipe.enable_model_cpu_offload()
    pipe.enable_vae_slicing()
    pipe.enable_vae_tiling()

    try:
        pipe.enable_xformers_memory_efficient_attention()
        print("   ✅ xformers activado")
    except Exception:
        print("   ⚠️  xformers no disponible, usando atención estándar")

    return pipe


def generar_imagen(pipe, prompt: str, seed: int, steps: int = 30,
                   width: int = 1024, height: int = 1024):
    """Una generación. Width/Height múltiplos de 8 para SDXL."""
    generator = torch.Generator(device="cuda").manual_seed(seed)

    out = pipe(
        prompt=prompt,
        negative_prompt=NEGATIVE_PROMPT,
        num_inference_steps=steps,
        guidance_scale=7.5,
        width=width,
        height=height,
        generator=generator,
    ).images[0]

    return out


# ════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", default="./synth_images",
                    help="Carpeta destino de imágenes")
    ap.add_argument("--n_images",   type=int, default=500,
                    help="Total de imágenes a generar")
    ap.add_argument("--steps",      type=int, default=30,
                    help="Pasos de inferencia (25-40 razonable)")
    ap.add_argument("--seed",       type=int, default=42,
                    help="Semilla maestra (cada imagen usa seed+i)")
    ap.add_argument("--width",      type=int, default=1024)
    ap.add_argument("--height",     type=int, default=1024)
    ap.add_argument("--resume",     action="store_true",
                    help="Continuar desde donde se quedó si ya existen imágenes")
    args = ap.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Resume: detectar último índice generado ──────────────────
    inicio = 0
    if args.resume:
        existentes = sorted(output_dir.glob("synth_*.jpg"))
        if existentes:
            ultimo = existentes[-1].stem
            try:
                inicio = int(ultimo.split("_")[1]) + 1
                print(f"📂 Resume detectado: continuando desde imagen #{inicio}")
            except (IndexError, ValueError):
                inicio = 0

    if inicio >= args.n_images:
        print(f"✅ Ya tienes {inicio} imágenes (≥ objetivo de {args.n_images}). Nada que hacer.")
        return

    # ── Cargar SDXL ──────────────────────────────────────────────
    pipe = cargar_sdxl()
    rng  = random.Random(args.seed)

    # Avanzar el RNG si estamos haciendo resume
    for _ in range(inicio):
        rng.choice(ESCENARIOS); rng.choice(COMPOSICIONES)
        rng.choice(ILUMINACION); rng.choice(CALIDAD)

    print(f"\n🎨 Generando {args.n_images - inicio} imágenes "
          f"({inicio} → {args.n_images - 1}) en {args.width}x{args.height}")
    print(f"   Pasos: {args.steps} | Output: {output_dir}\n")

    fallos = 0

    for i in range(inicio, args.n_images):
        prompt = construir_prompt(rng)
        seed_i = args.seed + i

        try:
            img = generar_imagen(
                pipe, prompt, seed_i,
                steps=args.steps,
                width=args.width,
                height=args.height,
            )

            filename = output_dir / f"synth_{i:05d}.jpg"
            img.save(filename, quality=92)
            print(f"  ✅ [{i+1}/{args.n_images}] {filename.name}")

            # Limpieza periódica de memoria
            if (i + 1) % 5 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        except torch.cuda.OutOfMemoryError:
            print(f"  ⚠️  OOM en imagen {i}, limpiando y reintentando una vez...")
            torch.cuda.empty_cache()
            gc.collect()
            try:
                img = generar_imagen(pipe, prompt, seed_i, steps=args.steps,
                                     width=args.width, height=args.height)
                filename = output_dir / f"synth_{i:05d}.jpg"
                img.save(filename, quality=92)
                print(f"  ✅ [{i+1}/{args.n_images}] recuperado: {filename.name}")
            except Exception as e:
                fallos += 1
                print(f"  ❌ Fallo definitivo en imagen {i}: {e}")
        except Exception as e:
            fallos += 1
            print(f"  ❌ Error en imagen {i}: {e}")

    print("\n" + "="*60)
    print(f"🏁 GENERACIÓN COMPLETA")
    print(f"   Total objetivo:   {args.n_images}")
    print(f"   Fallos:           {fallos}")
    print(f"   Directorio:       {output_dir.resolve()}")
    print("="*60)
    print("\n🔜 SIGUIENTE PASO:")
    print(f"   Pasa estas imágenes por tu Framework.py para que GroundingDINO")
    print(f"   las etiquete:")
    print(f"   python Framework.py {output_dir.resolve()}")


if __name__ == "__main__":
    main()
