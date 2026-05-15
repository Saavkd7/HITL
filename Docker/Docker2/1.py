"""
synth_image_generator.py — Generador SDXL optimizado para 8GB VRAM
==========================================================================
ESTE SCRIPT SOLO GENERA IMÁGENES. NO GENERA ETIQUETAS.

OPTIMIZACIONES PARA 8GB GPU:
  - Resolución 768x768 por defecto (más segura que 1024)
  - sequential_cpu_offload (más agresivo que model_cpu_offload)
  - VAE en slicing + tiling
  - Limpieza de memoria entre cada imagen
  - PYTORCH_CUDA_ALLOC_CONF para evitar fragmentación

USO:
    # ANTES de correr, libera VRAM ocupada por otros procesos:
    nvidia-smi               # ver qué procesos hay
    sudo pkill -9 python     # matar todos los python zombies

    python synth_image_generator.py --n_images 10 --output_dir ./test_synth

Si sigue dando OOM, baja resolución:
    python synth_image_generator.py --width 512 --height 512
"""
import os

# ════════════════════════════════════════════════════════════════
#  CRÍTICO: configurar antes de importar torch
#  expandable_segments evita fragmentación que causa OOMs falsos
# ════════════════════════════════════════════════════════════════
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import argparse
import random
import gc
from pathlib import Path

import torch
from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler
from diffusers.utils import logging as dlogs
dlogs.set_verbosity_error()


# ════════════════════════════════════════════════════════════════
#  BANCO DE PROMPTS
# ════════════════════════════════════════════════════════════════
ESCENARIOS = [
    "narrow cobblestone street in Cosenza Italy, old stone buildings",
    "historic Italian town alley with cobblestones, weathered facades",
    "Calabria village street, ancient pavement",
    "small Italian piazza with cobblestone ground",
    "winding old town street with stone pavement",
    "modern urban street with asphalt road, contemporary buildings",
    "wide city avenue with smooth asphalt",
    "downtown street with concrete sidewalks",
    "modern european city street, asphalt pavement",
    "urban intersection with asphalt road",
]

COMPOSICIONES = [
    "with parked cars, several pedestrians walking, large rain puddles",
    "two cars driving slowly, people on the sidewalk, water puddles reflecting",
    "one car in foreground, pedestrians crossing, standing water",
    "multiple cars and pedestrians, wet street with puddles",
    "cars parked along curb, people walking, scattered water puddles",
    "a few parked cars and a couple of pedestrians, puddles on the ground",
    "one car visible, two people walking, rainwater on the street",
    "pedestrians and a single vehicle, wet pavement with puddles",
    "large rain puddles reflecting buildings, car and pedestrians",
    "extensive water puddles, parked cars and people nearby",
    "deep rain puddles in foreground, vehicles and pedestrians behind",
]

ILUMINACION = [
    "after heavy rain, overcast sky, soft light",
    "early morning light, wet ground glistening",
    "late afternoon sunlight, long shadows on wet pavement",
    "cloudy day after rainfall, even ambient light",
    "golden hour, reflections on wet surfaces",
    "midday natural light, wet ground from recent rain",
    "soft daylight, post-rain atmosphere",
]

CALIDAD = [
    "photorealistic, ultra detailed",
    "high quality photo, sharp focus",
    "documentary photography, realistic",
    "DSLR photo, natural colors",
    "street photography, candid, realistic",
]

NEGATIVE_PROMPT = (
    "cartoon, illustration, painting, 3d render, cgi, anime, "
    "oversaturated, fake, low quality, blurry, distorted, "
    "deformed people, deformed cars, mutated, "
    "watermark, text, signature, frame, "
    "aerial view, top down view, drone shot, "
    "indoor, close-up portrait"
)


def construir_prompt(rng: random.Random) -> str:
    return ", ".join([
        rng.choice(ESCENARIOS),
        rng.choice(COMPOSICIONES),
        rng.choice(ILUMINACION),
        rng.choice(CALIDAD),
    ])


# ════════════════════════════════════════════════════════════════
#  PIPELINE — modo memoria agresiva
# ════════════════════════════════════════════════════════════════
def cargar_sdxl():
    """SDXL con offload agresivo. Lento pero cabe en 8GB."""
    print("🔧 Cargando SDXL base (modo memoria ajustada)...")

    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
    )

    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

    # ── OPTIMIZACIONES AGRESIVAS PARA 8GB ──────────────────────
    # sequential_cpu_offload mueve modelos a CPU entre llamadas
    # Más lento pero usa ~3GB en lugar de ~6GB
    pipe.enable_sequential_cpu_offload()

    # VAE en modo memoria ahorrativa (API nueva)
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()

    try:
        pipe.enable_xformers_memory_efficient_attention()
        print("   ✅ xformers activado")
    except Exception:
        print("   ⚠️  xformers no disponible")

    print("   ✅ sequential_cpu_offload activado (más lento, menos VRAM)\n")
    return pipe


def generar_imagen(pipe, prompt: str, seed: int, steps: int,
                   width: int, height: int):
    """Una imagen. Generator en CPU porque con sequential_offload el device varía."""
    generator = torch.Generator(device="cpu").manual_seed(seed)

    out = pipe(
        prompt=prompt,
        negative_prompt=NEGATIVE_PROMPT,
        num_inference_steps=steps,
        guidance_scale=7.0,
        width=width,
        height=height,
        generator=generator,
    ).images[0]

    return out


def limpiar_memoria():
    """Limpieza agresiva entre imágenes."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def diagnosticar_vram():
    """Imprime estado de VRAM al arrancar."""
    if not torch.cuda.is_available():
        print("⚠️  CUDA no disponible")
        return

    free, total = torch.cuda.mem_get_info()
    free_gb  = free  / 1024**3
    total_gb = total / 1024**3
    usado_gb = total_gb - free_gb

    print(f"💾 VRAM: {free_gb:.2f} GB libres / {total_gb:.2f} GB total "
          f"({usado_gb:.2f} GB ya en uso)")

    if free_gb < 5.0:
        print("   ⚠️  VRAM libre baja. Recomendado:")
        print("       1. Cierra otras apps GPU (browser, jupyter, etc.)")
        print("       2. nvidia-smi → identifica procesos")
        print("       3. sudo pkill -9 python  (libera python zombies)")
        print()


# ════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", default="./synth_images")
    ap.add_argument("--n_images",   type=int, default=500)
    ap.add_argument("--steps",      type=int, default=28)
    ap.add_argument("--seed",       type=int, default=42)
    ap.add_argument("--width",      type=int, default=768,
                    help="768 recomendado para 8GB, 512 si sigue OOM, 1024 si tienes 12GB+")
    ap.add_argument("--height",     type=int, default=768)
    ap.add_argument("--resume",     action="store_true")
    args = ap.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    diagnosticar_vram()

    # Resume
    inicio = 0
    if args.resume:
        existentes = sorted(output_dir.glob("synth_*.jpg"))
        if existentes:
            ultimo = existentes[-1].stem
            try:
                inicio = int(ultimo.split("_")[1]) + 1
                print(f"📂 Resume: continuando desde imagen #{inicio}")
            except (IndexError, ValueError):
                inicio = 0

    if inicio >= args.n_images:
        print(f"✅ Ya tienes {inicio} imágenes. Nada que hacer.")
        return

    pipe = cargar_sdxl()
    rng  = random.Random(args.seed)

    # Avanzar RNG al punto correcto si hay resume
    for _ in range(inicio):
        construir_prompt(rng)

    print(f"🎨 Generando {args.n_images - inicio} imágenes "
          f"a {args.width}x{args.height} con {args.steps} steps")
    print(f"   Output: {output_dir}\n")

    fallos = 0

    for i in range(inicio, args.n_images):
        prompt = construir_prompt(rng)
        seed_i = args.seed + i

        try:
            limpiar_memoria()

            img = generar_imagen(
                pipe, prompt, seed_i,
                steps=args.steps,
                width=args.width,
                height=args.height,
            )

            filename = output_dir / f"synth_{i:05d}.jpg"
            img.save(filename, quality=92)
            print(f"  ✅ [{i+1}/{args.n_images}] {filename.name}")

        except torch.cuda.OutOfMemoryError as e:
            fallos += 1
            print(f"  ❌ OOM imagen {i}. Liberando memoria...")
            limpiar_memoria()
            if fallos == 1:
                print(f"     💡 Si los OOMs persisten, baja resolución:")
                print(f"        python {Path(__file__).name} --width 512 --height 512")
        except Exception as e:
            fallos += 1
            print(f"  ❌ Error imagen {i}: {type(e).__name__}: {e}")

    print("\n" + "="*60)
    print(f"🏁 GENERACIÓN COMPLETA")
    print(f"   Imágenes generadas: {args.n_images - inicio - fallos}")
    print(f"   Fallos:             {fallos}")
    print(f"   Directorio:         {output_dir.resolve()}")
    print("="*60)

    if fallos < (args.n_images - inicio):
        print(f"\n🔜 SIGUIENTE PASO:")
        print(f"   python Framework.py {output_dir.resolve()}")


if __name__ == "__main__":
    main()
