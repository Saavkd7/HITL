"""
1_sample_base_frames.py — Extrae frames BASE diversos de tus videos reales.
Estos frames serán el lienzo donde ControlNet inyectará agua sintética.

Estrategia: maximizar diversidad geométrica/iluminación para que el dataset
sintético cubra el espacio visual de tu dominio real.

USO:
    python 1_sample_base_frames.py \
        --videos_dir ./input_videos \
        --output_dir ./synthetic_factory/base_frames \
        --n_frames 200
"""
import os
import cv2
import sys
import argparse
import numpy as np
from pathlib import Path


def calidad_frame(frame: np.ndarray) -> dict:
    """Métricas para evaluar si un frame sirve como base de síntesis."""
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Diversidad estructural: laplaciano alto = mucho detalle
    laplacian = cv2.Laplacian(gray, cv2.CV_64F).var()

    # Suelo visible: tercio inferior debe tener varianza (no es cielo plano)
    bottom_third = gray[int(h * 0.6):, :]
    bottom_var   = float(np.var(bottom_third))

    # Brillo medio para descartar nocturno extremo
    mean_brightness = float(np.mean(gray))

    return {
        "laplacian":  float(laplacian),
        "bottom_var": bottom_var,
        "brightness": mean_brightness,
        "h": h, "w": w
    }


def frame_es_util(metricas: dict) -> bool:
    """Filtro: descarta frames sin estructura o demasiado oscuros."""
    if metricas["brightness"] < 30 or metricas["brightness"] > 240:
        return False
    if metricas["laplacian"] < 50:           # demasiado borroso
        return False
    if metricas["bottom_var"] < 200:         # suelo demasiado uniforme
        return False
    if metricas["h"] < 480 or metricas["w"] < 640:
        return False
    return True


def muestrear_video(video_path: str, n_objetivo: int) -> list:
    """Muestreo estratificado por buckets temporales + score de calidad."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  ⚠️ No se pudo abrir: {video_path}")
        return []

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < n_objetivo:
        n_objetivo = max(1, total // 30)

    bucket_size = total // n_objetivo
    seleccionados = []

    for i in range(n_objetivo):
        inicio = i * bucket_size
        fin    = (i + 1) * bucket_size

        best_score = -1
        best_frame = None

        # 5 muestras por bucket → quedarse con la de mayor calidad
        for idx in np.linspace(inicio, fin - 1, 5, dtype=int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if not ret:
                continue

            metricas = calidad_frame(frame)
            if not frame_es_util(metricas):
                continue

            # Score combinado: privilegia detalle estructural
            score = metricas["laplacian"] * 0.5 + metricas["bottom_var"] * 0.001

            if score > best_score:
                best_score = score
                best_frame = frame.copy()

        if best_frame is not None:
            seleccionados.append(best_frame)

    cap.release()
    return seleccionados


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos_dir",  required=True, help="Carpeta con videos .mp4")
    ap.add_argument("--output_dir",  required=True, help="Carpeta destino de frames")
    ap.add_argument("--n_frames",    type=int, default=200, help="Total objetivo")
    args = ap.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    videos = sorted([
        os.path.join(args.videos_dir, f)
        for f in os.listdir(args.videos_dir)
        if f.lower().endswith((".mp4", ".mov", ".avi", ".mkv"))
    ])

    if not videos:
        sys.exit(f"❌ No se encontraron videos en {args.videos_dir}")

    n_por_video = max(1, args.n_frames // len(videos))
    print(f"📹 {len(videos)} videos → ~{n_por_video} frames por video")

    contador = 0
    for vp in videos:
        print(f"\n🎬 Procesando: {os.path.basename(vp)}")
        frames = muestrear_video(vp, n_por_video)

        for f in frames:
            filename = f"base_{contador:05d}.jpg"
            cv2.imwrite(os.path.join(args.output_dir, filename), f,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            contador += 1

        print(f"   ✅ {len(frames)} frames extraídos")

    print(f"\n🏁 Total: {contador} frames base guardados en {args.output_dir}")


if __name__ == "__main__":
    main()
