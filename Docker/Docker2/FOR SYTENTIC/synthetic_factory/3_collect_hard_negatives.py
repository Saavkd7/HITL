"""
3_collect_hard_negatives.py — Cosecha NEGATIVOS DUROS
======================================================
Un "hard negative" es un frame donde el modelo TENDRÍA que decir "no hay agua"
pero está propenso a equivocarse: asfalto mojado, sombras oscuras, manchas
de aceite, pintura de carriles, plástico brillante, etc.

ESTRATEGIA — usamos tu propio pipeline contra sí mismo:
  1. Pasamos frames del video por water_proposer.proponer()
  2. Si propone una región PERO el fusion score < threshold → HARD NEGATIVE
  3. Guardamos el frame en el dataset SIN etiqueta de agua
     (las etiquetas de car/person se mantienen si existen)

Estos frames enseñan al YOLO: "esto se parece a agua pero NO LO ES".

USO:
    python 3_collect_hard_negatives.py \
        --videos_dir   ./input_videos \
        --output_dir   ./synthetic_factory/hard_negatives \
        --max_per_video 80
"""
import os
import cv2
import sys
import argparse
import numpy as np
from pathlib import Path

# Importar el proposer del proyecto principal
sys.path.append(os.path.abspath(".."))
sys.path.append(os.path.abspath("."))
try:
    from water_proposer import WaterVisualProposer, WaterScoreFusion
except ImportError:
    raise SystemExit(
        "❌ Coloca water_proposer.py en el mismo directorio o ajusta sys.path."
    )

# Reusamos la lógica de score visual del backend
try:
    import new as backend_dino
    USE_DINO_SCORE = True
except ImportError:
    USE_DINO_SCORE = False
    print("⚠️ new.py no disponible — usando solo score_visual_aproximado.")


def score_visual_aproximado(frame_bgr: np.ndarray, box_xyxy: list) -> float:
    """Versión standalone del score visual (no requiere DINO)."""
    x1, y1, x2, y2 = [int(v) for v in box_xyxy]
    h, w = frame_bgr.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    roi = frame_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    score_textura = max(0.0, 1.0 - float(np.std(gray)) / 50.0)

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    v_mean = float(np.mean(hsv[:, :, 2])) / 255.0
    s_mean = float(np.mean(hsv[:, :, 1])) / 255.0
    score_refl = v_mean * (1.0 - s_mean)

    std_color = float(np.mean([np.std(roi[:, :, c]) for c in range(3)]))
    score_unif = max(0.0, 1.0 - std_color / 60.0)

    return float(np.clip((score_textura + score_refl + score_unif) / 3.0, 0.0, 1.0))


# ─────────────────────────────────────────────────────────────────
#  Criterio: ¿es este frame un HARD NEGATIVE útil?
# ─────────────────────────────────────────────────────────────────
def es_hard_negative(frame: np.ndarray, proposer, motor_dino=None) -> tuple:
    """
    Retorna (es_negativo, n_cajas_propuestas, score_visual_max).

    Un frame es hard-negative si:
      - El proposer encuentra ≥1 caja candidata (algo parece agua)
      - PERO ningún score visual supera 0.40 (no es agua real)
    """
    boxes = proposer.proponer(frame)
    if not boxes:
        return False, 0, 0.0

    max_score = 0.0
    for vbox in boxes:
        if motor_dino is not None:
            s = motor_dino.calcular_score_visual_agua(frame, vbox)
        else:
            s = score_visual_aproximado(frame, vbox)
        max_score = max(max_score, s)

    # Hard negative: la región disparó el proposer pero el score visual es bajo
    # → exactamente el tipo de escena donde el modelo FPearía sin entrenamiento
    es_neg = (max_score < 0.40) and (max_score > 0.15)

    return es_neg, len(boxes), max_score


# ─────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos_dir",     required=True)
    ap.add_argument("--output_dir",     required=True)
    ap.add_argument("--max_per_video",  type=int, default=80)
    ap.add_argument("--stride_frames",  type=int, default=15,
                    help="Saltar N frames entre muestras")
    args = ap.parse_args()

    out_images = Path(args.output_dir) / "images"
    out_labels = Path(args.output_dir) / "labels"
    out_viz    = Path(args.output_dir) / "annotated"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)
    out_viz.mkdir(parents=True, exist_ok=True)

    proposer = WaterVisualProposer()

    motor_dino = None
    if USE_DINO_SCORE:
        try:
            motor_dino = backend_dino.GroundingDINOMotor()
            print("✅ Motor DINO cargado para score visual preciso.")
        except Exception as e:
            print(f"⚠️ No se pudo cargar DINO ({e}). Usando aproximación.")

    videos = sorted([
        os.path.join(args.videos_dir, f)
        for f in os.listdir(args.videos_dir)
        if f.lower().endswith(('.mp4', '.mov', '.avi', '.mkv'))
    ])

    total_neg = 0

    for vp in videos:
        print(f"\n🎬 {os.path.basename(vp)}")
        cap = cv2.VideoCapture(vp)
        if not cap.isOpened():
            continue

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        encontrados  = 0
        frame_idx    = 0

        while frame_idx < total_frames and encontrados < args.max_per_video:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                break

            es_neg, n_boxes, max_score = es_hard_negative(frame, proposer, motor_dino)

            if es_neg:
                stem  = f"hardneg_{Path(vp).stem}_{frame_idx:06d}"
                img_p = out_images / f"{stem}.jpg"
                lbl_p = out_labels / f"{stem}.txt"
                viz_p = out_viz    / f"{stem}_viz.jpg"

                cv2.imwrite(str(img_p), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

                # Label vacío → YOLO lo trata como background puro para clase 2
                # (si quieres añadir labels de car/person, hazlo después con tu pipeline)
                lbl_p.write_text("")

                # Visualización: dibujar las cajas que el proposer pensó que eran agua
                viz = frame.copy()
                for vbox in proposer.proponer(frame):
                    cv2.rectangle(
                        viz, (vbox[0], vbox[1]), (vbox[2], vbox[3]),
                        (0, 0, 255), 2
                    )
                cv2.putText(
                    viz, f"HARD NEG (score={max_score:.2f})",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2
                )
                cv2.imwrite(str(viz_p), viz, [cv2.IMWRITE_JPEG_QUALITY, 90])

                encontrados += 1
                total_neg   += 1
                print(f"  🎯 [{total_neg}] {stem} (score={max_score:.2f}, {n_boxes} cajas)")

            frame_idx += args.stride_frames

        cap.release()

    print(f"\n🏁 Total hard negatives: {total_neg}")
    print(f"   → guardados en {args.output_dir}")


if __name__ == "__main__":
    main()
