# 🏭 Synthetic Factory — Dataset YOLO-seg para Persona/Carro/Agua

## Filosofía

**Tu modelo es tan bueno como tu peor frame de entrenamiento.** Esta factory
ataca los 3 enemigos del dataset:

1. **Pocos ejemplos de agua** → Script 2 genera charcos sintéticos GEOMÉTRICAMENTE
   consistentes con tu dominio (ControlNet preserva la estructura del frame).
2. **Falsos positivos en producción** → Script 3 cosecha hard negatives DEL PROPIO
   VIDEO donde tu pipeline está propenso a FP.
3. **Sin diagnóstico** → Script 4 audita stats, detecta outliers, mapea distribución
   espacial por clase.

---

## Instalación (1 sola vez)

```bash
# Base
pip install diffusers transformers accelerate pillow opencv-python numpy

# Aceleración (opcional pero recomendado para 3060 Ti)
pip install xformers
```

---

## Flujo recomendado (orden estricto)

### 📍 Paso 0 — Estructura inicial

```
proyecto/
├── input_videos/          ← tus videos .mp4 originales
├── output/dataset_final/  ← dataset etiquetado por Framework.py
├── water_proposer.py
├── new.py
└── synthetic_factory/     ← esta carpeta
    ├── 1_sample_base_frames.py
    ├── 2_synth_water_controlnet.py
    ├── 3_collect_hard_negatives.py
    ├── 4_audit_dataset.py
    └── 5_merge_and_split.py
```

### 📍 Paso 1 — Frames base para síntesis

```bash
cd synthetic_factory

python 1_sample_base_frames.py \
    --videos_dir   ../input_videos \
    --output_dir   ./base_frames \
    --n_frames     300
```

Output: `./base_frames/base_00000.jpg`, `base_00001.jpg`, ...

### 📍 Paso 2 — Inyectar agua sintética con ControlNet

```bash
python 2_synth_water_controlnet.py \
    --frames_dir   ./base_frames \
    --output_dir   ./synth_water \
    --n_per_frame  3 \
    --steps        25
```

Con 300 frames × 3 variantes = **900 imágenes sintéticas** con etiquetas YOLO
PERFECTAS (la máscara de inpainting → polígono YOLO).

⚠️ Tarda ~2-3 horas en RTX 3060 Ti. Si quieres probar rápido, baja a `--n_per_frame 1`.

### 📍 Paso 3 — Hard negatives del propio video

```bash
python 3_collect_hard_negatives.py \
    --videos_dir   ../input_videos \
    --output_dir   ./hard_negatives \
    --max_per_video 80 \
    --stride_frames 15
```

Cosecha frames donde el visual proposer "creyó ver agua" pero el score visual
fue bajo. Estos son EXACTAMENTE los FPs que tu modelo produciría sin
entrenamiento defensivo.

### 📍 Paso 4 — Auditoría del dataset REAL (antes de mezclar)

```bash
python 4_audit_dataset.py --dataset_dir ../output/dataset_final
```

Te muestra:
- Distribución de clases (¿está balanceado?)
- Heatmaps espaciales (¿el agua siempre aparece abajo? ¿personas en el centro?)
- Outliers (polígonos degenerados, áreas microscópicas)

### 📍 Paso 5 — Fusión final con splits estratificados

```bash
python 5_merge_and_split.py \
    --real_dir       ../output/dataset_final \
    --synth_dir      ./synth_water \
    --neg_dir        ./hard_negatives \
    --output_dir     ./dataset_yolo \
    --val_ratio      0.15 \
    --test_ratio     0.05 \
    --max_synth_pct  0.40
```

Garantiza:
- Splits **estratificados**: cada clase aparece en train/val/test
- **Máximo 40% sintético** → previene que el modelo aprenda artefactos de SD
- `dataset.yaml` listo para YOLO

### 📍 Paso 6 — Entrenar YOLO11-seg

```bash
yolo segment train \
    data=./dataset_yolo/dataset.yaml \
    model=yolo11n-seg.pt \
    epochs=100 \
    imgsz=640 \
    batch=16
```

### 📍 Paso 7 — Auditar el dataset FINAL después de mezclar

```bash
python 4_audit_dataset.py --dataset_dir ./dataset_yolo/images/train
```

Compara con el reporte del Paso 4: ¿mejoró el balance? ¿el agua tiene más
distribución espacial?

---

## Tuning para casos extremos

| Síntoma | Ajuste |
|---|---|
| Agua sintética no parece real | Sube `--steps` a 40 en Script 2 |
| Charcos siempre en mismo lugar | Edita `generar_mascara_charco()` en Script 2 |
| Pocos hard negatives | Baja `--stride_frames` a 5 en Script 3 |
| Modelo aprende sintético, falla en real | Baja `--max_synth_pct` a 0.20 en Script 5 |
| Sin VRAM para SD1.5 | Quita ControlNet en Script 2 (mantener inpaint normal) |

---

## Notas técnicas

- **Las etiquetas del Script 2 son trivialmente correctas** porque la máscara de
  inpainting *es* la geometría del agua. No pasan por DINO/SAM2.
- **Los hard negatives tienen label vacío**, lo cual YOLO interpreta como
  "background puro" → el modelo aprende a NO disparar en esas regiones.
- **El `max_synth_pct=0.40`** es conservador. Investigación muestra que pasar
  de 50% sintético degrada generalización a dominio real.
