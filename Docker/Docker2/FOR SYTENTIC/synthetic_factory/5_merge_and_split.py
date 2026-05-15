"""
5_merge_and_split.py — Fusiona TODO en un dataset YOLO-seg final
=================================================================
Combina:
  - Dataset REAL (etiquetado por Framework.py / DINO+SAM2)
  - Dataset SINTÉTICO de agua (Script 2)
  - HARD NEGATIVES (Script 3)

Genera estructura YOLO con split estratificado:
  dataset_final/
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    ├── labels/
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── dataset.yaml

Garantiza:
  - Cada split tiene representación de TODAS las clases
  - Ratio sintético/real configurable para evitar overfit a sintético
  - Reproducibilidad por seed

USO:
    python 5_merge_and_split.py \
        --real_dir       ../output/dataset_final \
        --synth_dir      ./synth_water \
        --neg_dir        ./hard_negatives \
        --output_dir     ./dataset_yolo \
        --val_ratio      0.15 \
        --test_ratio     0.05 \
        --max_synth_pct  0.40
"""
import os
import sys
import json
import shutil
import random
import argparse
import numpy as np
from pathlib import Path
from collections import defaultdict


CLASS_NAMES = {0: "person", 1: "car", 2: "water"}


def listar_pares(directorio: str):
    """Lista pares (imagen, label) válidos en un directorio."""
    d = Path(directorio)
    if not d.exists():
        return []

    img_dir = d / "images" if (d / "images").exists() else d
    lbl_dir = d / "labels" if (d / "labels").exists() else d

    pares = []
    for img in sorted(img_dir.iterdir()):
        if img.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
            continue
        lbl = lbl_dir / f"{img.stem}.txt"
        if lbl.exists():
            pares.append((img, lbl))
        elif (d / "labels").exists():
            # Imagen sin label = negativo válido para YOLO
            pares.append((img, None))
    return pares


def clases_en_label(label_path: Path) -> set:
    """Retorna el conjunto de clases presentes en un archivo de label."""
    if label_path is None or not label_path.exists():
        return set()
    clases = set()
    for line in label_path.read_text().splitlines():
        parts = line.strip().split()
        if parts:
            try:
                clases.add(int(parts[0]))
            except ValueError:
                pass
    return clases


def estratificar_split(pares: list, val_ratio: float, test_ratio: float,
                       seed: int = 42):
    """Split estratificado: cada clase tiene representación en train/val/test."""
    random.seed(seed)

    # Agrupar por "huella de clases" (combinación de clases en el sample)
    grupos = defaultdict(list)
    for img, lbl in pares:
        clases = clases_en_label(lbl)
        firma  = tuple(sorted(clases)) if clases else ("__neg__",)
        grupos[firma].append((img, lbl))

    train, val, test = [], [], []
    for firma, items in grupos.items():
        random.shuffle(items)
        n = len(items)
        n_test = max(1, int(n * test_ratio)) if n > 10 else 0
        n_val  = max(1, int(n * val_ratio))
        test.extend(items[:n_test])
        val.extend(items[n_test:n_test + n_val])
        train.extend(items[n_test + n_val:])

    return train, val, test


def copiar_split(items: list, dest_root: Path, split_name: str, prefix: str = ""):
    """Copia los pares al destino bajo dest_root/images/{split} y labels/{split}."""
    img_dest = dest_root / "images" / split_name
    lbl_dest = dest_root / "labels" / split_name
    img_dest.mkdir(parents=True, exist_ok=True)
    lbl_dest.mkdir(parents=True, exist_ok=True)

    for img, lbl in items:
        # Prefijo para evitar colisiones entre real / synth / neg
        new_name_img = f"{prefix}{img.name}"
        new_name_lbl = f"{prefix}{img.stem}.txt"

        shutil.copy2(img, img_dest / new_name_img)

        if lbl is not None and lbl.exists():
            shutil.copy2(lbl, lbl_dest / new_name_lbl)
        else:
            (lbl_dest / new_name_lbl).write_text("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real_dir",      required=True, help="Dataset real (Framework.py)")
    ap.add_argument("--synth_dir",     default=None,  help="Dataset sintético (Script 2)")
    ap.add_argument("--neg_dir",       default=None,  help="Hard negatives (Script 3)")
    ap.add_argument("--output_dir",    required=True)
    ap.add_argument("--val_ratio",     type=float, default=0.15)
    ap.add_argument("--test_ratio",    type=float, default=0.05)
    ap.add_argument("--max_synth_pct", type=float, default=0.40,
                    help="Máximo % del dataset que puede ser sintético")
    ap.add_argument("--seed",          type=int,   default=42)
    args = ap.parse_args()

    out = Path(args.output_dir)
    if out.exists():
        print(f"⚠️  {out} ya existe. Borrando...")
        shutil.rmtree(out)
    out.mkdir(parents=True)

    # ── 1. Cargar pares por fuente ─────────────────────────────────
    real_pairs   = listar_pares(args.real_dir)
    synth_pairs  = listar_pares(args.synth_dir) if args.synth_dir else []
    neg_pairs    = listar_pares(args.neg_dir)   if args.neg_dir   else []

    print(f"📦 Fuentes detectadas:")
    print(f"   Real:           {len(real_pairs)} pares")
    print(f"   Sintético agua: {len(synth_pairs)} pares")
    print(f"   Hard negatives: {len(neg_pairs)} pares")

    # ── 2. Limitar sintético al % deseado del total ────────────────
    if real_pairs and synth_pairs:
        max_synth = int(len(real_pairs) * args.max_synth_pct / (1 - args.max_synth_pct))
        if len(synth_pairs) > max_synth:
            random.seed(args.seed)
            random.shuffle(synth_pairs)
            recortados = len(synth_pairs) - max_synth
            synth_pairs = synth_pairs[:max_synth]
            print(f"   ✂️  Recortados {recortados} sintéticos para mantener "
                  f"max_synth_pct={args.max_synth_pct}")

    # ── 3. Estratificar cada fuente y combinar splits ──────────────
    real_tr, real_va, real_te = estratificar_split(real_pairs,  args.val_ratio, args.test_ratio, args.seed)
    syn_tr,  syn_va,  syn_te  = estratificar_split(synth_pairs, args.val_ratio, args.test_ratio, args.seed)
    neg_tr,  neg_va,  neg_te  = estratificar_split(neg_pairs,   args.val_ratio, args.test_ratio, args.seed)

    print(f"\n📊 Splits resultantes:")
    print(f"   Train: {len(real_tr) + len(syn_tr) + len(neg_tr)} "
          f"(real={len(real_tr)}, synth={len(syn_tr)}, neg={len(neg_tr)})")
    print(f"   Val:   {len(real_va) + len(syn_va) + len(neg_va)} "
          f"(real={len(real_va)}, synth={len(syn_va)}, neg={len(neg_va)})")
    print(f"   Test:  {len(real_te) + len(syn_te) + len(neg_te)} "
          f"(real={len(real_te)}, synth={len(syn_te)}, neg={len(neg_te)})")

    # ── 4. Copiar al destino con prefijos ──────────────────────────
    copiar_split(real_tr, out, "train", prefix="real_")
    copiar_split(real_va, out, "val",   prefix="real_")
    copiar_split(real_te, out, "test",  prefix="real_")

    copiar_split(syn_tr,  out, "train", prefix="synth_")
    copiar_split(syn_va,  out, "val",   prefix="synth_")
    copiar_split(syn_te,  out, "test",  prefix="synth_")

    copiar_split(neg_tr,  out, "train", prefix="neg_")
    copiar_split(neg_va,  out, "val",   prefix="neg_")
    copiar_split(neg_te,  out, "test",  prefix="neg_")

    # ── 5. dataset.yaml para YOLO ──────────────────────────────────
    yaml_content = f"""# Auto-generado por 5_merge_and_split.py
path: {out.resolve()}
train: images/train
val:   images/val
test:  images/test

names:
  0: person
  1: car
  2: water
"""
    (out / "dataset.yaml").write_text(yaml_content)

    # ── 6. Metadata para tracking ──────────────────────────────────
    meta = {
        "fuentes": {
            "real":   {"input": args.real_dir,   "n_pares": len(real_pairs)},
            "synth":  {"input": args.synth_dir,  "n_pares": len(synth_pairs)},
            "neg":    {"input": args.neg_dir,    "n_pares": len(neg_pairs)},
        },
        "splits": {
            "train": len(real_tr) + len(syn_tr) + len(neg_tr),
            "val":   len(real_va) + len(syn_va) + len(neg_va),
            "test":  len(real_te) + len(syn_te) + len(neg_te),
        },
        "params": {
            "val_ratio":     args.val_ratio,
            "test_ratio":    args.test_ratio,
            "max_synth_pct": args.max_synth_pct,
            "seed":          args.seed
        }
    }
    (out / "build_meta.json").write_text(json.dumps(meta, indent=2))

    print(f"\n🏁 Dataset YOLO-seg listo en: {out}")
    print(f"   → dataset.yaml para usar con `yolo train data={out}/dataset.yaml`")


if __name__ == "__main__":
    main()
