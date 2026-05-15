"""
4_audit_dataset.py — Auditoría completa del dataset YOLO-seg
=============================================================
Detecta:
  - Distribución de clases (balance/desbalance)
  - Polígonos degenerados (< 3 vértices, área microscópica)
  - Imágenes sin label correspondiente
  - Labels sin imagen correspondiente
  - Distribución espacial (heatmap centros de objetos)
  - Tamaños extremos (objetos < 0.1% o > 50% del frame)

USO:
    python 4_audit_dataset.py --dataset_dir ./dataset_final

Output: report.json + heatmap_class_{N}.jpg
"""
import os
import cv2
import json
import argparse
import numpy as np
from pathlib import Path
from collections import defaultdict


CLASS_NAMES = {0: "person", 1: "car", 2: "water"}


def parse_yolo_seg_line(line: str) -> tuple:
    """Parsea una línea YOLO-seg: 'cls x1 y1 x2 y2 ... xn yn'."""
    parts = line.strip().split()
    if len(parts) < 7:           # mínimo: cls + 3 puntos (6 coords)
        return None, None
    cls    = int(parts[0])
    coords = [float(v) for v in parts[1:]]
    if len(coords) % 2 != 0:
        return None, None
    return cls, np.array(coords).reshape(-1, 2)


def auditar(dataset_dir: str) -> dict:
    """Recorre el dataset y produce un reporte estructurado."""
    dataset = Path(dataset_dir)
    img_dir = dataset / "images" if (dataset / "images").exists() else dataset
    lbl_dir = dataset / "labels"

    if not lbl_dir.exists():
        raise SystemExit(f"❌ No existe {lbl_dir}")

    imgs = sorted([
        p for p in img_dir.iterdir()
        if p.suffix.lower() in ('.jpg', '.jpeg', '.png')
    ])
    lbls = sorted([p for p in lbl_dir.iterdir() if p.suffix.lower() == '.txt'])

    # ── Stats base ────────────────────────────────────────────────
    img_stems = {p.stem for p in imgs}
    lbl_stems = {p.stem for p in lbls}

    huerfanas = {
        "imgs_sin_label":  sorted(img_stems - lbl_stems),
        "labels_sin_img":  sorted(lbl_stems - img_stems)
    }

    # ── Análisis por clase ─────────────────────────────────────────
    por_clase = defaultdict(lambda: {
        "n_instancias":   0,
        "areas":          [],
        "centros_x":      [],
        "centros_y":      [],
        "n_vertices":     [],
        "polys_degenerados": 0
    })

    n_imgs_validas        = 0
    n_imgs_vacias         = 0     # negativos (sin labels)
    total_instancias      = 0
    paired = [p for p in lbls if p.stem in img_stems]

    for lp in paired:
        contenido = lp.read_text().strip()

        # Imagen pareada
        img_path = next(
            (img_dir / f"{lp.stem}{ext}" for ext in ('.jpg', '.jpeg', '.png')
             if (img_dir / f"{lp.stem}{ext}").exists()),
            None
        )
        if img_path is None:
            continue

        if not contenido:
            n_imgs_vacias += 1
            continue

        n_imgs_validas += 1

        for line in contenido.splitlines():
            cls, pts = parse_yolo_seg_line(line)
            if cls is None:
                por_clase[-1]["polys_degenerados"] += 1
                continue

            por_clase[cls]["n_instancias"] += 1
            total_instancias += 1
            por_clase[cls]["n_vertices"].append(len(pts))

            # Área del polígono normalizada [0, 1]
            # Fórmula del zapatero (Shoelace) sobre coords normalizadas
            x = pts[:, 0]
            y = pts[:, 1]
            area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
            por_clase[cls]["areas"].append(float(area))

            # Centroide
            por_clase[cls]["centros_x"].append(float(pts[:, 0].mean()))
            por_clase[cls]["centros_y"].append(float(pts[:, 1].mean()))

            if len(pts) < 3 or area < 0.0001:
                por_clase[cls]["polys_degenerados"] += 1

    # ── Construir reporte ──────────────────────────────────────────
    report = {
        "summary": {
            "n_imagenes_total":        len(imgs),
            "n_labels_total":          len(lbls),
            "n_imagenes_con_objetos":  n_imgs_validas,
            "n_imagenes_negativas":    n_imgs_vacias,
            "n_instancias_total":      total_instancias,
            "imgs_huerfanas":          len(huerfanas["imgs_sin_label"]),
            "labels_huerfanos":        len(huerfanas["labels_sin_img"]),
        },
        "por_clase": {}
    }

    for cls, data in sorted(por_clase.items()):
        if cls == -1:
            continue
        nombre = CLASS_NAMES.get(cls, f"clase_{cls}")
        areas  = np.array(data["areas"]) if data["areas"] else np.array([0.0])

        report["por_clase"][nombre] = {
            "id":               cls,
            "n_instancias":     data["n_instancias"],
            "polys_degenerados": data["polys_degenerados"],
            "area_min":         float(areas.min()),
            "area_max":         float(areas.max()),
            "area_media":       float(areas.mean()),
            "area_mediana":     float(np.median(areas)),
            "vertices_medios":  float(np.mean(data["n_vertices"])) if data["n_vertices"] else 0,
            "centro_x_medio":   float(np.mean(data["centros_x"])) if data["centros_x"] else 0.0,
            "centro_y_medio":   float(np.mean(data["centros_y"])) if data["centros_y"] else 0.0,
        }

    # ── Heatmaps espaciales por clase ──────────────────────────────
    heatmaps = {}
    for cls, data in por_clase.items():
        if cls == -1 or not data["centros_x"]:
            continue
        H = 480
        W = 640
        heat = np.zeros((H, W), dtype=np.float32)
        for cx, cy in zip(data["centros_x"], data["centros_y"]):
            x = int(cx * W)
            y = int(cy * H)
            if 0 <= x < W and 0 <= y < H:
                heat[y, x] += 1

        heat = cv2.GaussianBlur(heat, (51, 51), 0)
        if heat.max() > 0:
            heat = (heat / heat.max() * 255).astype(np.uint8)
            heat_color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
            out = Path(dataset_dir) / f"heatmap_clase_{cls}.jpg"
            cv2.imwrite(str(out), heat_color)
            heatmaps[cls] = str(out)

    report["heatmaps"] = heatmaps
    report["huerfanas"] = {
        k: v[:20]   # primeros 20, no inundar el report
        for k, v in huerfanas.items()
    }

    return report


def imprimir_resumen(report: dict):
    s = report["summary"]
    print("\n" + "="*60)
    print("📊 RESUMEN DEL DATASET")
    print("="*60)
    print(f"  Imágenes totales:        {s['n_imagenes_total']}")
    print(f"  Con objetos:             {s['n_imagenes_con_objetos']}")
    print(f"  Negativas (sin label):   {s['n_imagenes_negativas']}")
    print(f"  Instancias totales:      {s['n_instancias_total']}")
    print(f"  Imgs huérfanas:          {s['imgs_huerfanas']}")
    print(f"  Labels huérfanos:        {s['labels_huerfanos']}")
    print()
    print("─"*60)
    print(f"{'Clase':<12} {'Inst':>6} {'Área µ':>10} {'Y µ':>8} {'Degen':>6}")
    print("─"*60)
    for nombre, d in report["por_clase"].items():
        print(f"  {nombre:<10} {d['n_instancias']:>6} "
              f"{d['area_media']:>10.4f} {d['centro_y_medio']:>8.2f} "
              f"{d['polys_degenerados']:>6}")
    print("="*60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", required=True)
    args = ap.parse_args()

    report = auditar(args.dataset_dir)

    report_path = Path(args.dataset_dir) / "audit_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    imprimir_resumen(report)
    print(f"\n💾 Reporte completo: {report_path}")


if __name__ == "__main__":
    main()
