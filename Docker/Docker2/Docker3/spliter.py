import os
import sys
import cv2
import numpy as np

def extraer_frames_unicos(video_path, output_dir, thresh=0.12, stride_min=5):
    """
    Descompone un video guardando solo frames con cambios visuales reales.
    thresh: 0.0 (idénticos) a 1.0 (completamente distintos). 0.12 es el punto dulce.
    """
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"❌ Error: No se pudo abrir el video {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"🎬 Procesando: {video_path} ({total_frames} frames totales)...")

    ultimo_hist = None
    saved_count = 0
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 1. Reducir resolución para velocidad de cálculo
        small = cv2.resize(frame, (160, 90))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        
        # 2. Calcular Histograma 2D (Matiz + Saturación)
        hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        
        # 3. Validar contra el último frame guardado
        if ultimo_hist is not None:
            # Distancia Bhattacharyya: 0 = idénticos, 1 = distintos
            diff = cv2.compareHist(ultimo_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
            if diff < thresh:
                frame_idx += 1
                continue # Es un duplicado, saltar.

        # 4. Guardar frame único legítimo
        out_path = os.path.join(output_dir, f"unique_frame_{saved_count:05d}.jpg")
        cv2.imwrite(out_path, frame)
        
        ultimo_hist = hist
        saved_count += 1
        
        # Forzar un salto mínimo para no analizar frames consecutivos si no es necesario
        frame_idx += stride_min
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

    cap.release()
    print(f"🏁 Completado. De {total_frames} se rescataron {saved_count} frames únicos en '{output_dir}'.")

if __name__ == "__main__":
    # Cambia esto por tus rutas correspondientes
    VIDEO = "13_fixed.mp4" 
    OUTPUT = "output/frames_precurados"
    
    if os.path.exists(VIDEO):
        extraer_frames_unicos(VIDEO, OUTPUT, thresh=0.12)
    else:
        print(f"❌ Coloca un video válido en la ruta: {VIDEO}")
