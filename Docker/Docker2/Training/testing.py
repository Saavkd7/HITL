from ultralytics import YOLO
import cv2

# 1. Cargar tus mejores pesos
# model = YOLO("/home/kevin/.pyenv/runs/segment/train4/weights/best.pt")
model = YOLO("/home/kevin/.pyenv/runs/segment/train7/weights/best.pt")  # path to best.pt from your latest training run (runs/segment/trainX/weights/best.pt)

results = model.predict(
    source="video.mp4",  # path to the video file you want to test — or use source=0 for webcam
    stream=True,         # stream mode: processes frame by frame, avoids loading the whole video into RAM
    show=True,           # opens a live preview window showing the segmentation masks
    conf=0.25,           # confidence threshold: lower = more detections (noisier), higher = fewer (stricter)
    device=0             # GPU index to use (0 = first GPU); use device="cpu" if no GPU available
)

# Mantener la ventana abierta procesando el generador
for r in results:
    if cv2.waitKey(1) & 0xFF == ord('q'):  # Presiona 'Q' para salir
        break

cv2.destroyAllWindows()
