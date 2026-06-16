from ultralytics import YOLO

# Cargar el modelo YOLO11 de segmentación (el más pequeño 'n' es mejor para 150 fotos)
model = YOLO("yolo11n-seg.pt")  # pretrained base model — must be in the same folder as this script, or provide full path

results = model.train(
    data="data.yaml",   # path to your dataset config file — must be in the same folder as this script, or provide full path
    epochs=100,         # number of training cycles (100-150 is good for small datasets)
    imgsz=640,          # all images are resized to this resolution before training
    batch=16,           # images processed per GPU step — lower to 8 or 4 if you run out of VRAM
    patience=20,        # stops training early if validation does not improve for 20 consecutive epochs
    augment=True,       # applies random flips, crops, and color shifts — critical when you have few images
    device=0            # GPU index to use (0 = first GPU); use device="cpu" if no GPU available
)
