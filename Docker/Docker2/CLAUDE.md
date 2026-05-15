# PROJECT CONTEXT: ADAPTIVE HITL CV PIPELINE

## 1. VISION & ARCHITECTURE
- **Hybrid Ingestion:** Smart Sampler basado en diferencia perceptual (Distancia de Bhattacharyya en histogramas HSV) para eliminar redundancia.
- **Detección Multimodal:** Fusión de GroundingDINO + Visual Proposer (textura/reflectividad) + Optical Flow (Farneback vectorizado).
- **Negative Mining:** Exportación obligatoria de frames sin detecciones para reducir falsos positivos en entrenamiento.

## 2. TECH STACK (UPDATED)
- **Modelos:** GroundingDINO (Swin-B) + SAM 2.1 Hiera Large.
- **Sampling:** Stride dinámico adaptado a `max_frames_target` y umbral de similitud perceptual (0.12 default).
- **Water Logic:** Prompting complejo (1 punto + central, 4 puntos - en esquinas con 15% inset) para control de bordes especulares.

## 3. AGENT OPERATIONAL RULES
- **SAM 2 Liquid Mode:** Para Clase 2 (Water), usar siempre `multimask_output=True` y seleccionar por score de confianza interno de SAM, no por área.
- **VRAM Management:** `torch.cuda.empty_cache()` cada 10 iteraciones de exportación.
- **Zero-Latency Calibration:** Uso de `ZeroLatencyCalibrator` solo para extracción inicial de anclas semánticas si no existe `perfil_optimo.json`.
- **Flow Optimization:** El cálculo de flujo óptico debe ser vectorizado vía NumPy (evitar loops Python en `water_proposer.py`).

## 4. DATA STRUCTURES
- **Config:** `perfil_optimo.json` almacena centroides semánticos y umbrales NMS/Conf específicos por clase.
- **Labels:** Formato YOLO Polygon (normalizado 0-1) con filtrado por solidez (`max_solidity`) para descartar máscaras fragmentadas.

## 5. RECURRING COMMANDS
- **Start Pipeline:** `python Framework.py /ruta/video_o_carpeta`
- **Tuning UI:** `TAB` para cambiar clase, `W/S` Conf, `E/D` NMS, `U/I` Solidez.
- **Debug MCP:** `node .../server-filesystem/dist/index.js /home/kevin/Documents/HITL`
