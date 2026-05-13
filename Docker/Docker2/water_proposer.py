"""
water_proposer.py — Módulo de Propuestas Visuales de Agua
==========================================================
Detecta regiones de agua basándose en propiedades VISUALES puras:
  1. Textura suave (baja varianza local → superficie especular)
  2. Reflectividad HSV (canal V alto, S baja/media → reflexión)
  3. Uniformidad tonal (poca variación cromática entre parches vecinos)
  4. Flujo óptico coherente (agua en movimiento tiene vector uniforme)

No depende de DINO. Es un pre-filtro que genera bounding boxes candidatas
que luego el pipeline principal valida con SAM2 + el score fusionado.

Uso:
    proposer = WaterVisualProposer()
    boxes_xyxy = proposer.proponer(frame_bgr)               # solo visual
    boxes_xyxy = proposer.proponer_con_flujo(frame_bgr, frame_anterior_bgr)
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# ─────────────────────────────────────────────────────────────────
#  Parámetros por defecto (todos ajustables sin recompilar)
# ─────────────────────────────────────────────────────────────────
@dataclass
class WaterProposerConfig:
    # ── Zona espacial permitida (en fracción de imagen) ──────────
    min_y_frac: float = 0.25      # ignora el cielo
    max_y_frac: float = 1.00

    # ── Filtro de textura ────────────────────────────────────────
    texture_kernel:  int   = 21   # tamaño del kernel Gaussiano para suavizado
    texture_max_std: float = 18.0 # desviación estándar local máxima (0-255)

    # ── Filtro HSV reflectividad ─────────────────────────────────
    # Agua: V alto (brillo de reflexión) y S baja-media (sin saturación pura)
    hsv_v_min:  int = 100          # luminosidad mínima
    hsv_s_max:  int = 160          # saturación máxima (reflexiones casi grises)

    # ── Morfología ───────────────────────────────────────────────
    morph_kernel_size: int = 25    # cierre morfológico para unir manchas
    min_region_area:   int = 1200  # px² mínimos para considerar una región

    # ── Flujo óptico (Farneback) ─────────────────────────────────
    flow_mag_min:        float = 0.8   # magnitud mínima de movimiento (px/frame)
    flow_coherence_min:  float = 0.70  # coherencia angular mínima en la región
    flow_region_min_px:  int   = 800   # área mínima de zona dinámica

    # ── Score fusion ─────────────────────────────────────────────
    w_visual: float = 0.40
    w_dino:   float = 0.40
    w_flow:   float = 0.20
    fusion_threshold: float = 0.45    # score mínimo para aceptar detección


class WaterVisualProposer:
    """
    Genera bounding boxes candidatas de agua usando SOLO visión clásica.
    Retorna lista de [x1, y1, x2, y2] en píxeles absolutos.
    """

    def __init__(self, config: Optional[WaterProposerConfig] = None):
        self.cfg = config or WaterProposerConfig()
        self._morph_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.cfg.morph_kernel_size, self.cfg.morph_kernel_size)
        )

    # ──────────────────────────────────────────────────────────────
    #  API pública
    # ──────────────────────────────────────────────────────────────
    def proponer(self, frame_bgr: np.ndarray) -> list[list[int]]:
        """
        Devuelve bounding boxes [x1,y1,x2,y2] de regiones candidatas de agua.
        Solo usa análisis de textura + HSV. No requiere frame anterior.
        """
        h, w = frame_bgr.shape[:2]
        mask = self._mascara_visual(frame_bgr, h, w)
        return self._contornos_a_boxes(mask)

    def proponer_con_flujo(
        self,
        frame_bgr: np.ndarray,
        frame_anterior_bgr: np.ndarray
    ) -> tuple[list[list[int]], float]:
        """
        Como `proponer()` pero enriquece con flujo óptico.
        Retorna (boxes, flow_score_global) para usar en score fusion.
        El flow_score está en [0, 1]: 1 = alta coherencia de flujo de fluido.
        """
        h, w = frame_bgr.shape[:2]
        mask_visual = self._mascara_visual(frame_bgr, h, w)
        mask_flow, flow_score = self._mascara_flujo_optico(
            frame_anterior_bgr, frame_bgr, h, w
        )
        # Unión ponderada: basta con que una de las dos máscaras active
        mask_combinada = cv2.bitwise_or(mask_visual, mask_flow)
        return self._contornos_a_boxes(mask_combinada), flow_score

    # ──────────────────────────────────────────────────────────────
    #  Componentes internos
    # ──────────────────────────────────────────────────────────────
    def _mascara_visual(self, frame_bgr: np.ndarray, h: int, w: int) -> np.ndarray:
        """Combina detección de textura suave + reflectividad HSV."""

        # 1. MÁSCARA DE TEXTURA SUAVE
        #    El agua (especialmente estancada) tiene muy poca varianza de textura.
        #    Comparamos cada píxel con su entorno Gaussiano.
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        suave = cv2.GaussianBlur(gray, (self.cfg.texture_kernel, self.cfg.texture_kernel), 0)
        # Diferencia local = "rugosidad" de la superficie
        diff = np.abs(gray - suave)
        # El agua tiene baja rugosidad → diff pequeño
        _, mask_textura = cv2.threshold(
            diff.astype(np.uint8), int(self.cfg.texture_max_std), 255, cv2.THRESH_BINARY_INV
        )

        # 2. MÁSCARA DE REFLECTIVIDAD HSV
        #    El agua refleja luz → V (value/brillo) alto
        #    Las reflexiones son casi acromáticas → S (saturation) baja-media
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        v_channel = hsv[:, :, 2]
        s_channel = hsv[:, :, 1]

        mask_reflectividad = np.zeros((h, w), dtype=np.uint8)
        mask_reflectividad[
            (v_channel >= self.cfg.hsv_v_min) &
            (s_channel <= self.cfg.hsv_s_max)
        ] = 255

        # 3. INTERSECCIÓN: solo regiones que son AMBAS suaves Y reflectivas
        mask = cv2.bitwise_and(mask_textura, mask_reflectividad)

        # 4. RESTRICCIÓN ESPACIAL: el agua está en el suelo, no en el cielo
        sky_cut = int(h * self.cfg.min_y_frac)
        mask[:sky_cut, :] = 0
        floor_cut = int(h * self.cfg.max_y_frac)
        mask[floor_cut:, :] = 0

        # 5. MORFOLOGÍA: cierra huecos pequeños en la máscara
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._morph_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  self._morph_kernel)

        return mask

    def _mascara_flujo_optico(
        self,
        frame_prev_bgr: np.ndarray,
        frame_curr_bgr: np.ndarray,
        h: int,
        w: int
    ) -> tuple[np.ndarray, float]:
        """
        Detecta agua en movimiento usando flujo óptico Farneback.

        El agua en movimiento (charcos con lluvia, flujos) tiene:
          - magnitud de flujo > 0 (se mueve)
          - coherencia angular alta (vectores apuntan en direcciones similares
            en zonas contiguas, a diferencia del ruido o el movimiento de personas)
        """
        g_prev = cv2.cvtColor(frame_prev_bgr, cv2.COLOR_BGR2GRAY)
        g_curr = cv2.cvtColor(frame_curr_bgr, cv2.COLOR_BGR2GRAY)

        flow = cv2.calcOpticalFlowFarneback(
            g_prev, g_curr, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )

        magnitud, angulo = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        # Zonas con movimiento significativo
        mask_movimiento = (magnitud > self.cfg.flow_mag_min).astype(np.uint8) * 255

        # Restricción espacial (agua en el suelo)
        sky_cut = int(h * self.cfg.min_y_frac)
        mask_movimiento[:sky_cut, :] = 0

        # Coherencia angular por parches (32×32 px)
        # Agua: los vectores de flujo son coherentes dentro de un parche
        patch = 32
        mask_coherente = np.zeros((h, w), dtype=np.uint8)
        flow_score_acum = []

        for py in range(0, h - patch, patch):
            for px in range(0, w - patch, patch):
                parche_mag = magnitud[py:py+patch, px:px+patch]
                parche_ang = angulo[py:py+patch, px:px+patch]
                parche_mov = mask_movimiento[py:py+patch, px:px+patch]

                # Solo parches con suficiente movimiento
                if np.count_nonzero(parche_mov) < (patch * patch * 0.3):
                    continue

                # Coherencia: desviación estándar del ángulo (baja = coherente)
                std_ang = np.std(parche_ang[parche_mov > 0])
                coherencia = max(0.0, 1.0 - std_ang / np.pi)

                if coherencia >= self.cfg.flow_coherence_min:
                    mask_coherente[py:py+patch, px:px+patch] = 255
                    flow_score_acum.append(coherencia)

        # Score global de flujo para esta región
        global_flow_score = float(np.mean(flow_score_acum)) if flow_score_acum else 0.0

        # Morfología para limpiar
        mask_coherente = cv2.morphologyEx(
            mask_coherente, cv2.MORPH_CLOSE, self._morph_kernel
        )

        return mask_coherente, global_flow_score

    def _contornos_a_boxes(self, mask: np.ndarray) -> list[list[int]]:
        """Convierte máscara binaria en lista de bounding boxes [x1,y1,x2,y2]."""
        contornos, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for cnt in contornos:
            if cv2.contourArea(cnt) < self.cfg.min_region_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            boxes.append([x, y, x + bw, y + bh])
        return boxes


# ─────────────────────────────────────────────────────────────────
#  Score Fusion: combina evidencia de DINO + visual + flujo óptico
# ─────────────────────────────────────────────────────────────────
class WaterScoreFusion:
    """
    Decide si una región es agua combinando tres fuentes de evidencia.
    Cada score debe estar en [0, 1].

    Ejemplo de uso:
        fusion = WaterScoreFusion()
        score = fusion.calcular(
            score_dino=0.35,    # conf. de DINO (puede ser 0 si no detectó)
            score_visual=0.72,  # qué tan "agua" parece visualmente
            score_flow=0.60     # coherencia de flujo óptico (0 si imagen estática)
        )
        if score >= fusion.cfg.fusion_threshold:
            # → pasar la región a SAM2
    """

    def __init__(self, config: Optional[WaterProposerConfig] = None):
        self.cfg = config or WaterProposerConfig()

    def calcular(
        self,
        score_dino:   float,
        score_visual: float,
        score_flow:   float = 0.0
    ) -> float:
        """
        Retorna score fusionado en [0, 1].
        Si score_dino=0 pero score_visual es alto, puede igualmente superar
        el umbral → resuelve el problema de DINO que no encuentra agua.
        """
        w_total = self.cfg.w_visual + self.cfg.w_dino + self.cfg.w_flow
        score = (
            self.cfg.w_visual * score_visual +
            self.cfg.w_dino   * score_dino   +
            self.cfg.w_flow   * score_flow
        ) / w_total
        return float(np.clip(score, 0.0, 1.0))

    def es_agua(
        self,
        score_dino:   float,
        score_visual: float,
        score_flow:   float = 0.0
    ) -> bool:
        return self.calcular(score_dino, score_visual, score_flow) >= self.cfg.fusion_threshold
