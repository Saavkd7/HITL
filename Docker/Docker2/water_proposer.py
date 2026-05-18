"""
water_proposer.py — Propuestas Visuales + Firma Hídrica de 5 Criterios
========================================================================
NUEVO en esta versión:
  - WaterSignature: clase que evalúa 5 criterios independientes y vota
  - Criterio 1: Rugosidad (Laplaciano)              — agua/espejo lisos
  - Criterio 2: Entropía de Sobel (vectorizada)     — gradiente disperso
  - Criterio 3: Reflectividad HSV                   — V alto, S bajo
  - Criterio 4: Color dominante azulado/gris        — refleja cielo
  - Criterio 5: Posición vertical (y_centro)        — agua va abajo

Veredicto: ≥3 votos de 5 → es agua plausible.

Flujo óptico vectorizado (sin cambios respecto a versión previa).
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class WaterProposerConfig:
    min_y_frac: float = 0.30
    max_y_frac: float = 1.00

    texture_kernel:  int   = 21
    texture_max_std: float = 18.0

    hsv_v_min: int = 100
    hsv_s_max: int = 160

    morph_kernel_size: int = 25
    min_region_area:   int = 1200

    flow_mag_min:       float = 0.8
    flow_coherence_min: float = 0.70
    flow_patch_size:    int   = 32

    # Fusion legacy (compatibilidad)
    w_visual: float = 0.40
    w_dino:   float = 0.40
    w_flow:   float = 0.20
    fusion_threshold: float = 0.45


# ════════════════════════════════════════════════════════════════
#  FIRMA HÍDRICA — Sistema de votos de 5 criterios independientes
# ════════════════════════════════════════════════════════════════
class WaterSignature:
    """
    Evalúa 5 criterios independientes sobre una ROI candidata.
    Cada criterio retorna 1 (vota agua) o 0 (vota no-agua).
    Resultado final: número de votos en [0, 5].
    """

    # Umbrales por criterio (ajustables sin tocar la lógica)
    THRESH_RUGOSIDAD_MAX   = 30.0   # Laplaciano var < 30 → liso
    THRESH_ENTROPIA_SOBEL  = 2.0    # entropía bits > 2.0 → gradiente disperso
    THRESH_HSV_V_MIN       = 0.40   # V medio normalizado [0,1]
    THRESH_HSV_S_MAX       = 0.55   # S medio normalizado [0,1]
    THRESH_AZUL_GRIS_RATIO = 0.55   # % píxeles con H en rango azul/gris
    THRESH_Y_CENTRO_MIN    = 0.45   # y_centro normalizado [0,1]

    # ── Criterio 1: Rugosidad ────────────────────────────────────
    @staticmethod
    def criterio_rugosidad(roi_gray: np.ndarray) -> Tuple[int, float]:
        """
        Agua / espejo / pared lisa → laplaciano bajo
        Asfalto / textura → laplaciano alto
        Retorna (voto, valor_medido).
        """
        if roi_gray.size == 0:
            return 0, 0.0
        lap = cv2.Laplacian(roi_gray, cv2.CV_64F)
        var_lap = float(lap.var())
        voto = 1 if var_lap < WaterSignature.THRESH_RUGOSIDAD_MAX else 0
        return voto, var_lap

    # ── Criterio 2: Entropía de orientaciones de Sobel ───────────
    @staticmethod
    def criterio_entropia_sobel(roi_gray: np.ndarray) -> Tuple[int, float]:
        """
        Agua: refleja en muchas direcciones → entropía angular ALTA
        Pared lisa: gradiente principal en UNA dirección → entropía BAJA
        Asfalto: gradiente random pero magnitud alta → entropía media

        Cálculo:
          1. Sobel X, Y
          2. cv2.phase → ángulos [0, 360)
          3. Histograma de 36 bins (cada bin = 10°)
          4. Entropía de Shannon vectorizada con numpy
        """
        if roi_gray.size == 0:
            return 0, 0.0

        roi_f32 = roi_gray.astype(np.float32)
        gx = cv2.Sobel(roi_f32, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(roi_f32, cv2.CV_32F, 0, 1, ksize=3)

        magnitud = cv2.magnitude(gx, gy)
        angulos  = cv2.phase(gx, gy, angleInDegrees=True)   # [0, 360)

        # Solo consideramos gradientes con magnitud significativa
        # (ignoramos pixeles planos donde la orientación es ruido)
        mascara_significativa = magnitud > (magnitud.mean() * 0.5)
        if mascara_significativa.sum() < 50:
            return 0, 0.0

        angulos_validos = angulos[mascara_significativa]

        # Histograma de 36 bins. Reduzco a [0, 180) porque las orientaciones
        # son simétricas (gradiente +x es la misma "dirección" que -x para
        # propósitos de textura)
        angulos_mod180 = np.mod(angulos_validos, 180.0)
        hist, _ = np.histogram(angulos_mod180, bins=36, range=(0, 180))

        # Probabilidades + entropía de Shannon vectorizada
        total = hist.sum()
        if total == 0:
            return 0, 0.0
        prob = hist.astype(np.float64) / total
        # Evitar log(0): solo bins con prob > 0
        prob_nz = prob[prob > 0]
        entropia = float(-np.sum(prob_nz * np.log2(prob_nz)))

        voto = 1 if entropia > WaterSignature.THRESH_ENTROPIA_SOBEL else 0
        return voto, entropia

    # ── Criterio 3: Reflectividad HSV ────────────────────────────
    @staticmethod
    def criterio_reflectividad(roi_bgr: np.ndarray) -> Tuple[int, float]:
        """
        Agua refleja luz → V alto, S bajo (casi acromática)
        """
        if roi_bgr.size == 0:
            return 0, 0.0
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        v_mean = float(np.mean(hsv[:, :, 2])) / 255.0
        s_mean = float(np.mean(hsv[:, :, 1])) / 255.0

        es_brillante = v_mean >= WaterSignature.THRESH_HSV_V_MIN
        es_acromatica = s_mean <= WaterSignature.THRESH_HSV_S_MAX
        voto = 1 if (es_brillante and es_acromatica) else 0

        # Score combinado para reporte
        score = v_mean * (1.0 - s_mean)
        return voto, score

    # ── Criterio 4: Color dominante azulado/gris ─────────────────
    @staticmethod
    def criterio_color_dominante(roi_bgr: np.ndarray) -> Tuple[int, float]:
        """
        Agua refleja cielo / nubes → predominan tonos azul, gris, blanco.
        En OpenCV HSV, H = 0..180. Azul = 90..130. Gris/blanco = S muy bajo.
        """
        if roi_bgr.size == 0:
            return 0, 0.0
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        h = hsv[:, :, 0]
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]

        # Píxel acuoso plausible: en rango azul O acromático brillante
        es_azul         = (h >= 90) & (h <= 130) & (s > 30)
        es_acromatico   = (s < 40) & (v > 80)
        es_compatible   = es_azul | es_acromatico

        total_pixels = h.size
        if total_pixels == 0:
            return 0, 0.0
        ratio = float(es_compatible.sum()) / total_pixels

        voto = 1 if ratio >= WaterSignature.THRESH_AZUL_GRIS_RATIO else 0
        return voto, ratio

    # ── Criterio 5: Posición vertical del centroide de la caja ───
    @staticmethod
    def criterio_posicion(box_xyxy: list, frame_h: int) -> Tuple[int, float]:
        """
        Agua siempre va en la mitad inferior. Una pared lisa típicamente
        ocupa la mitad superior.
        """
        if frame_h == 0:
            return 0, 0.0
        y_centro = ((box_xyxy[1] + box_xyxy[3]) / 2.0) / frame_h
        voto = 1 if y_centro >= WaterSignature.THRESH_Y_CENTRO_MIN else 0
        return voto, y_centro

    # ── Evaluación completa ──────────────────────────────────────
    @staticmethod
    def evaluar(frame_bgr: np.ndarray, box_xyxy: list) -> dict:
        """
        Aplica los 5 criterios sobre una caja y retorna diccionario completo.
        """
        x1, y1, x2, y2 = [int(v) for v in box_xyxy]
        h, w = frame_bgr.shape[:2]
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(w, x2); y2 = min(h, y2)

        if x2 <= x1 or y2 <= y1:
            return {"votos": 0, "es_agua": False, "criterios": {}}

        roi_bgr  = frame_bgr[y1:y2, x1:x2]
        roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

        v1, val1 = WaterSignature.criterio_rugosidad(roi_gray)
        v2, val2 = WaterSignature.criterio_entropia_sobel(roi_gray)
        v3, val3 = WaterSignature.criterio_reflectividad(roi_bgr)
        v4, val4 = WaterSignature.criterio_color_dominante(roi_bgr)
        v5, val5 = WaterSignature.criterio_posicion(box_xyxy, h)

        votos = v1 + v2 + v3 + v4 + v5

        return {
            "votos":   votos,
            "es_agua": votos >= 3,        # umbral 3/5
            "criterios": {
                "rugosidad":   {"voto": v1, "valor": round(val1, 3)},
                "entropia":    {"voto": v2, "valor": round(val2, 3)},
                "reflectivo":  {"voto": v3, "valor": round(val3, 3)},
                "color":       {"voto": v4, "valor": round(val4, 3)},
                "posicion":    {"voto": v5, "valor": round(val5, 3)},
            }
        }


# ════════════════════════════════════════════════════════════════
#  Visual Proposer (sin cambios — genera candidatas crudas)
# ════════════════════════════════════════════════════════════════
class WaterVisualProposer:
    def __init__(self, config: Optional[WaterProposerConfig] = None):
        self.cfg = config or WaterProposerConfig()
        self._morph_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.cfg.morph_kernel_size, self.cfg.morph_kernel_size)
        )

    def proponer(self, frame_bgr: np.ndarray) -> list:
        h, w = frame_bgr.shape[:2]
        mask = self._mascara_visual(frame_bgr, h, w)
        return self._contornos_a_boxes(mask)

    def proponer_con_flujo(self, frame_bgr, frame_anterior_bgr) -> tuple:
        h, w = frame_bgr.shape[:2]
        mask_visual = self._mascara_visual(frame_bgr, h, w)
        mask_flow, flow_score = self._mascara_flujo_optico(
            frame_anterior_bgr, frame_bgr, h, w
        )
        mask_combinada = cv2.bitwise_or(mask_visual, mask_flow)
        return self._contornos_a_boxes(mask_combinada), flow_score

    def _mascara_visual(self, frame_bgr, h, w):
        gray  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        suave = cv2.GaussianBlur(gray, (self.cfg.texture_kernel, self.cfg.texture_kernel), 0)
        diff  = np.abs(gray - suave)
        _, mask_textura = cv2.threshold(
            diff.astype(np.uint8), int(self.cfg.texture_max_std), 255, cv2.THRESH_BINARY_INV
        )

        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        mask_refl = np.zeros((h, w), dtype=np.uint8)
        mask_refl[
            (hsv[:, :, 2] >= self.cfg.hsv_v_min) &
            (hsv[:, :, 1] <= self.cfg.hsv_s_max)
        ] = 255

        mask = cv2.bitwise_and(mask_textura, mask_refl)
        mask[:int(h * self.cfg.min_y_frac), :] = 0
        mask[int(h * self.cfg.max_y_frac):,  :] = 0

        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._morph_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  self._morph_kernel)
        return mask

    def _mascara_flujo_optico(self, frame_prev_bgr, frame_curr_bgr, h, w):
        g_prev = cv2.cvtColor(frame_prev_bgr, cv2.COLOR_BGR2GRAY)
        g_curr = cv2.cvtColor(frame_curr_bgr, cv2.COLOR_BGR2GRAY)

        flow = cv2.calcOpticalFlowFarneback(
            g_prev, g_curr, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )
        magnitud, angulo = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        magnitud[:int(h * self.cfg.min_y_frac), :] = 0

        p = self.cfg.flow_patch_size
        h_c = (h // p) * p
        w_c = (w // p) * p
        h_p = h_c // p
        w_p = w_c // p

        mag_blocks = magnitud[:h_c, :w_c].reshape(h_p, p, w_p, p)
        ang_blocks = angulo[:h_c,   :w_c].reshape(h_p, p, w_p, p)

        mov_fraction = (mag_blocks > self.cfg.flow_mag_min).mean(axis=(1, 3))
        std_ang      = ang_blocks.std(axis=(1, 3))
        coherencia   = np.clip(1.0 - std_ang / np.pi, 0.0, 1.0)

        validos = (mov_fraction >= 0.3) & (coherencia >= self.cfg.flow_coherence_min)
        global_flow_score = float(coherencia[validos].mean()) if validos.any() else 0.0

        mask = np.kron(validos.astype(np.uint8), np.ones((p, p), dtype=np.uint8)) * 255
        if mask.shape != (h, w):
            pad_h = h - mask.shape[0]
            pad_w = w - mask.shape[1]
            mask = np.pad(mask, ((0, pad_h), (0, pad_w)))

        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, self._morph_kernel)
        return mask, global_flow_score

    def _contornos_a_boxes(self, mask):
        contornos, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for cnt in contornos:
            if cv2.contourArea(cnt) < self.cfg.min_region_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            boxes.append([x, y, x + bw, y + bh])
        return boxes


class WaterScoreFusion:
    """Mantiene compatibilidad. Usado como bonus/penalty sobre score DINO."""
    def __init__(self, config: Optional[WaterProposerConfig] = None):
        self.cfg = config or WaterProposerConfig()

    def calcular(self, score_dino, score_visual, score_flow=0.0):
        w_total = self.cfg.w_visual + self.cfg.w_dino + self.cfg.w_flow
        score = (
            self.cfg.w_visual * score_visual +
            self.cfg.w_dino   * score_dino   +
            self.cfg.w_flow   * score_flow
        ) / w_total
        return float(np.clip(score, 0.0, 1.0))
