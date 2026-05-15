"""
water_proposer.py — Módulo de Propuestas Visuales de Agua
==========================================================
"""
import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional

@dataclass
class WaterProposerConfig:
    min_y_frac: float = 0.30
    max_y_frac: float = 1.00

    texture_kernel:  int   = 21
    # 🛡️ FIX: Umbral más estricto (18.0 -> 12.0) para rechazar asfalto liso mojado
    texture_max_std: float = 12.0

    hsv_v_min: int = 100
    hsv_s_max: int = 160

    morph_kernel_size: int = 25
    min_region_area:   int = 1200

    flow_mag_min:       float = 0.8
    flow_coherence_min: float = 0.70
    flow_patch_size:    int   = 32

    w_visual: float = 0.40
    w_dino:   float = 0.40
    w_flow:   float = 0.20
    fusion_threshold: float = 0.45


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

    def proponer_con_flujo(self, frame_bgr: np.ndarray, frame_anterior_bgr: np.ndarray) -> tuple:
        h, w = frame_bgr.shape[:2]
        mask_visual = self._mascara_visual(frame_bgr, h, w)
        mask_flow, flow_score = self._mascara_flujo_optico(frame_anterior_bgr, frame_bgr, h, w)
        mask_combinada = cv2.bitwise_or(mask_visual, mask_flow)
        return self._contornos_a_boxes(mask_combinada), flow_score

    def _mascara_visual(self, frame_bgr: np.ndarray, h: int, w: int) -> np.ndarray:
        gray  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        suave = cv2.GaussianBlur(gray, (self.cfg.texture_kernel, self.cfg.texture_kernel), 0)
        diff  = np.abs(gray - suave)
        _, mask_textura = cv2.threshold(
            diff.astype(np.uint8), int(self.cfg.texture_max_std), 255, cv2.THRESH_BINARY_INV
        )

        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        mask_reflectividad = np.zeros((h, w), dtype=np.uint8)
        mask_reflectividad[
            (hsv[:, :, 2] >= self.cfg.hsv_v_min) &
            (hsv[:, :, 1] <= self.cfg.hsv_s_max)
        ] = 255

        mask = cv2.bitwise_and(mask_textura, mask_reflectividad)
        mask[: int(h * self.cfg.min_y_frac), :] = 0
        mask[int(h * self.cfg.max_y_frac):,  :] = 0

        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._morph_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  self._morph_kernel)
        return mask

    def _mascara_flujo_optico(self, frame_prev_bgr: np.ndarray, frame_curr_bgr: np.ndarray, h: int, w: int) -> tuple:
        g_prev = cv2.cvtColor(frame_prev_bgr, cv2.COLOR_BGR2GRAY)
        g_curr = cv2.cvtColor(frame_curr_bgr, cv2.COLOR_BGR2GRAY)

        flow = cv2.calcOpticalFlowFarneback(
            g_prev, g_curr, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )

        magnitud, angulo = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        magnitud[: int(h * self.cfg.min_y_frac), :] = 0

        p = self.cfg.flow_patch_size
        h_c, w_c = (h // p) * p, (w // p) * p
        h_p, w_p = h_c // p, w_c // p

        mag_crop = magnitud[:h_c, :w_c]
        ang_crop = angulo[:h_c,   :w_c]

        mag_blocks = mag_crop.reshape(h_p, p, w_p, p)
        ang_blocks = ang_crop.reshape(h_p, p, w_p, p)

        mov_fraction = (mag_blocks > self.cfg.flow_mag_min).mean(axis=(1, 3))
        std_ang      = ang_blocks.std(axis=(1, 3))
        coherencia   = np.clip(1.0 - std_ang / np.pi, 0.0, 1.0)

        validos = (mov_fraction >= 0.3) & (coherencia >= self.cfg.flow_coherence_min)
        global_flow_score = float(coherencia[validos].mean()) if validos.any() else 0.0

        mask_coherente = np.kron(validos.astype(np.uint8), np.ones((p, p), dtype=np.uint8)) * 255
        if mask_coherente.shape != (h, w):
            pad_h = h - mask_coherente.shape[0]
            pad_w = w - mask_coherente.shape[1]
            mask_coherente = np.pad(mask_coherente, ((0, pad_h), (0, pad_w)))

        mask_coherente = cv2.morphologyEx(
            mask_coherente.astype(np.uint8), cv2.MORPH_CLOSE, self._morph_kernel
        )
        return mask_coherente, global_flow_score

    def _contornos_a_boxes(self, mask: np.ndarray) -> list:
        contornos, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for cnt in contornos:
            if cv2.contourArea(cnt) < self.cfg.min_region_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            boxes.append([x, y, x + bw, y + bh])
        return boxes


class WaterScoreFusion:
    def __init__(self, config: Optional[WaterProposerConfig] = None):
        self.cfg = config or WaterProposerConfig()

    def calcular(self, score_dino: float, score_visual: float, score_flow: float = 0.0) -> float:
        w_total = self.cfg.w_visual + self.cfg.w_dino + self.cfg.w_flow
        score   = (
            self.cfg.w_visual * score_visual +
            self.cfg.w_dino   * score_dino   +
            self.cfg.w_flow   * score_flow
        ) / w_total
        return float(np.clip(score, 0.0, 1.0))
