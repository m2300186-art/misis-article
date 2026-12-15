"""Имитация выхода детектора ключевых точек (для симуляционных экспериментов без нейросети).

Модель: гауссов шум с гетероскедастичными σ_i (сильнее у границ кадра), пропуски, выбросы.
Детектор «сообщает» предсказанную σ̂_i с мультипликативной ошибкой, а часть выбросов помечает
большой σ̂ (неполная калибровка неопределённости, как у реальной сети).
"""
import numpy as np

from .camera import visible_mask
from .pitch import KEYPOINTS


def simulate_detections(cam, rng, W, Hh, sigma0=1.5, p_out=0.05, p_miss=0.1, sig_mis=0.3, p_flag=0.6):
    uv, _ = cam.project_ground(KEYPOINTS)
    vis = visible_mask(cam, KEYPOINTS, W, Hh)
    ids = np.flatnonzero(vis)
    ids = ids[rng.random(len(ids)) > p_miss]
    n = len(ids)
    border = np.minimum.reduce([uv[ids, 0], W - 1 - uv[ids, 0], uv[ids, 1], Hh - 1 - uv[ids, 1]])
    s = np.exp(rng.normal(0, 0.5, n)) * (1 + np.exp(-np.maximum(border, 0) / 40.0))
    sig_true = sigma0 * s
    obs = uv[ids] + rng.normal(size=(n, 2)) * sig_true[:, None]
    out = rng.random(n) < p_out
    ang, mag = rng.uniform(0, 2 * np.pi, n), rng.uniform(15, 80, n)
    obs[out] += (np.c_[np.cos(ang), np.sin(ang)] * mag[:, None])[out]
    sig_pred = sig_true * np.exp(rng.normal(0, sig_mis, n))
    flagged = out & (rng.random(n) < p_flag)
    sig_pred[flagged] = rng.uniform(15, 40, flagged.sum())
    return ids, obs, sig_pred, sig_true, out


def sample_foot_point(cam, rng, W, Hh, tries=200):
    """Случайная точка земли внутри кадра и внутри поля: (пиксель, мировые xy)."""
    for _ in range(tries):
        p = np.array([rng.uniform(0.1 * W, 0.9 * W), rng.uniform(0.3 * Hh, 0.95 * Hh)])
        xy, ok = cam.backproject_ground(p[None])
        if ok[0] and abs(xy[0, 0]) < 52.5 and abs(xy[0, 1]) < 34.0:
            return p, xy[0]
    return None, None
