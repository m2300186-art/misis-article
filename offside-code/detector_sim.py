"""Параметрическая модель ошибок детектора ключевых точек.

Позволяет изучать калибровку по ошибкам детектора, статистику которых можно
либо задать, либо ОЦЕНИТЬ по реальным предсказаниям (colab/fit_error_model.py).

Ошибка точки k:  e = sigma_k * t_nu / sqrt(nu/(nu-2)),  sigma_k = sigma0 * s_k * (окклюзия ? occ_gain : 1),
s_k ~ LogNormal(0, hetero) - гетероскедастичность (размытие, дальность, край кадра).
Предсказанная детектором sigma_hat_k = sigma_k * exp(N(0, calib_tau)); calib_tau=inf -> константа.
Выбросы: с вероятностью outlier_rate смещение 15-120 px; swap_rate - подмена метки
симметричной точкой (X, Y или центральная симметрия) - типичная ошибка детекторов.
"""
from dataclasses import dataclass

import numpy as np

import pitch_model as pm
from camera import IMG_H, IMG_W


@dataclass(frozen=True)
class Profile:
    name: str
    sigma0: float = 1.5
    hetero: float = 0.5
    nu: float = 4.0
    occ_gain: float = 2.5
    p_miss: float = 0.08
    p_miss_occ: float = 0.6
    p_miss_edge: float = 0.35
    outlier_rate: float = 0.04
    swap_rate: float = 0.02
    calib_tau: float = 0.3          # 0 - идеально калиброванная sigma_hat; inf - не информативна
    rho: float = 0.0                # доля дисперсии ошибки, устойчивой во времени (в пределах клипа)


PROFILES = {
    "good": Profile("good", sigma0=1.0, outlier_rate=0.02, swap_rate=0.01, p_miss=0.05),
    "medium": Profile("medium", sigma0=2.0, outlier_rate=0.05, swap_rate=0.03, p_miss=0.10),
    "poor": Profile("poor", sigma0=4.0, outlier_rate=0.10, swap_rate=0.06, p_miss=0.18, p_miss_occ=0.75),
}


def simulate(frame, prof: Profile, rng, persist=None):
    """Возвращает (ids, uv (n,2), sigma_hat (n,)) для кадра аннотаций."""
    ids, uv, sg = [], [], []
    for k in frame["keypoints"]:
        if not k["visible"]:
            continue
        occ = k["occluded"]
        edge = min(k["x"], IMG_W - k["x"], k["y"], IMG_H - k["y"]) < 20
        pm_ = prof.p_miss_occ if occ else prof.p_miss
        if edge:
            pm_ = max(pm_, prof.p_miss_edge)
        if rng.random() < pm_:
            continue
        s_k = prof.sigma0 * np.exp(rng.normal(0, prof.hetero)) * (prof.occ_gain if occ else 1.0)
        nu = prof.nu
        e = rng.standard_t(nu, 2) / np.sqrt(nu / (nu - 2))
        if prof.rho > 0 and persist is not None:
            b = np.random.default_rng([persist[0], persist[1], 991, k["id"]]).standard_normal(2)
            e = np.sqrt(prof.rho) * b + np.sqrt(1 - prof.rho) * e
        e = e * s_k
        p = np.array([k["x"], k["y"]]) + e
        lab = k["id"]
        if rng.random() < prof.outlier_rate:
            ang = rng.uniform(0, 2 * np.pi)
            p = p + rng.uniform(15, 120) * np.array([np.cos(ang), np.sin(ang)])
        if rng.random() < prof.swap_rate:
            lab = int(rng.choice([pm.MIRROR_X[lab], pm.MIRROR_Y[lab], pm.MIRROR_XY[lab]]))
        if np.isinf(prof.calib_tau):
            sh = 2.0
        else:
            sh = s_k * np.exp(rng.normal(0, prof.calib_tau))
        ids.append(lab); uv.append(p); sg.append(sh)
    return np.array(ids, int), np.array(uv, float).reshape(-1, 2), np.array(sg, float)
