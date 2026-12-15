"""Темпоральная фильтрация гомографии.

Состояние фильтра — проекции четырёх якорных точек поля в пикселях (8 чисел). В этой параметризации
единицы измерения однородны (пиксели), а H восстанавливается из них точным решением 8x8.
Измерение: H и ковариация Σ_h из покадровой оценки. Есть гейтинг по расстоянию Махаланобиса
(смена плана/выброс) и предсказание без измерения (кадры, где калибровка не удалась).
"""
import numpy as np

from .homography import project, proj_jacobian
from .pitch import ANCHORS

CHI2_8_999 = 26.12


def h_to_theta(H):
    uv, w = project(H, ANCHORS)
    if (w <= 0).any() or not np.isfinite(uv).all():
        return None
    return uv.ravel()


def theta_to_h(theta):
    uv = theta.reshape(4, 2)
    X, Y = ANCHORS[:, 0], ANCHORS[:, 1]
    A = np.zeros((8, 8))
    b = np.zeros(8)
    for k in range(4):
        u, v = uv[k]
        A[2 * k] = [X[k], Y[k], 1, 0, 0, 0, -u * X[k], -u * Y[k]]
        A[2 * k + 1] = [0, 0, 0, X[k], Y[k], 1, -v * X[k], -v * Y[k]]
        b[2 * k], b[2 * k + 1] = u, v
    try:
        h = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None
    return np.append(h, 1.0).reshape(3, 3)


def jac_theta_h(H):
    J, _, _ = proj_jacobian(H, ANCHORS)
    return J.reshape(8, 8)


def cov_h_to_theta(H, Sh):
    J = jac_theta_h(H)
    return J @ Sh @ J.T


def cov_theta_to_h(H, St):
    Ji = np.linalg.inv(jac_theta_h(H))
    return Ji @ St @ Ji.T


class AnchorKalman:
    def __init__(self, sigma_a=300.0, use_velocity=True, gate=CHI2_8_999, max_miss=5, r_floor=0.25):
        self.sigma_a, self.use_v, self.gate = sigma_a, use_velocity, gate
        self.max_miss, self.r_floor = max_miss, r_floor
        self.x = self.P = None
        self.miss = 0
        self.n = 16 if use_velocity else 8

    def _init(self, th, Rm):
        self.x = np.zeros(self.n)
        self.x[:8] = th
        self.P = np.eye(self.n) * 300.0 ** 2
        self.P[:8, :8] = Rm
        self.miss = 0

    def step(self, dt, H_meas=None, Sh_meas=None):
        """Один кадр. Возвращает (H, Sh) после фильтрации либо (None, None) пока нет состояния."""
        if self.x is not None:
            if self.use_v:
                F = np.eye(16)
                F[:8, 8:] = dt * np.eye(8)
                q = self.sigma_a ** 2
                Q = np.zeros((16, 16))
                Q[:8, :8] = q * dt ** 4 / 4 * np.eye(8)
                Q[:8, 8:] = Q[8:, :8] = q * dt ** 3 / 2 * np.eye(8)
                Q[8:, 8:] = q * dt ** 2 * np.eye(8)
            else:
                F = np.eye(8)
                Q = (self.sigma_a * dt) ** 2 * np.eye(8)
            self.x = F @ self.x
            self.P = F @ self.P @ F.T + Q
        th = h_to_theta(H_meas) if H_meas is not None else None
        if th is None:
            self.miss += 1
        else:
            Rm = cov_h_to_theta(H_meas, Sh_meas) + self.r_floor * np.eye(8)
            if self.x is None:
                self._init(th, Rm)
            else:
                Hm = np.zeros((8, self.n))
                Hm[:, :8] = np.eye(8)
                y = th - Hm @ self.x
                S = Hm @ self.P @ Hm.T + Rm
                d2 = float(y @ np.linalg.solve(S, y))
                if d2 > self.gate:
                    self.miss += 1
                    if self.miss > self.max_miss:
                        self._init(th, Rm)
                else:
                    Kg = self.P @ Hm.T @ np.linalg.inv(S)
                    self.x = self.x + Kg @ y
                    I_KH = np.eye(self.n) - Kg @ Hm
                    self.P = I_KH @ self.P @ I_KH.T + Kg @ Rm @ Kg.T
                    self.miss = 0
        return self.state()

    def state(self):
        if self.x is None:
            return None, None
        H = theta_to_h(self.x[:8])
        if H is None:
            return None, None
        return H, cov_theta_to_h(H, self.P[:8, :8])


class AnchorEMA:
    """Базовая линия: экспоненциальное сглаживание якорей (без модели неопределённости)."""

    def __init__(self, alpha=0.5):
        self.alpha, self.th, self.Sh = alpha, None, None

    def step(self, dt, H_meas=None, Sh_meas=None):
        th = h_to_theta(H_meas) if H_meas is not None else None
        if th is not None:
            self.th = th if self.th is None else self.alpha * th + (1 - self.alpha) * self.th
            self.Sh = Sh_meas
        if self.th is None:
            return None, None
        return theta_to_h(self.th), self.Sh
