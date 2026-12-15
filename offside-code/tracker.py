"""Фильтр Калмана по параметрам гомографии (модель постоянной скорости).

Измерение - theta_t (8 параметров) со своей ковариацией R_t из подгонки по кадру:
кадры с малым числом точек получают большую R_t и меньше влияют на состояние.
Строб по Махаланобису отбрасывает грубые ошибки (например, подмена меток).
"""
import numpy as np

CHI2_8_999 = 26.12


class HomographyKF:
    def __init__(self, acc_sigma, kappa=1.0, gate=CHI2_8_999, vel0_sigma=None, reinit_after=3):
        self.a = np.asarray(acc_sigma, float) * kappa      # (8,) ско ускорения параметра за кадр^2
        self.gate = gate
        self.reinit_after = reinit_after
        self.x = None
        self.P = None
        self.rejected = 0
        self.vel0 = vel0_sigma if vel0_sigma is not None else 5 * self.a

    def _predict(self):
        n = 8
        F = np.eye(2 * n); F[:n, n:] = np.eye(n)
        Q = np.zeros((2 * n, 2 * n))
        for i in range(n):
            q = self.a[i] ** 2
            Q[i, i] = q / 3; Q[i, n + i] = Q[n + i, i] = q / 2; Q[n + i, n + i] = q
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def _init(self, th, R):
        self.x = np.concatenate([th, np.zeros(8)])
        self.P = np.zeros((16, 16))
        self.P[:8, :8] = R
        self.P[8:, 8:] = np.diag(self.vel0 ** 2)
        self.rejected = 0

    def step(self, th=None, R=None):
        """th, R - измерение (или None, если подгонка не удалась)."""
        if self.x is None:
            if th is None:
                return None, None
            self._init(th, R)
            return self.x[:8].copy(), self.P[:8, :8].copy()
        self._predict()
        if th is not None:
            Hm = np.zeros((8, 16)); Hm[:, :8] = np.eye(8)
            S = Hm @ self.P @ Hm.T + R
            y = th - self.x[:8]
            try:
                m2 = float(y @ np.linalg.solve(S, y))
            except np.linalg.LinAlgError:
                m2 = np.inf
            if m2 <= self.gate:
                K = self.P @ Hm.T @ np.linalg.inv(S)
                self.x = self.x + K @ y
                I = np.eye(16)
                self.P = (I - K @ Hm) @ self.P @ (I - K @ Hm).T + K @ R @ K.T
                self.rejected = 0
            else:
                self.rejected += 1
                if self.rejected >= self.reinit_after:
                    self._init(th, R)
        return self.x[:8].copy(), self.P[:8, :8].copy()
