"""Модель камеры (pinhole) и генератор случайных «телевизионных» камер и траекторий."""
from dataclasses import dataclass

import numpy as np

from .pitch import ANCHORS, HW, KEYPOINTS


class Camera:
    """x_cam = R (X - C); пиксель = K x_cam. Ось камеры: x вправо, y вниз, z вперёд."""

    def __init__(self, K, R, C):
        self.K = np.asarray(K, float)
        self.R = np.asarray(R, float)
        self.C = np.asarray(C, float)

    @property
    def P(self):
        return self.K @ np.c_[self.R, -self.R @ self.C]

    @property
    def H(self):
        """Гомография плоскости земли (x, y, 1) -> пиксель, нормирована H[2,2] = 1."""
        P = self.P
        H = P[:, [0, 1, 3]]
        return H / H[2, 2]

    def project(self, X3):
        Xc = (self.R @ (np.asarray(X3, float) - self.C).T).T
        uvw = (self.K @ Xc.T).T
        return uvw[:, :2] / uvw[:, 2:3], Xc[:, 2]

    def project_ground(self, XY):
        XY = np.asarray(XY, float)
        return self.project(np.c_[XY, np.zeros(len(XY))])

    def backproject_ground(self, uv):
        uv = np.asarray(uv, float)
        d_cam = np.linalg.solve(self.K, np.c_[uv, np.ones(len(uv))].T).T
        d = (self.R.T @ d_cam.T).T
        with np.errstate(divide='ignore', invalid='ignore'):
            s = -self.C[2] / d[:, 2]
        valid = np.isfinite(s) & (s > 0)
        XY = (self.C + np.nan_to_num(s)[:, None] * d)[:, :2]
        return XY, valid

    def ground_front_mask(self, W, Hh):
        """Пиксели, лучи которых пересекают землю перед камерой (ниже горизонта)."""
        u, v = np.meshgrid(np.arange(W), np.arange(Hh))
        pts = np.stack([u.ravel(), v.ravel(), np.ones(u.size)], 0)
        d_cam = np.linalg.solve(self.K, pts)
        dz = self.R[:, 2] @ d_cam
        return (dz < 0).reshape(Hh, W)


def look_at(C, target, f, cx, cy, roll=0.0):
    C = np.asarray(C, float)
    fwd = np.asarray(target, float) - C
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    if roll:
        c, s = np.cos(roll), np.sin(roll)
        right, down = c * right + s * down, -s * right + c * down
    R = np.stack([right, down, fwd])
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    return Camera(K, R, C)


def make_camera(C, target, fov_deg, W, Hh, roll=0.0):
    f = (W / 2) / np.tan(np.radians(fov_deg) / 2)
    return look_at(C, target, f, (W - 1) / 2, (Hh - 1) / 2, roll)


def visible_mask(cam, XY, W, Hh):
    uv, d = cam.project_ground(XY)
    return (d > 0) & (uv[:, 0] >= 0) & (uv[:, 0] <= W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= Hh - 1)


def camera_ok(cam, W, Hh, min_kp=6):
    _, d_a = cam.project_ground(ANCHORS)
    if (d_a <= 0).any():
        return False
    return visible_mask(cam, KEYPOINTS, W, Hh).sum() >= min_kp


@dataclass
class Rig:
    C: np.ndarray
    target: np.ndarray
    fov: float
    roll: float
    W: int
    Hh: int

    def camera(self):
        return make_camera(self.C, self.target, self.fov, self.W, self.Hh, self.roll)


def sample_rig(rng, W=960, Hh=540, min_kp=6, fov_range=(10.0, 48.0)):
    for _ in range(2000):
        tx, ty = rng.uniform(-45, 45), rng.uniform(-12, 12)
        if rng.random() < 0.7:  # основная камера: у бровки, около центра поля, высоко
            cxw, cyw, cz = rng.normal(0, 10), -(HW + rng.uniform(12, 30)), rng.uniform(14, 28)
        else:
            cxw = np.clip(tx + rng.uniform(-35, 35), -75, 75)
            cyw, cz = -(HW + rng.uniform(8, 45)), rng.uniform(9, 32)
        fov = float(np.exp(rng.uniform(np.log(fov_range[0]), np.log(fov_range[1]))))
        rig = Rig(np.array([cxw, cyw, cz]), np.array([tx, ty, 0.0]), fov, rng.normal(0, 0.012), W, Hh)
        if camera_ok(rig.camera(), W, Hh, min_kp):
            return rig
    raise RuntimeError('не удалось сгенерировать камеру')


def sample_camera(rng, W=960, Hh=540, min_kp=6):
    return sample_rig(rng, W, Hh, min_kp).camera()


def sample_sequence(rng, T=100, fps=25.0, W=960, Hh=540, fov_range=(18.0, 48.0)):
    """Траектория камеры на штативе: панорамирование (процесс Орнштейна-Уленбека), плавный зум, дрожание.

    Кадры с очень сильным приближением (мало разметки) не исключаются полностью: зум дрейфует в
    пределах [0.8*fov_min, fov_max], поэтому доля кадров без калибровки остаётся реалистичной.
    """
    dt = 1.0 / fps
    lo, hi = np.log(0.8 * fov_range[0]), np.log(fov_range[1])
    for _ in range(200):
        rig = sample_rig(rng, W, Hh, min_kp=8, fov_range=fov_range)
        t = rig.target.copy()
        v = np.zeros(2)
        logf0 = np.log(rig.fov)
        logf = logf0
        cams, ok = [], True
        for _k in range(T):
            v += -0.6 * v * dt + np.array([6.0, 1.0]) * np.sqrt(dt) * rng.normal(size=2)
            t[:2] += v * dt
            t[0] = np.clip(t[0], -50, 50)
            t[1] = np.clip(t[1], -15, 15)
            logf += -0.3 * (logf - logf0) * dt + 0.05 * np.sqrt(dt) * rng.normal()
            logf = float(np.clip(logf, lo, hi))
            dist = np.linalg.norm(t - rig.C)
            tj = t + rng.normal(0, 0.0005 * dist, size=3) * np.array([1, 1, 0])
            cam = make_camera(rig.C, tj, float(np.exp(logf)), W, Hh, rig.roll)
            if (cam.project_ground(ANCHORS)[1] <= 0).any():
                ok = False
                break
            cams.append(cam)
        if ok:
            return cams
    raise RuntimeError('не удалось сгенерировать последовательность')
