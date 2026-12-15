"""Модель камеры (pinhole) и генератор траекторий вещательной камеры."""
import numpy as np

IMG_W, IMG_H = 1280, 720
NEAR = 0.5


def look_at_R(C, T, roll=0.0):
    f = np.asarray(T, float) - np.asarray(C, float)
    f /= np.linalg.norm(f)
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(f, up)
    right /= np.linalg.norm(right)
    down = np.cross(f, right)
    R = np.stack([right, down, f])
    c, s = np.cos(roll), np.sin(roll)
    Rr = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return Rr @ R


class Camera:
    def __init__(self, C, R, f, cx=IMG_W / 2, cy=IMG_H / 2):
        self.C = np.asarray(C, float)
        self.R = np.asarray(R, float)
        self.f, self.cx, self.cy = float(f), cx, cy
        self.K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])

    def to_cam(self, Xw):
        return (np.asarray(Xw, float) - self.C) @ self.R.T

    def project(self, Xw):
        """Xw (N,3) -> uv (N,2), глубина (N,)."""
        Xc = self.to_cam(Xw)
        z = Xc[:, 2]
        zz = np.where(np.abs(z) < 1e-9, 1e-9, z)
        uv = np.stack([self.f * Xc[:, 0] / zz + self.cx,
                       self.f * Xc[:, 1] / zz + self.cy], 1)
        return uv, z

    def project_ground(self, XY):
        XY = np.asarray(XY, float)
        return self.project(np.c_[XY, np.zeros(len(XY))])

    @property
    def H(self):
        """Гомография поле (X,Y,1) -> пиксель."""
        t = -self.R @ self.C
        H = self.K @ np.stack([self.R[:, 0], self.R[:, 1], t], 1)
        return H / H[2, 2]


def in_image(uv, depth, margin=0.0):
    return ((depth > NEAR) & (uv[:, 0] >= margin) & (uv[:, 0] < IMG_W - margin)
            & (uv[:, 1] >= margin) & (uv[:, 1] < IMG_H - margin))


def sample_clip_cameras(rng, n_frames=30, fps=25.0):
    """Траектория камеры одного клипа: фиксированная позиция, плавное
    панорамирование/наклон (движение точки взгляда), зум, лёгкий крен и тряска.
    Возвращает список Camera и словарь параметров клипа."""
    side = rng.choice([-1.0, 1.0])
    kind = rng.choice(["main", "high", "wide"], p=[0.6, 0.25, 0.15])
    if kind == "main":
        cx_, dist, hgt = rng.uniform(-20, 20), rng.uniform(10, 30), rng.uniform(12, 26)
        hfov = rng.uniform(18, 48)
    elif kind == "high":
        cx_, dist, hgt = rng.uniform(-15, 15), rng.uniform(15, 40), rng.uniform(28, 45)
        hfov = rng.uniform(25, 55)
    else:
        cx_, dist, hgt = rng.uniform(-10, 10), rng.uniform(25, 50), rng.uniform(25, 40)
        hfov = rng.uniform(45, 70)
    C = np.array([cx_, side * (34.0 + dist), hgt])
    f0 = (IMG_W / 2) / np.tan(np.deg2rad(hfov) / 2)
    T0 = np.array([rng.uniform(-42, 42), rng.uniform(-8, 8) * (-side) * -1, 0.0])
    # скорость взгляда (м/с) - процесс Орнштейна-Уленбека
    v = np.array([rng.normal(0, 4.0), rng.normal(0, 1.5)])
    zoom_rate = rng.uniform(-0.10, 0.10)            # относительное изменение за клип
    roll0 = np.deg2rad(rng.uniform(-1.2, 1.2))
    shake_amp = np.deg2rad(rng.uniform(0.0, 0.08))
    shake_ph = rng.uniform(0, 2 * np.pi, 2)
    dt = 1.0 / fps
    cams, T = [], T0[:2].copy()
    for t in range(n_frames):
        v = 0.97 * v + rng.normal(0, [0.35, 0.12])
        T = T + v * dt
        T = np.clip(T, [-52.5, -30], [52.5, 30])
        ff = f0 * (1 + zoom_rate * t / max(n_frames - 1, 1))
        Tw = np.array([T[0], T[1], 0.0])
        # тряска: малое смещение точки взгляда
        sh = shake_amp * np.array([np.sin(0.9 * t + shake_ph[0]), np.sin(1.3 * t + shake_ph[1])])
        Tw = Tw + np.array([sh[0], sh[1], 0.0]) * np.linalg.norm(Tw - C)
        R = look_at_R(C, Tw, roll0 + 0.3 * sh[0])
        cams.append(Camera(C, R, ff))
    info = dict(kind=str(kind), side=float(side), hfov0=float(hfov),
                C=C.tolist(), zoom_rate=float(zoom_rate))
    return cams, info
