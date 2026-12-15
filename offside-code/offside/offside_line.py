"""Линия офсайда: положение по точке касания земли, распространение неопределённости, метрики ошибки."""
import numpy as np

from .homography import project
from .pitch import HW


def foot_to_pitch(H, p):
    """Пиксель p -> координаты на поле (x, y) в метрах."""
    q = np.linalg.solve(H, np.array([p[0], p[1], 1.0]))
    return q[:2] / q[2]


def x_and_sigma(H, Sh, p, sig_p=2.0):
    """Позиция линии офсайда x0 (м) и её стандартное отклонение (метод дельты).

    H: гомография (H[2,2]=1); Sh: ковариация h = H.flat[:8]; p: пиксель точки касания земли
    последним защитником; sig_p: СКО положения этой точки в пикселях.
    """
    Hi = np.linalg.inv(H)
    q = Hi @ np.array([p[0], p[1], 1.0])
    x = q[0] / q[2]
    g = np.zeros(8)
    for j in range(8):
        E = np.zeros((3, 3))
        E.flat[j] = 1.0
        dq = -Hi @ E @ q
        g[j] = (dq[0] * q[2] - q[0] * dq[2]) / q[2] ** 2
    dqp = Hi[:, :2]
    gp = (dqp[0] * q[2] - q[0] * dqp[2]) / q[2] ** 2
    var = g @ Sh @ g + sig_p ** 2 * (gp @ gp)
    return float(x), float(np.sqrt(max(var, 0.0)))


def line_pixels(H, x0, n=64):
    """Изображение линии x = x0 (параллельна линии ворот) на всём поле: (n,2) пикселей."""
    ys = np.linspace(-HW, HW, n)
    uv, w = project(H, np.c_[np.full(n, x0), ys])
    return uv[w > 0]


def line_error(H_hat, H_true, x0_hat, x0_true, W, Hh, n=200):
    """Средняя |ошибка| линии (м) в метрике истинного поля по видимой части линии.

    Нарисованная линия — образ x = x0_hat под H_hat. Её пиксели переносятся на поле истинной H и
    сравниваются с истинной прямой x = x0_true. Учитывает и сдвиг, и наклон линии.
    """
    ys = np.linspace(-HW, HW, n)
    uv, w = project(H_hat, np.c_[np.full(n, x0_hat), ys])
    m = (w > 0) & (uv[:, 0] >= 0) & (uv[:, 0] <= W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= Hh - 1)
    if m.sum() < 2:
        return np.nan
    q = (np.linalg.inv(H_true) @ np.c_[uv[m], np.ones(m.sum())].T).T
    return float(np.mean(np.abs(q[:, 0] / q[:, 2] - x0_true)))
