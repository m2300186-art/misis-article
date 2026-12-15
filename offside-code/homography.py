"""Оценка гомографии поле->изображение по ключевым точкам с неопределённостью.

Предложенный метод UA-Offside (Uncertainty-Aware homography + propagation):
  1. MSAC по расстоянию Махаланобиса с индивидуальными sigma_i детектора;
  2. взвешенное нелинейное МНК (LM, робастная функция потерь) в нормированных координатах;
  3. ковариация параметров гомографии Cov(theta) = s^2 (J^T J)^-1;
  4. перенос ковариации на положение линии офсайда X = const и на разность
     положений двух игроков (общие ошибки калибровки частично сокращаются).
"""
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import least_squares

import pitch_model as pm
from camera import IMG_H, IMG_W

CHI2_2D_99 = 9.21
SW = 50.0                 # масштаб координат поля
SI = 1000.0               # масштаб пикселей

S_W = np.diag([1 / SW, 1 / SW, 1.0])
S_I = np.array([[1 / SI, 0, -IMG_W / 2 / SI], [0, 1 / SI, -IMG_H / 2 / SI], [0, 0, 1.0]])
S_I_INV = np.linalg.inv(S_I)


def norm_world(xy):
    return np.asarray(xy, float) / SW


def norm_pix(uv):
    return (np.asarray(uv, float) - [IMG_W / 2, IMG_H / 2]) / SI


def theta_to_Hn(th):
    return np.append(th, 1.0).reshape(3, 3)


def Hn_to_theta(Hn):
    Hn = Hn / Hn[2, 2]
    return Hn.ravel()[:8].copy()


def H_to_theta(H):
    """Пиксельная гомография (поле->пиксель) -> параметры в нормированном виде."""
    Hn = S_I @ H @ np.linalg.inv(S_W)
    return Hn_to_theta(Hn)


def theta_to_H(th):
    return S_I_INV @ theta_to_Hn(th) @ S_W


def apply_Hn(th, xn):
    Hn = theta_to_Hn(th)
    p = xn @ Hn[:, :2].T + Hn[:, 2]
    return p[:, :2] / p[:, 2:3]


# ------------------------------------------------------------------ DLT
def dlt(xn, pn, w=None):
    n = len(xn)
    A = np.zeros((2 * n, 9))
    x, y = xn[:, 0], xn[:, 1]
    u, v = pn[:, 0], pn[:, 1]
    A[0::2, 0], A[0::2, 1], A[0::2, 2] = x, y, 1
    A[0::2, 6], A[0::2, 7], A[0::2, 8] = -u * x, -u * y, -u
    A[1::2, 3], A[1::2, 4], A[1::2, 5] = x, y, 1
    A[1::2, 6], A[1::2, 7], A[1::2, 8] = -v * x, -v * y, -v
    if w is not None:
        A = A * np.repeat(w, 2)[:, None]
    _, _, Vt = np.linalg.svd(A)
    h = Vt[-1]
    if abs(h[8]) < 1e-12:
        return None
    return Hn_to_theta(h.reshape(3, 3))


def _batch_minimal(xn, pn, idx):
    """Пакетное решение гомографии по 4 точкам. idx (M,4). Возвращает theta (M,8)."""
    M = len(idx)
    x, y = xn[idx, 0], xn[idx, 1]
    u, v = pn[idx, 0], pn[idx, 1]
    A = np.zeros((M, 8, 8)); b = np.zeros((M, 8))
    for k in range(4):
        A[:, 2 * k, 0], A[:, 2 * k, 1], A[:, 2 * k, 2] = x[:, k], y[:, k], 1
        A[:, 2 * k, 6], A[:, 2 * k, 7] = -u[:, k] * x[:, k], -u[:, k] * y[:, k]
        A[:, 2 * k + 1, 3], A[:, 2 * k + 1, 4], A[:, 2 * k + 1, 5] = x[:, k], y[:, k], 1
        A[:, 2 * k + 1, 6], A[:, 2 * k + 1, 7] = -v[:, k] * x[:, k], -v[:, k] * y[:, k]
        b[:, 2 * k], b[:, 2 * k + 1] = u[:, k], v[:, k]
    det = np.linalg.det(A)
    ok = np.abs(det) > 1e-9
    th = np.full((M, 8), np.nan)
    if ok.any():
        th[ok] = np.linalg.solve(A[ok], b[ok][..., None])[..., 0]
    return th


def _reproj_batch(th, xn):
    """th (M,8), xn (N,2) -> (M,N,2) нормированные пиксели; плохие -> inf."""
    M = len(th)
    Hn = np.concatenate([th, np.ones((M, 1))], 1).reshape(M, 3, 3)
    p = np.einsum("mij,nj->mni", Hn[:, :, :2], xn) + Hn[:, None, :, 2]
    w = p[..., 2:3]
    w = np.where(np.abs(w) < 1e-9, 1e-9, w)
    return p[..., :2] / w, w[..., 0]


# ------------------------------------------------------------------ Результат
@dataclass
class Fit:
    theta: np.ndarray               # (8,) нормированные параметры
    cov: np.ndarray                 # (8,8)
    inliers: np.ndarray             # булева маска по детекциям
    n_in: int
    rss: float = 0.0
    ok: bool = True

    @property
    def H(self):
        return theta_to_H(self.theta)


def usable(f):
    """Подгонка пригодна для дальнейшего использования (невырожденная гомография)."""
    if f is None or not np.isfinite(f.theta).all():
        return False
    Hn = theta_to_Hn(f.theta)
    return bool(abs(np.linalg.det(Hn)) > 1e-9 and np.linalg.cond(Hn) < 1e10 and np.isfinite(f.cov).all())


def plausible(th):
    """Проверка физической правдоподобности: поле перед камерой, нет отражения."""
    Hn = theta_to_Hn(th)
    # углы поля должны отображаться с положительным w и сохранять ориентацию
    c = np.array([[-52.5, -34], [52.5, -34], [52.5, 34], [-52.5, 34], [0, 0]]) / SW
    p = c @ Hn[:, :2].T + Hn[:, 2]
    if np.any(p[:, 2] <= 0) and np.any(p[:, 2] >= 0):
        # смешанные знаки: часть поля за камерой - допустимо, но центр должен быть впереди
        if p[4, 2] <= 0:
            return False
    return bool(np.isfinite(Hn).all() and abs(np.linalg.det(Hn)) > 1e-12)


# ------------------------------------------------------------------ Метод
def fit_ua(ids, uv, sigma, n_iter=400, rng=None, sigma_floor=0.7, use_sigma=True,
           robust_loss="cauchy", refine=True, tau2=CHI2_2D_99, min_inl=5, sigma_sys=0.0):
    """UA-Offside: MSAC (Махаланобис) + взвешенное LM + ковариация."""
    rng = rng or np.random.default_rng(0)
    n = len(ids)
    if n < 4:
        return None
    xn = norm_world(pm.KP_WORLD[ids])
    pn = norm_pix(uv)
    sg = np.maximum(np.asarray(sigma, float), sigma_floor) if use_sigma else np.full(n, 2.0)
    sg = np.sqrt(sg ** 2 + sigma_sys ** 2)      # + неучтённая систематическая ошибка (дисторсия, шум разметки)
    sg_n = sg / SI

    # --- MSAC
    M = min(n_iter, 4000)
    if n == 4:
        idx = np.array([[0, 1, 2, 3]])
    else:
        idx = np.stack([rng.choice(n, 4, replace=False) for _ in range(M)])
    th = _batch_minimal(xn, pn, idx)
    good = ~np.isnan(th).any(1)
    th, idx = th[good], idx[good]
    if len(th) == 0:
        return None
    proj, w = _reproj_batch(th, xn)
    d2 = (((proj - pn[None]) / sg_n[None, :, None]) ** 2).sum(-1)
    d2 = np.where((w > 0) | (np.abs(w) < 1e-9), d2, np.inf)
    cost = np.minimum(d2, tau2).sum(1)
    order = np.argsort(cost)
    best = None
    for j in order[:8]:
        if plausible(th[j]):
            best = j
            break
    if best is None:
        return None
    inl = d2[best] < tau2
    theta = th[best]
    if inl.sum() < 4:
        return None

    def resid(t, sel):
        pr = apply_Hn(t, xn[sel])
        return ((pr - pn[sel]) / sg_n[sel, None]).ravel()

    # --- уточнение: пересчёт inlier'ов + взвешенный LM
    for _ in range(3):
        sel = np.where(inl)[0]
        if len(sel) < 4:
            break
        if refine:
            r = least_squares(resid, theta, args=(sel,), loss=robust_loss, f_scale=2.0,
                              method="trf", x_scale="jac", max_nfev=60)
            theta = r.x
        pr = apply_Hn(theta, xn)
        d2 = (((pr - pn) / sg_n[:, None]) ** 2).sum(1)
        new = d2 < tau2
        if (new == inl).all():
            break
        inl = new
    sel = np.where(inl)[0]
    if len(sel) < min_inl:
        return None
    # --- ковариация (Гаусс-Ньютон по inlier'ам, плоская функция невязок)
    J = _num_jac(lambda t: resid(t, sel), theta)
    rr = resid(theta, sel)
    dof = max(2 * len(sel) - 8, 1)
    s2 = max(1.0, float(rr @ rr) / dof)
    JtJ = J.T @ J + 1e-9 * np.eye(8)
    try:
        cov = s2 * np.linalg.inv(JtJ)
    except np.linalg.LinAlgError:
        return None
    return Fit(theta=theta, cov=cov, inliers=inl, n_in=int(len(sel)), rss=float(rr @ rr))


def _num_jac(f, x, eps=1e-6):
    f0 = f(x)
    J = np.zeros((len(f0), len(x)))
    for i in range(len(x)):
        d = np.zeros_like(x); h = eps * max(1.0, abs(x[i])); d[i] = h
        J[:, i] = (f(x + d) - f(x - d)) / (2 * h)
    return J


# ------------------------------------------------------------------ Базовые методы
def fit_dlt_all(ids, uv, sigma=None, **kw):
    if len(ids) < 4:
        return None
    th = dlt(norm_world(pm.KP_WORLD[ids]), norm_pix(uv))
    if th is None:
        return None
    return Fit(theta=th, cov=np.eye(8) * 1e-6, inliers=np.ones(len(ids), bool), n_in=len(ids))


def _cv_fit(ids, uv, method, thr):
    if len(ids) < 4:
        return None
    src = pm.KP_WORLD[ids].astype(np.float64)
    H, mask = cv2.findHomography(src, np.asarray(uv, np.float64), method, thr,
                                 maxIters=2000, confidence=0.995)
    if H is None or not np.isfinite(H).all() or abs(H[2, 2]) < 1e-12:
        return None
    th = H_to_theta(H)
    if not np.isfinite(th).all():
        return None
    inl = mask.ravel().astype(bool) if mask is not None else np.ones(len(ids), bool)
    return Fit(theta=th, cov=np.eye(8) * 1e-6, inliers=inl, n_in=int(inl.sum()))


def fit_ransac_cv(ids, uv, sigma=None, thr=5.0, **kw):
    return _cv_fit(ids, uv, cv2.RANSAC, thr)


def fit_lmeds(ids, uv, sigma=None, **kw):
    """LMedS (OpenCV). Семейство USAC (в т.ч. MAGSAC++) в OpenCV 5.0 на наборах
    коллинеарных точек разметки возвращает пустой результат из-за проверок
    вырожденности, поэтому в сравнение не включено."""
    return _cv_fit(ids, uv, cv2.LMEDS, 0.0)


# ------------------------------------------------------------------ Перенос на линию офсайда
def world_x_from_pixel(theta, uv):
    """Мировая координата X (м) точки опоры игрока, пиксель uv (N,2)."""
    Hn = theta_to_Hn(theta)
    Hi = np.linalg.inv(Hn)
    p = norm_pix(uv) @ Hi[:, :2].T + Hi[:, 2]
    return (p[:, :2] / p[:, 2:3]) * SW


def x_and_grad(theta, uv):
    """X (N,) и градиент по theta (N,8) методом конечных разностей."""
    uv = np.atleast_2d(uv)
    X0 = world_x_from_pixel(theta, uv)[:, 0]
    G = np.zeros((len(uv), 8))
    for i in range(8):
        h = 1e-6 * max(1.0, abs(theta[i]))
        d = np.zeros(8); d[i] = h
        G[:, i] = (world_x_from_pixel(theta + d, uv)[:, 0]
                   - world_x_from_pixel(theta - d, uv)[:, 0]) / (2 * h)
    return X0, G


def offside_gap(theta, cov, uv_a, uv_d):
    """Разность X_a - X_d (м), её стандартное отклонение и sigma_X каждой линии."""
    Xa, Ga = x_and_grad(theta, uv_a)
    Xd, Gd = x_and_grad(theta, uv_d)
    g = Ga - Gd
    var = np.einsum("ni,ij,nj->n", g, cov, g)
    va = np.einsum("ni,ij,nj->n", Ga, cov, Ga)
    return Xa - Xd, np.sqrt(np.maximum(var, 0)), Xa, np.sqrt(np.maximum(va, 0))
