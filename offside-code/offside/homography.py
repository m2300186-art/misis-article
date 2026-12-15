"""Гомография плоскость поля -> изображение: DLT, взвешенный LM с ковариациями, RANSAC (MSAC) и
ковариация параметров. Параметризация: h = H.flat[:8], H[2,2] = 1.

Все функции принимают src (N,2) в метрах и dst (N,2) в пикселях. Неопределённость точек задаётся
либо вектором дисперсий (N,), либо ковариациями (N,2,2).
"""
import numpy as np

CHI2_2_99 = 9.21  # квантиль 0.99 хи-квадрат с 2 степенями свободы


def _norm_T(pts):
    c = pts.mean(0)
    d = np.sqrt(((pts - c) ** 2).sum(1)).mean()
    s = np.sqrt(2) / max(d, 1e-12)
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])


def dlt(src, dst):
    n = len(src)
    Ts, Td = _norm_T(src), _norm_T(dst)
    s = (Ts @ np.c_[src, np.ones(n)].T).T
    d = (Td @ np.c_[dst, np.ones(n)].T).T
    x, y, u, v = s[:, 0], s[:, 1], d[:, 0], d[:, 1]
    A = np.zeros((2 * n, 9))
    A[0::2, 0], A[0::2, 1], A[0::2, 2] = x, y, 1
    A[0::2, 6], A[0::2, 7], A[0::2, 8] = -u * x, -u * y, -u
    A[1::2, 3], A[1::2, 4], A[1::2, 5] = x, y, 1
    A[1::2, 6], A[1::2, 7], A[1::2, 8] = -v * x, -v * y, -v
    _, _, Vt = np.linalg.svd(A)
    H = np.linalg.inv(Td) @ Vt[-1].reshape(3, 3) @ Ts
    if not np.isfinite(H).all() or abs(H[2, 2]) < 1e-12:
        return None
    return H / H[2, 2]


def project(H, XY):
    p = (H @ np.c_[XY, np.ones(len(XY))].T).T
    return p[:, :2] / p[:, 2:3], p[:, 2]


def proj_jacobian(H, XY):
    """Якобиан проекции по h (8 параметров). Возвращает J (N,2,8), uv (N,2), w (N,)."""
    X, Y = XY[:, 0], XY[:, 1]
    p = H @ np.vstack([X, Y, np.ones_like(X)])
    w = p[2]
    u, v = p[0] / w, p[1] / w
    J = np.zeros((len(X), 2, 8))
    J[:, 0, 0], J[:, 0, 1], J[:, 0, 2] = X / w, Y / w, 1 / w
    J[:, 0, 6], J[:, 0, 7] = -u * X / w, -u * Y / w
    J[:, 1, 3], J[:, 1, 4], J[:, 1, 5] = X / w, Y / w, 1 / w
    J[:, 1, 6], J[:, 1, 7] = -v * X / w, -v * Y / w
    return J, np.stack([u, v], 1), w


def _whiten(cov, n):
    if cov is None:
        return np.tile(np.eye(2), (n, 1, 1))
    cov = np.asarray(cov, float)
    if cov.ndim == 1:
        Wm = np.zeros((n, 2, 2))
        Wm[:, 0, 0] = Wm[:, 1, 1] = 1.0 / np.sqrt(cov)
        return Wm
    return np.linalg.inv(np.linalg.cholesky(cov))


def _res_jac(h, src, dst, Wm):
    H = np.append(h, 1.0).reshape(3, 3)
    J, uv, w = proj_jacobian(H, src)
    if (w <= 0).any():
        return None
    r = np.einsum('nij,nj->ni', Wm, uv - dst).ravel()
    Jw = np.einsum('nij,njk->nik', Wm, J).reshape(-1, 8)
    return r, Jw


def refine_lm(H0, src, dst, cov=None, iters=50, tol=1e-12):
    """Левенберг-Марквардт по взвешенной (махаланобисовой) ошибке репроекции. Возвращает (H, chi2)."""
    n = len(src)
    Wm = _whiten(cov, n)
    h = (H0 / H0[2, 2]).ravel()[:8].copy()
    cur = _res_jac(h, src, dst, Wm)
    if cur is None:
        return None, np.inf
    r, J = cur
    cost, lam = r @ r, 1e-3
    for _ in range(iters):
        s = np.linalg.norm(J, axis=0)
        s[s == 0] = 1.0
        Js = J / s
        g, A0 = Js.T @ r, Js.T @ Js
        accepted = False
        for _ in range(15):
            delta = -np.linalg.solve(A0 + lam * np.eye(8), g) / s
            new = _res_jac(h + delta, src, dst, Wm)
            if new is not None and new[0] @ new[0] < cost:
                gain = cost - new[0] @ new[0]
                h, (r, J), cost = h + delta, new, new[0] @ new[0]
                lam = max(lam / 3, 1e-12)
                accepted = True
                break
            lam *= 4
        if not accepted or gain < tol * max(cost, 1e-12):
            break
    return np.append(h, 1.0).reshape(3, 3), cost


def h_covariance(H, src, cov=None):
    n = len(src)
    out = _res_jac(H.ravel()[:8] / H[2, 2], src, np.zeros((n, 2)), _whiten(cov, n))
    if out is None:
        return None
    J = out[1]
    s = np.linalg.norm(J, axis=0)
    s[s == 0] = 1.0
    Js = J / s
    try:
        C = np.linalg.inv(Js.T @ Js)
    except np.linalg.LinAlgError:
        C = np.linalg.pinv(Js.T @ Js)
    return C / np.outer(s, s)


def _nondegenerate(pts, eps):
    for i, j, k in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        a, b, c = pts[i], pts[j], pts[k]
        if abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) < eps:
            return False
    return True


def _mahal(H, src, dst, Wm):
    uv, w = project(H, src)
    e = np.einsum('nij,nj->ni', Wm, uv - dst)
    d = np.linalg.norm(e, axis=1)
    d[w <= 0] = np.inf
    return d


def ransac_homography(src, dst, cov=None, thr=np.sqrt(CHI2_2_99), iters=150, rng=None):
    n = len(src)
    if n < 4:
        return None, None
    rng = rng or np.random.default_rng(0)
    Wm = _whiten(cov, n)
    best_cost, best_H = np.inf, None
    for _ in range(iters):
        idx = rng.choice(n, 4, replace=False)
        if not (_nondegenerate(src[idx], 2.0) and _nondegenerate(dst[idx], 50.0)):
            continue
        H = dlt(src[idx], dst[idx])
        if H is None:
            continue
        d = _mahal(H, src, dst, Wm)
        cost = np.minimum(d ** 2, thr ** 2).sum()
        if cost < best_cost:
            best_cost, best_H = cost, H
    if best_H is None:
        return None, None
    return best_H, _mahal(best_H, src, dst, Wm) < thr


def estimate_homography(src, dst, sigma=None, thr=np.sqrt(CHI2_2_99), iters=150, rng=None, inflate=True):
    """RANSAC (MSAC по махаланобисову расстоянию) + LM на инлайерах + ковариация параметров.

    sigma: стандартные отклонения точек в пикселях (N,) либо ковариации (N,2,2); None -> 1 px.
    Возвращает dict(H, Sh, inliers, chi2, dof) либо None.
    """
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    n = len(src)
    if sigma is None:
        cov = np.ones(n)
    else:
        sigma = np.asarray(sigma, float)
        cov = sigma ** 2 if sigma.ndim == 1 else sigma
    H0, inl = ransac_homography(src, dst, cov, thr, iters, rng)
    if H0 is None or inl.sum() < 4:
        return None
    sel = lambda c, m: c[m]
    cov_full = np.zeros((n, 2, 2))
    cov_full[:] = (cov[:, None, None] * np.eye(2)) if cov.ndim == 1 else cov
    H = H0
    seen = set()
    for _ in range(12):  # чередуем LM на инлайерах и пересчёт инлайеров по всем точкам до сходимости
        H, chi2 = refine_lm(H, src[inl], dst[inl], sel(cov, inl))
        if H is None:
            return None
        Sh0 = h_covariance(H, src[inl], sel(cov, inl))
        if Sh0 is None:
            return None
        J, uv, w = proj_jacobian(H, src)
        e = uv - dst
        # члены: остаток подгонки, включающей точку; не-члены: с учётом неопределённости самой подгонки
        d_in = np.linalg.norm(np.einsum('nij,nj->ni', _whiten(cov, n), e), axis=1)
        S = cov_full + np.einsum('nik,kl,njl->nij', J, Sh0, J)
        d_out2 = np.einsum('ni,ni->n', e, np.linalg.solve(S, e[..., None])[..., 0])
        new_inl = np.where(inl, d_in < thr, d_out2 < thr ** 2) & (w > 0)
        key = new_inl.tobytes()
        if new_inl.sum() < 4 or (new_inl == inl).all() or key in seen:
            break
        seen.add(key)
        inl = new_inl
    chi2 = float((_mahal(H, src[inl], dst[inl], _whiten(sel(cov, inl), inl.sum())) ** 2).sum())
    dof = 2 * int(inl.sum()) - 8
    Sh = h_covariance(H, src[inl], sel(cov, inl))
    if Sh is None:
        return None
    if inflate and dof > 0:
        Sh = Sh * max(1.0, chi2 / dof)
    return dict(H=H, Sh=Sh, inliers=inl, chi2=chi2, dof=dof)
