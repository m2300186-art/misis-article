"""Тесты геометрического ядра. Запуск: python tests/test_geometry.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from offside.camera import sample_camera, sample_sequence, visible_mask  # noqa: E402
from offside.homography import dlt, estimate_homography, project, refine_lm  # noqa: E402
from offside.offside_line import line_error, x_and_sigma  # noqa: E402
from offside.pitch import ANCHORS, FLIP_PERM, KEYPOINTS, N_KP  # noqa: E402
from offside.sim import sample_foot_point, simulate_detections  # noqa: E402
from offside.temporal import (AnchorKalman, cov_h_to_theta, cov_theta_to_h, h_to_theta,  # noqa: E402
                              theta_to_h)

W, Hh = 960, 540


def test_pitch():
    assert N_KP == 33
    assert (FLIP_PERM[FLIP_PERM] == np.arange(N_KP)).all()


def test_camera_homography_consistency():
    rng = np.random.default_rng(1)
    for _ in range(20):
        cam = sample_camera(rng, W, Hh)
        uv1, _ = cam.project_ground(KEYPOINTS)
        uv2, _ = project(cam.H, KEYPOINTS)
        assert np.allclose(uv1, uv2, atol=1e-6)
        xy, ok = cam.backproject_ground(uv1)
        vis = (cam.project_ground(KEYPOINTS)[1] > 0)
        assert np.allclose(xy[vis], KEYPOINTS[vis], atol=1e-6)


def test_dlt_and_lm_exact():
    rng = np.random.default_rng(2)
    cam = sample_camera(rng, W, Hh)
    vis = visible_mask(cam, KEYPOINTS, W, Hh)  # за камерой / вне кадра точек не бывает
    src = KEYPOINTS[vis]
    uv, _ = cam.project_ground(src)
    H = dlt(src, uv)
    assert np.allclose(H, cam.H, rtol=1e-6, atol=1e-6)
    H0 = H + 1e-4 * rng.normal(size=(3, 3)) * (H != 0)
    H2, chi2 = refine_lm(H0, src, uv)
    assert chi2 < 1e-8, chi2
    assert np.allclose(H2, cam.H, rtol=1e-5, atol=1e-5)


def test_theta_roundtrip_and_cov():
    rng = np.random.default_rng(3)
    cam = sample_camera(rng, W, Hh)
    H = cam.H
    th = h_to_theta(H)
    assert np.allclose(theta_to_h(th), H, rtol=1e-8, atol=1e-8)
    Sh = np.diag(np.abs(H.ravel()[:8]) * 1e-3) ** 2
    assert np.allclose(cov_theta_to_h(H, cov_h_to_theta(H, Sh)), Sh, rtol=1e-6, atol=1e-12)


def test_zero_error_with_true_h():
    rng = np.random.default_rng(4)
    cam = sample_camera(rng, W, Hh)
    p, xy = sample_foot_point(cam, rng, W, Hh)
    x0, _ = x_and_sigma(cam.H, np.eye(8) * 1e-12, p, 0.0)
    assert abs(x0 - xy[0]) < 1e-8
    assert line_error(cam.H, cam.H, xy[0], xy[0], W, Hh) < 1e-8


def test_uncertainty_calibration():
    """Предсказанное σ(x0) должно совпадать с эмпирическим разбросом (известный шум, без выбросов)."""
    rng = np.random.default_rng(5)
    ratios = []
    for _ in range(6):
        cam = sample_camera(rng, W, Hh, min_kp=10)
        p, xy = sample_foot_point(cam, rng, W, Hh)
        if p is None:
            continue
        errs, preds = [], []
        for _ in range(300):
            ids, obs, sp, st, out = simulate_detections(cam, rng, W, Hh, sigma0=1.5, p_out=0.0, p_miss=0.0, sig_mis=0.0)
            r = estimate_homography(KEYPOINTS[ids], obs, sp, rng=rng, inflate=False)
            if r is None:
                continue
            x0, s = x_and_sigma(r['H'], r['Sh'], p, 0.0)
            errs.append(x0 - xy[0])
            preds.append(s ** 2)
        ratios.append(np.var(errs) / np.mean(preds))
    ratios = np.array(ratios)
    print('  эмпир. дисперсия / предсказанная:', np.round(ratios, 2))
    assert 0.7 < np.median(ratios) < 1.4


def _kalman_run(seed):
    rng = np.random.default_rng(seed)
    cams = sample_sequence(rng, T=60, W=W, Hh=Hh)
    p0, xy = sample_foot_point(cams[0], rng, W, Hh)
    kf = AnchorKalman(sigma_a=300.0)
    raw, filt = [], []
    for cam in cams:
        ids, obs, sp, st, out = simulate_detections(cam, rng, W, Hh, sigma0=2.0)
        r = estimate_homography(KEYPOINTS[ids], obs, sp, rng=rng) if len(ids) >= 4 else None
        Hk, Sk = kf.step(0.04, None if r is None else r['H'], None if r is None else r['Sh'])
        p = cam.project_ground(xy[None])[0][0]
        if r is not None and Hk is not None:
            raw.append(x_and_sigma(r['H'], r['Sh'], p, 0.0)[0] - xy[0])
            filt.append(x_and_sigma(Hk, Sk, p, 0.0)[0] - xy[0])
    return np.mean(np.abs(raw)), np.mean(np.abs(filt))


def test_kalman_reduces_jitter():
    # Усреднение по 10 независимым последовательностям: на одной последовательности
    # (seed=6) ошибка без фильтра случайно оказывается очень малой, и сравнение шумит.
    res = [_kalman_run(seed) for seed in range(6, 16)]
    raw = np.mean([a for a, _ in res])
    filt = np.mean([b for _, b in res])
    print(f'  MAE без фильтра {raw:.3f} м, с фильтром {filt:.3f} м (среднее по 10 последовательностям)')
    assert filt <= raw


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('OK ', name)
