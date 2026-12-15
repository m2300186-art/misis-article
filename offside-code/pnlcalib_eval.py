"""Сравнение UA-Offside с PnLCalib на ОДНИХ И ТЕХ ЖЕ тестовых кадрах и по ТОЙ ЖЕ метрике линии офсайда.

PnLCalib (inference_sn.py) пишет по одному json на кадр (формат SoccerNet: x_focal_length, y_focal_length,
principal_point, position_meters, rotation_matrix). Здесь они переводятся в гомографию поле->пиксель
H = K [r1 r2 -R C] (плоскость Z=0), приводятся к кадру 1280x720; ориентацию осей поля (знаки X, Y) относительно
модели pitch_model скрипт определяет по эталонным точкам разметки (минимум ошибки репроекции), а не угадывает.
  python3 pnlcalib_eval.py --preds data/preds.json --real results/real.json --pred_dir PNL_JSON_DIR --img_root /content/SoccerNet --out results/pnlcalib.json
"""
import argparse, glob, json, os, re, zipfile
from types import SimpleNamespace
import cv2, numpy as np
import homography as hg, pitch_model as pm, eval_real as er, run_experiments as rx
from camera import IMG_W, IMG_H


VARIANT = 0   # 0: R = Rroll Rtilt Rpan; 1: транспонированная (выбирается по эталонным точкам)


def R_from_ptr(pan, tilt, roll):
    """Матрица поворота из pan/tilt/roll (градусы), собранная из трёх простых поворотов (SoccerNet sn-calibration)."""
    pan, tilt, roll = np.deg2rad([pan, tilt, roll])
    sp, cp, st, ct, sr, cr = np.sin(pan), np.cos(pan), np.sin(tilt), np.cos(tilt), np.sin(roll), np.cos(roll)
    Rp = np.array([[cp, sp, 0], [-sp, cp, 0], [0, 0, 1.0]])
    Rt = np.array([[1.0, 0, 0], [0, -st, -ct], [0, ct, -st]])
    Rr = np.array([[cr, sr, 0], [-sr, cr, 0], [0, 0, 1.0]])
    R = Rr @ Rt @ Rp
    return R.T if VARIANT == 1 else R


def _rot(js):
    if "rotation_matrix" in js:
        return np.array(js["rotation_matrix"], float).reshape(3, 3)
    return R_from_ptr(js["pan_degrees"], js["tilt_degrees"], js["roll_degrees"])


def load_cams(pred_dir):
    """{номер кадра (str, 5 цифр): dict}; pred_dir - папка с json или zip."""
    files = {}
    if os.path.isfile(pred_dir) and pred_dir.endswith(".zip"):
        z = zipfile.ZipFile(pred_dir)
        for n in z.namelist():
            if n.endswith(".json"):
                files[n] = json.loads(z.read(n))
    else:
        for p in glob.glob(os.path.join(pred_dir, "**", "*.json"), recursive=True):
            files[p] = json.load(open(p))
    out = {}
    for p, js in files.items():
        m = re.findall(r"(\d{5})", os.path.basename(p))
        if m and isinstance(js, dict) and ("rotation_matrix" in js or "pan_degrees" in js):
            out[m[-1]] = js
    return out


def cam_to_H(js, W, H):
    K = np.array([[js["x_focal_length"], 0, js["principal_point"][0]],
                  [0, js["y_focal_length"], js["principal_point"][1]], [0, 0, 1.0]])
    R = _rot(js)
    C = np.array(js["position_meters"], float).reshape(3)
    Hg = K @ np.c_[R[:, 0], R[:, 1], -R @ C]
    return np.diag([IMG_W / W, IMG_H / H, 1.0]) @ Hg


def find_img(f, root):
    rel = f.split("SoccerNet/", 1)[-1]
    for c in (os.path.join(root, rel), f):
        if os.path.exists(c):
            return c
    g = glob.glob(os.path.join(root, "**", rel.split("calibration-2023/")[-1]), recursive=True)
    return g[0] if g else None


def reproj_err(H, r, names):
    ids = er.to_pm_ids(list(r["gt"].keys()))
    uv = np.array([r["gt"][n] for n in r["gt"]], float)
    P = np.c_[pm.KP_WORLD[ids], np.ones(len(ids))] @ H.T
    ok = P[:, 2] > 1e-6
    if ok.sum() < 3:
        return np.inf
    return float(np.median(np.hypot(*(P[ok, :2] / P[ok, 2:3] - uv[ok]).T)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="data/preds.json"); ap.add_argument("--real", default="results/real.json")
    ap.add_argument("--pred_dir", required=True); ap.add_argument("--img_root", default="/content/SoccerNet")
    ap.add_argument("--out", default="results/pnlcalib.json")
    a = ap.parse_args()
    d = json.load(open(a.preds)); R = json.load(open(a.real))
    cams = load_cams(a.pred_dir); print("json камер PnLCalib:", len(cams))
    cal, ch = R["calibrator"], R["chosen"]
    args = SimpleNamespace(min_gt=6, max_ref_sigma_m=0.30, max_ref_rms_px=3.0, ref_sigma=3.0)
    items, sel = er.build_items(d, "test", args)
    frames = d["splits"]["test"]

    def H_of(it):
        r = frames[it["i"]]; stem = re.findall(r"(\d{5})", os.path.basename(r["file"]))[-1]
        if stem not in cams:
            return None, r
        p = find_img(r["file"], a.img_root)
        if p is None:
            return None, r
        h, w = cv2.imread(p).shape[:2]
        return cam_to_H(cams[stem], w, h), r

    # ориентация осей поля: выбираем по эталонным точкам (глобально, не по кадру)
    global VARIANT
    best, errs = None, {}
    for var in (0, 1):
        VARIANT = var
        for sx in (1, -1):
            for sy in (1, -1):
                F = np.diag([sx, sy, 1.0]); e = []
                for it in items[:150]:
                    H, r = H_of(it)
                    if H is not None:
                        e.append(reproj_err(H @ F, r, d["keypoint_names"]))
                if e:
                    errs[(var, sx, sy)] = float(np.median(e))
    print("медиана ошибки репроекции (вариант R, знак X, знак Y) -> px:", errs)
    if not errs:
        raise SystemExit("Нет ни одной пары (json камеры, кадр). Проверьте --pred_dir и --img_root")
    VARIANT, sx, sy = min(errs, key=errs.get); F = np.diag([sx, sy, 1.0])
    print("выбрано: вариант R =", VARIANT, ", знаки осей", sx, sy, ", медианная ошибка репроекции", round(errs[(VARIANT, sx, sy)], 1), "px")
    if errs[(VARIANT, sx, sy)] > 25:
        print("ВНИМАНИЕ: ошибка репроекции велика - соглашение о камерах, вероятно, не угадано; результаты нельзя использовать")

    sigfun = lambda it: er.sigma_cal(cal, it["sraw"], it["conf"])
    methods = er.ua_methods(ch["sigma_sys"], ch["tau2"])
    res = er.run_methods(items, methods, er.CONF_THR, sigfun)
    res["pnlcalib"] = []
    for it in items:
        H, r = H_of(it); key = (it["i"], it["i"]); rec = dict(key=key, ok=False, ms=0.0, n_in=0, n_det=0)
        if H is not None:
            th = hg.H_to_theta(H @ F)
            if np.isfinite(th).all():
                rec.update(ok=True); rec.update(rx.eval_frame(th, None, it["pairs"]))
        res["pnlcalib"].append(rec)
    names = list(methods) + ["pnlcalib"]
    out = dict(n_json=len(cams), n_items=len(items), axes=[sx, sy], variant=VARIANT, axis_errs={str(k): v for k, v in errs.items()},
               summary=rx.summarize(res, names, common=True), summary_all=rx.summarize(res, names, common=False))
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print("\nметод      полнота  линия мед/p95 см   решение <10 / 10-25 / 25-50 / 50-100")
    for m, st in out["summary"].items():
        print(f"{m:9s} {st['completeness']:7.3f}  {st['line_med_cm']:6.2f}/{st['line_p95_cm']:7.1f}   "
              f"{st['dec_err_0.0-0.1']:.3f} / {st['dec_err_0.1-0.25']:.3f} / {st['dec_err_0.25-0.5']:.3f} / {st['dec_err_0.5-1.0']:.3f}")


if __name__ == "__main__":
    main()
