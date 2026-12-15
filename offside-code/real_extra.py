"""Дополнительный анализ на реальных данных: парный бутстрэп, чувствительность к числу точек,
качество детектора по типам точек. Параметры метода берутся из results/real.json (выбраны на valid)."""
import argparse
import json
from types import SimpleNamespace

import numpy as np

import homography as hg
import pitch_model as pm
from eval_real import build_items, fit_sigma_calibrator, run_methods, sigma_cal

ap = argparse.ArgumentParser()
ap.add_argument("--preds", default="data/preds.json")
ap.add_argument("--real", default="results/real.json")
ap.add_argument("--out", default="results/real_extra.json")
a = ap.parse_args()
d = json.load(open(a.preds))
R = json.load(open(a.real))
args = SimpleNamespace(min_gt=6, max_ref_sigma_m=0.30, max_ref_rms_px=3.0, ref_sigma=3.0)
conf = R["conf_thr"]
cal = R["calibrator"]
items, _ = build_items(d, "test", args)
kw = dict(sigma_sys=R["chosen"]["sigma_sys"], tau2=R["chosen"]["tau2"])
methods = {"dlt": (hg.fit_dlt_all, {}), "ransac": (hg.fit_ransac_cv, {}), "lmeds": (hg.fit_lmeds, {}), "ua": (hg.fit_ua, kw)}
res = run_methods(items, methods, conf, lambda it: sigma_cal(cal, it["sraw"], it["conf"]))

# ---- покадровые медианы |e|, парный бутстрэп
per = {m: {} for m in methods}
for m in methods:
    for r in res[m]:
        if r["ok"]:
            per[m][r["key"][1]] = (float(np.median(np.abs(r["e"])) * 100), r["n_det"], r["n_in"])
common = sorted(set.intersection(*[set(v) for v in per.values()]))
arr = {m: np.array([per[m][k][0] for k in common]) for m in methods}
rng = np.random.default_rng(0)
out = dict(n_frames=len(common))
for base in ("dlt", "ransac"):
    diff = arr[base] - arr["ua"]
    bs = [np.median(diff[rng.integers(0, len(diff), len(diff))]) for _ in range(2000)]
    wins = float((diff > 0).mean())
    out[f"paired_{base}_minus_ua_median_cm"] = dict(est=float(np.median(diff)), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                                    ua_better_share=wins)
# ---- чувствительность к числу принятых детекций
ndet = np.array([per["ua"][k][1] for k in common])
bins = [(4, 7), (7, 9), (9, 12), (12, 100)]
sens = {}
for lo, hi in bins:
    m = (ndet >= lo) & (ndet < hi)
    if m.sum() >= 5:
        sens[f"{lo}-{hi - 1}" if hi < 100 else f">={lo}"] = dict(
            n=int(m.sum()), **{k: float(np.median(arr[k][m])) for k in methods})
out["by_n_detections"] = sens
# ---- качество детектора по типам точек (тест, conf>порог)
names = d["keypoint_names"]
groups = {}
for r in d["splits"]["test"]:
    for p in r["pred"]:
        n = names[p["id"]]
        if p["conf"] > conf and n in r["gt"]:
            g = n.rsplit("_", 1)[0]
            groups.setdefault(g, []).append(np.hypot(p["x"] - r["gt"][n][0], p["y"] - r["gt"][n][1]))
out["detector_by_type"] = {g: dict(n=len(v), median_px=float(np.median(v)), p95_px=float(np.percentile(v, 95))) for g, v in groups.items()}
allv = np.concatenate([np.array(v) for v in groups.values()])
tp = len(allv)
fn = sum(1 for r in d["splits"]["test"] for p in r["pred"] if p["conf"] <= conf and names[p["id"]] in r["gt"])
out["detector_test"] = dict(n=int(tp), recall=float(tp / (tp + fn)), median_px=float(np.median(allv)),
                            p90_px=float(np.percentile(allv, 90)), p95_px=float(np.percentile(allv, 95)),
                            p99_px=float(np.percentile(allv, 99)))
# ---- сырые ошибки для графиков (общие кадры)
from run_experiments import stack
keys = set.intersection(*[{r["key"] for r in res[m] if r["ok"]} for m in methods])
np.savez("results/real_raw.npz", **{f"e_{m}": stack(res[m], keys)["e"] for m in methods})
# ---- время
out["ms"] = {m: float(np.mean([r["ms"] for r in res[m]])) for m in methods}
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps(out, indent=1, ensure_ascii=False))
