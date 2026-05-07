from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def load_complex_npy(p: Path) -> np.ndarray:
    a = np.load(p, allow_pickle=True)
    a = np.asarray(a)
    if a.dtype == object:
        a = a.astype(np.complex128)
    return a.astype(np.complex128).ravel()


def kernel_to_J(kernel: np.ndarray) -> Dict[int, complex]:
    K = int(kernel.size)
    idx = np.arange(K) - (K // 2)
    return {int(m): complex(kernel[i]) for i, m in enumerate(idx)}


def U_symbol(J: Dict[int, complex], Nk: int = 4096, k_range: Tuple[float, float] = (-np.pi, np.pi)) -> Tuple[np.ndarray, np.ndarray]:
    k0, k1 = float(k_range[0]), float(k_range[1])
    k = np.linspace(k0, k1, int(Nk), endpoint=True, dtype=np.float64)
    U = np.zeros_like(k, dtype=np.complex128)
    for m, Jm in J.items():
        U += complex(Jm) * np.exp(1j * k * float(m))
    return k, U


def band_metrics_from_kernel(kernel: np.ndarray) -> Dict[str, float]:
    J = kernel_to_J(kernel)
    k, U = U_symbol(J)
    mag = np.abs(U)
    ang = np.unwrap(np.angle(U))
    lnmag = np.log(mag + 1e-18)

    # phase linear fit: ang ≈ a*k + b
    A = np.vstack([k, np.ones_like(k)]).T
    coeff, *_ = np.linalg.lstsq(A, ang, rcond=None)
    a, b = float(coeff[0]), float(coeff[1])
    pred = a * k + b
    resid = ang - pred
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((ang - ang.mean()) ** 2) + 1e-18)
    r2 = 1.0 - ss_res / ss_tot

    dph = np.gradient(ang, k)  # d(unwrap phase)/dk

    return {
        "U_min_abs": float(np.min(mag)),
        "U_max_abs": float(np.max(mag)),
        "lnU_mean": float(np.mean(lnmag)),
        "lnU_std": float(np.std(lnmag)),
        "lnU_range": float(np.max(lnmag) - np.min(lnmag)),
        "phi_slope_a": float(a),
        "phi_fit_r2": float(r2),
        "phi_resid_std": float(np.std(resid)),
        "dphi_dk_std": float(np.std(dph)),
        "dphi_dk_mean": float(np.mean(dph)),
    }


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 3:
        return float("nan")
    x = x[m]
    y = y[m]
    x = x - x.mean()
    y = y - y.mean()
    den = float(np.sqrt(np.sum(x * x)) * np.sqrt(np.sum(y * y)) + 1e-18)
    return float(np.sum(x * y) / den)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--session", type=str, required=True, help="Path to session dir, e.g. IQ_RCNN/IQ_results_unified/search_20260120_200558")
    ap.add_argument("--Nk", type=int, default=4096)
    args = ap.parse_args()

    sess = Path(args.session)
    rows: List[Dict[str, float]] = []

    for run_dir in sorted([p for p in sess.iterdir() if p.is_dir() and p.name.startswith("run_")]):
        metp = run_dir / "metrics.json"
        parp = run_dir / "params.json"
        kfp = run_dir / "final_kernel_complex.npy"
        if not (metp.exists() and parp.exists() and kfp.exists()):
            continue
        met = json.loads(metp.read_text(encoding="utf-8"))
        par = json.loads(parp.read_text(encoding="utf-8"))
        ser = met.get("ser", None)
        slope = par.get("kernel_init", {}).get("delay_slope", None)
        if ser is None or slope is None:
            continue

        ker = load_complex_npy(kfp)
        bm = band_metrics_from_kernel(ker)
        row: Dict[str, float] = {
            "delay_slope": float(slope),
            "ser": float(ser),
        }
        # copy a few existing metrics for convenience
        for k0 in [
            "rank2_eff",
            "rank_state_eff",
            "rank_state_eff_pre_pd_iq",
            "rank_state_eff_task_post_pd",
            "mc_total_pre_pd_iq",
            "mc_total",
        ]:
            if k0 in met and met[k0] is not None:
                row[k0] = float(met[k0])
        row.update(bm)
        row["run_index"] = float(int(run_dir.name.split("_")[1]))
        rows.append(row)

    out_csv = sess / "band_metrics.csv"
    fieldnames = sorted({k for r in rows for k in r.keys()})
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # correlations with log10(SER)
    ser_log = np.log10(np.array([r["ser"] for r in rows], dtype=np.float64) + 1e-18)
    keys = [
        "lnU_std",
        "lnU_range",
        "phi_fit_r2",
        "phi_resid_std",
        "dphi_dk_std",
        "U_min_abs",
        "U_max_abs",
        "phi_slope_a",
        "rank2_eff",
        "rank_state_eff_task_post_pd",
        "rank_state_eff_pre_pd_iq",
        "mc_total_pre_pd_iq",
    ]
    corr = {k: pearson_corr(np.array([r.get(k, np.nan) for r in rows], dtype=np.float64), ser_log) for k in keys}
    out_json = sess / "band_metrics_corr.json"
    out_json.write_text(json.dumps(corr, ensure_ascii=False, indent=2), encoding="utf-8")

    best = sorted(rows, key=lambda r: r["ser"])[:3]
    worst = sorted(rows, key=lambda r: r["ser"])[-3:]
    print("Wrote:", out_csv)
    print("Wrote:", out_json)
    print("\nTop |corr| with log10(SER) (negative means metric increases => SER decreases):")
    for k, v in sorted(corr.items(), key=lambda kv: (abs(kv[1]) if np.isfinite(kv[1]) else -1.0), reverse=True)[:10]:
        print(f"  {k:26s}: {v:+.3f}")
    print("\nBest 3:")
    for r in best:
        print(f"  run_{int(r['run_index']):04d} slope={r['delay_slope']:+g} ser={r['ser']:.6g} lnU_std={r.get('lnU_std', float('nan')):.3g} phi_fit_r2={r.get('phi_fit_r2', float('nan')):.3g} U_min_abs={r.get('U_min_abs', float('nan')):.3g}")
    print("\nWorst 3:")
    for r in worst:
        print(f"  run_{int(r['run_index']):04d} slope={r['delay_slope']:+g} ser={r['ser']:.6g} lnU_std={r.get('lnU_std', float('nan')):.3g} phi_fit_r2={r.get('phi_fit_r2', float('nan')):.3g} U_min_abs={r.get('U_min_abs', float('nan')):.3g}")


if __name__ == "__main__":
    main()


