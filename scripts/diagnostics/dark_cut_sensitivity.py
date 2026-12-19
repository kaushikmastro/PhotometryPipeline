"""Dark-pixel cut sensitivity of the Hapke Case 1 fit (Dec 2026).

Fits Hapke Case 1 (B0=1.03, h=0.04 fixed; w, g, theta_bar free) to golden cubes that
differ only in the dark-pixel cut applied before binning (built with
scripts/extract/build_golden_from_geometry.py):

    A  default   iof > 0.0156 cos(i)          (--min-iof-cos 0.0156)
    B  no cut                                  (--min-iof-cos 0)
    C  flat 0.01 iof >= 0.01                   (--li-cut-iof 0.01 --li-cut-min-incidence 0)
    D  flat 0.02 iof >= 0.02 (Li et al. 2013)  (--li-cut-iof 0.02 --li-cut-min-incidence 0)

Workflow per cube (the notebook's, hapke_region_*.ipynb):
  1. statistical fit: Weighting.statistical(n_pixels, std_iof), 100 multistarts, seed 42
  2. floor = Weighting.derive_systematic_floor(obs - model, group_by=mean_incidence, n_bins=10)
  3. refit with W_stat.with_systematic_floor(floor), 100 multistarts, seed 42
The multistart loop is scripts/fit_case1.py::multi_start_fit (bounds enforced as fit
bounds, starts drawn uniformly inside them).

Subcommands
-----------
  sanity                       roughness sanity check (theta_bar=30 must darken (60,30,60))
  fit --cube P --variant A --region 50 --out-json J
  summarize --inputs J1 J2 ... --csv C --figure F

Run `fit` on a compute node (it refuses the login node); `sanity` and `summarize` are cheap.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("fit_case1", ROOT / "scripts" / "fit_case1.py")
fit_case1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fit_case1)  # also puts src/ on sys.path

from photometry.core.types import GeometryBatch  # noqa: E402
from photometry.fitting.weighting import Weighting  # noqa: E402
from photometry.models.hapke import HapkeModel  # noqa: E402

FIXED = dict(fit_case1.CASE1_FIXED_PARAMETERS)          # B0=1.03, h=0.04
BOUNDS = {"w": (0.3, 0.7), "g": (-0.5, 0.0), "theta_bar": (0.0, 45.0)}
N_STARTS, SEED = 100, 42
FLOOR_BINS = 10
TREND_BIN_DEG = 10.0
VARIANTS = {
    "A": "iof > 0.0156 cos(i) (default)",
    "B": "no dark cut",
    "C": "flat iof >= 0.01",
    "D": "flat iof >= 0.02 (Li et al. 2013)",
}
PARAMS = ("w", "g", "theta_bar")


# ---------------------------------------------------------------------------
# Physics sanity
# ---------------------------------------------------------------------------


def roughness_sanity(theta_bar: float = 30.0) -> float:
    """I/F(theta_bar) / I/F(0) at (i, e, alpha) = (60, 30, 60) deg, w=0.5, g=-0.3.

    Hapke (2012) roughness darkens this geometry (CLAUDE.md: 0.840 at theta_bar=30);
    the pre-fix code brightened it (1.568). Raises if the ratio is not < 1.
    """
    geom = GeometryBatch(incidence=np.deg2rad([60.0]), emission=np.deg2rad([30.0]),
                         phase=np.deg2rad([60.0]))

    def iof(tb: float) -> float:
        m = HapkeModel(enable_shoe=True, enable_roughness=True, fixed_parameters=FIXED)
        m.parameters.update({"w": 0.5, "g": -0.3, "theta_bar": tb})
        return float(m._reflectance_numpy(geom)[0])

    ratio = iof(theta_bar) / iof(0.0)
    if not ratio < 1.0:
        raise SystemExit(f"Roughness sanity FAILED: I/F({theta_bar})/I/F(0) = {ratio:.4f} >= 1")
    return ratio


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def predict(params: dict, geom: GeometryBatch) -> np.ndarray:
    m = HapkeModel(enable_shoe=True, enable_roughness=True, fixed_parameters=FIXED)
    m.parameters.update(params)
    return m._reflectance_numpy(geom)


def _group_mean(r: np.ndarray, g: np.ndarray) -> np.ndarray:
    return pd.Series(r).groupby(g).transform("mean").to_numpy()


def residual_budget(resid: np.ndarray, obs: np.ndarray, inc: np.ndarray, emi: np.ndarray,
                    pha: np.ndarray, std: np.ndarray, n: np.ndarray,
                    bin_deg: float = TREND_BIN_DEG, n_iter: int = 10) -> dict[str, float]:
    """CV (% of mean obs) of the residual, after removing 1-D i/e/alpha trends.

    Same method as notebooks/hapke_helpers.py::residual_budget: single-pass removal
    (i, then e, then alpha), then backfitting of the three 1-D trends to convergence.
    geometry part = sqrt(total^2 - leftover^2).
    """
    mu = obs.mean()

    def cv(r):
        return float(100 * np.sqrt(np.mean(r**2)) / mu)

    groups = {k: (np.asarray(a) // bin_deg).astype(int)
              for k, a in (("i", inc), ("e", emi), ("a", pha))}
    out = {"cv_total_%": cv(resid)}
    r = resid.copy()
    tag = ""
    for k, g in groups.items():
        r = r - _group_mean(r, g)
        tag += k
        out[f"cv_after_{tag}_%"] = cv(r)
    f = {k: np.zeros_like(resid) for k in groups}
    for _ in range(n_iter):
        for k, g in groups.items():
            f[k] = _group_mean(resid - sum(f[j] for j in groups if j != k), g)
    left = resid - sum(f.values())
    out["cv_leftover_%"] = cv(left)
    out["cv_geometry_%"] = float(np.sqrt(max(out["cv_total_%"]**2 - out["cv_leftover_%"]**2, 0)))
    for k in groups:
        out[f"cv_trend_{k}_%"] = cv(f[k])
    out["cv_noise_%"] = float(100 * np.sqrt(np.mean((std / np.sqrt(n))**2)) / mu)
    out["leftover_over_noise"] = out["cv_leftover_%"] / out["cv_noise_%"]
    return out


def fit_metrics(res, df: pd.DataFrame, geom: GeometryBatch, prefix: str) -> dict:
    obs = df["mean_iof"].to_numpy()
    inc, emi, pha = (df[c].to_numpy() for c in ("mean_incidence", "mean_emission", "mean_phase"))
    pred = predict(res.fitted_parameters, geom)
    resid = obs - pred
    ratio = obs / pred
    md = res.metadata
    row = {}
    for p in PARAMS:
        row[p] = res.fitted_parameters[p]
        row[f"{p}_err"] = res.parameter_errors.get(p, np.nan)
        row[f"{p}_at_bound"] = bool(md["boundary_hits"].get(p, False))
    row.update({
        "red_chi2": md["reduced_chi_square"],
        "cv_rmse_%": float(100 * np.sqrt(np.mean(resid**2)) / obs.mean()),
        "frms_%": float(100 * np.sqrt(np.mean((resid / obs)**2))),
        "bias": float(resid.mean()),
        "slope_ratio_inc_per_deg": float(np.polyfit(inc, ratio, 1)[0]),
        "slope_ratio_emi_per_deg": float(np.polyfit(emi, ratio, 1)[0]),
        "slope_ratio_pha_per_deg": float(np.polyfit(pha, ratio, 1)[0]),
    })
    row.update(residual_budget(resid, obs, inc, emi, pha, df["std_iof"].to_numpy(),
                               df["n_pixels"].to_numpy()))
    return {f"{prefix}{k}": v for k, v in row.items()}


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def _git_commit() -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                           text=True, timeout=30)
        return r.stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None


def _cube_meta(path: Path) -> dict:
    import pyarrow.parquet as pq
    md = pq.read_schema(path).metadata or {}
    raw = md.get(b"golden_build")
    return json.loads(raw) if raw else {}


def cmd_fit(args) -> int:
    if "login" in socket.getfqdn().lower() and not args.allow_login_node:
        raise SystemExit("Refusing to fit on the login node; use sbatch/srun.")
    sanity = roughness_sanity()
    df = pd.read_parquet(args.cube)
    meta = _cube_meta(args.cube)
    geom = GeometryBatch(incidence=np.deg2rad(df["mean_incidence"].to_numpy()),
                         emission=np.deg2rad(df["mean_emission"].to_numpy()),
                         phase=np.deg2rad(df["mean_phase"].to_numpy()))
    obs = df["mean_iof"].to_numpy()
    print(f"{args.cube.name}: {len(df)} bins, {int(df['n_pixels'].sum()):,} px, "
          f"{meta.get('n_images')} images; roughness sanity ratio {sanity:.4f}", flush=True)

    t0 = time.time()
    w_stat = Weighting.statistical(n_pixels=df["n_pixels"].to_numpy(), std=df["std_iof"].to_numpy())
    r_stat = fit_case1.multi_start_fit(geom, obs, w_stat.values, BOUNDS, args.n_starts, args.seed)
    if r_stat is None:
        raise SystemExit("statistical fit: no start converged")
    floor = Weighting.derive_systematic_floor(
        residuals=obs - predict(r_stat.fitted_parameters, geom),
        group_by=df["mean_incidence"].to_numpy(), n_bins=FLOOR_BINS)
    w_floor = w_stat.with_systematic_floor(floor)
    r_floor = fit_case1.multi_start_fit(geom, obs, w_floor.values, BOUNDS, args.n_starts, args.seed)
    if r_floor is None:
        raise SystemExit("floor fit: no start converged")

    row = {
        "region": f"i,e<{args.region}", "variant": args.variant,
        "cut": VARIANTS.get(args.variant, ""),
        "cube": str(args.cube), "n_images": meta.get("n_images"),
        "n_bins": len(df), "n_pixels": int(df["n_pixels"].sum()),
        "min_iof_cos": meta.get("min_iof_cos"), "li_cut_iof": meta.get("li_cut_iof"),
        "li_cut_min_incidence": meta.get("li_cut_min_incidence"),
        "cube_git_commit": meta.get("git_commit"),
        "floor": floor, "floor_%_median_iof": float(100 * floor / np.median(obs)),
        **fit_metrics(r_floor, df, geom, ""),
        **fit_metrics(r_stat, df, geom, "stat_"),
        "roughness_sanity_ratio": sanity,
        "n_starts": args.n_starts, "seed": args.seed,
        "bounds": json.dumps(BOUNDS), "fixed": json.dumps(FIXED),
        "git_commit": _git_commit(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "elapsed_s": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(row, indent=1, default=float))
    print(json.dumps({k: row[k] for k in ("w", "w_err", "g", "g_err", "theta_bar",
                                          "theta_bar_err", "floor", "red_chi2", "cv_rmse_%",
                                          "frms_%", "elapsed_s")}, default=float), flush=True)
    return 0


def verdict(df: pd.DataFrame, reference: str = "A") -> pd.DataFrame:
    """Per region: theta_bar shift of each variant vs the reference, in units of the
    larger of the two fits' 1-sigma errors; > 1 sigma = significant."""
    rows = []
    for region, g in df.groupby("region"):
        g = g.set_index("variant")
        if reference not in g.index:
            continue
        ref = g.loc[reference]
        for v, r in g.iterrows():
            if v == reference:
                continue
            for p in PARAMS:
                sig = max(r[f"{p}_err"], ref[f"{p}_err"])
                d = r[p] - ref[p]
                rows.append({"region": region, "variant": v, "param": p, "delta": d,
                             "sigma": sig, "n_sigma": abs(d) / sig if sig > 0 else np.nan,
                             "significant": bool(abs(d) > sig)})
    return pd.DataFrame(rows)


def cmd_summarize(args) -> int:
    rows = [json.loads(Path(p).read_text()) for p in args.inputs]
    df = pd.DataFrame(rows).sort_values(["region", "variant"]).reset_index(drop=True)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.csv, index=False)
    v = verdict(df)
    v.to_csv(args.csv.with_name(args.csv.stem + "_verdict.csv"), index=False)

    cols = ["region", "variant", "n_bins", "n_pixels", "w", "w_err", "g", "g_err", "theta_bar",
            "theta_bar_err", "floor", "red_chi2", "cv_rmse_%", "frms_%",
            "slope_ratio_inc_per_deg", "slope_ratio_emi_per_deg", "cv_geometry_%",
            "cv_leftover_%"]
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.5g}"))
        print()
        print(v.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), constrained_layout=True)
    labels = {"theta_bar": r"$\bar\theta$ (deg)", "w": "$w$", "g": "$g$"}
    for ax, p in zip(axes, ("theta_bar", "w", "g"), strict=True):
        for k, (region, g) in enumerate(df.groupby("region")):
            x = np.arange(len(g)) + (k - 0.5) * 0.15
            ax.errorbar(x, g[p], yerr=g[f"{p}_err"], fmt="o", capsize=3, label=region,
                        color=("#2a78d6", "#eb6834")[k % 2])
            ax.set_xticks(np.arange(len(g)), g["variant"])
        ax.set_xlabel("dark-pixel cut variant")
        ax.set_ylabel(labels[p])
        ax.grid(alpha=0.3)
    axes[0].legend(frameon=False)
    fig.suptitle("Hapke Case 1 vs dark-pixel cut  (A: 0.0156 cos i, B: none, C: 0.01, D: 0.02)",
                 fontsize=10)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=150)
    print(f"\nwrote {args.csv}, {args.figure}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sanity")
    f = sub.add_parser("fit")
    f.add_argument("--cube", type=Path, required=True)
    f.add_argument("--variant", required=True)
    f.add_argument("--region", required=True, help="i,e upper limit, e.g. 50")
    f.add_argument("--out-json", type=Path, required=True)
    f.add_argument("--n-starts", type=int, default=N_STARTS)
    f.add_argument("--seed", type=int, default=SEED)
    f.add_argument("--allow-login-node", action="store_true")
    s = sub.add_parser("summarize")
    s.add_argument("--inputs", nargs="+", required=True)
    s.add_argument("--csv", type=Path, default=ROOT / "outputs/diagnostics/dark_cut_sensitivity.csv")
    s.add_argument("--figure", type=Path,
                   default=ROOT / "outputs/diagnostics/dark_cut_sensitivity.png")
    args = p.parse_args(argv)
    if args.cmd == "sanity":
        print(f"I/F(theta_bar=30)/I/F(0) at (60,30,60): {roughness_sanity():.4f} (must be < 1)")
        return 0
    return cmd_fit(args) if args.cmd == "fit" else cmd_summarize(args)


if __name__ == "__main__":
    sys.exit(main())
