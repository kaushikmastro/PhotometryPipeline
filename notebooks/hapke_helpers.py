import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"   # must come before numpy, which yours does
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["POLARS_MAX_THREADS"] = "8"

from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl
import duckdb
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, spearmanr
from scipy.stats import pearsonr, spearmanr
import inspect
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Ellipse
from matplotlib.ticker import MaxNLocator

from photometry.core.types import GeometryBatch
from photometry.models.hapke import HapkeModel
from photometry.fitting.least_sq import LeastSquaresFitter
from photometry.fitting.weighting import Weighting        # ← missing
from photometry.aggregation.sphere_forward import sphere_forward_integrate




BLUE_RAMP = ["#b7d3f6", "#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
CMAP_SEQ  = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
CURVE = "#eb6834"   # orange reference curve, distinct from the blue data

PUB_STYLE = {
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 9, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.minor.visible": True, "ytick.minor.visible": True, "xtick.top": True, "ytick.right": True,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "savefig.dpi": 300, "savefig.bbox": "tight",
}
PARAM_TEX = {"w": r"$w$", "g": r"$g$", "theta_bar": r"$\bar{\theta}$", "B0": r"$B_0$", "h": r"$h$"}
COLOR_LABEL = {
    "mean_incidence": r"Incidence angle, $i$ (°)",
    "mean_emission":  r"Emission angle, $e$ (°)",
    "mean_phase":     r"Phase angle, $\alpha$ (°)",
    "n_pixels":       "Pixels per bin",

}






fitter  = LeastSquaresFitter()
results = globals().get("results", {})
starts  = globals().get("starts", {})

fitting_cases = {
    "case1": {"B0": 1.03, "h": 0.04},   # B0, h fixed
    "case2": {"B0": 1.03},              # h free
    "case3": {},                        # all free
}



###########################  Multistart optimiser ##########################################

def run_multistart(model, weights, bounds, geom=None, obs=None, n_starts=100, seed=42, key=None):

    geom = globals()['geom'] if geom is None else geom
    obs = globals()['obs'] if obs is None else obs


    rng = np.random.default_rng(seed)
    best, rows = None, []

    for _ in range(n_starts):

        guess = {p: rng.uniform(lo, hi) for p, (lo, hi) in bounds.items()}
        model.parameters.update(guess)
        r = fitter.fit(model=model, geometry=geom, observed_reflectance=obs, weights=weights)
        ok = bool(r.metadata["success"])
        row = {f"init_{p}": v for p, v in guess.items()}
        row.update({p: (r.fitted_parameters.get(p, np.nan) if ok else np.nan) for p in bounds})
        row.update({"cost": r.objective_value if ok else np.nan, "success": ok})
        rows.append(row)

        if ok and (best is None or r.objective_value < best.objective_value):
            best = r

    if best is None:
        raise RuntimeError("No start converged.")
    
    if key is not None:
        starts[key] = pd.DataFrame(rows)
        
    return best


################################ results ##############################################################

def results_df(results):

    rows = []

    for (case, wname), r in results.items():

        md = r.metadata
        row = {"case": case, "weighting": wname,
               "cost": r.objective_value, "red_chi2": md["reduced_chi_square"],
               "nfev": md["nfev"], "converged": md["success"]}
        
        for p, v in r.fitted_parameters.items():
            
            row[p] = v
            row[f"{p}_err"] = r.parameter_errors.get(p, np.nan)
            row[f"{p}_edge"] = md["boundary_hits"].get(p, False)
        rows.append(row)

    return pd.DataFrame(rows).set_index(["case", "weighting"]).sort_index()

def pretty(df, params=("w", "g", "theta_bar", "B0", "h"), digits=4):

    out = pd.DataFrame(index=df.index)
    for p in params:
        if p in df:
            out[p] = [
                "fixed" if pd.isna(v) else f"{v:.{digits}f} ± {e:.{digits}f}" + (" ⚠" if edge else "")
                for v, e, edge in zip(df[p], df[f"{p}_err"], df[f"{p}_edge"].fillna(False))
            ]
    out["red χ²"] = df["red_chi2"].map(lambda x: f"{x:.3g}")
    out["nfev"] = df["nfev"]
    
    return out

    ################################################## defining metrices ########################################################

def fit_metrics(case, wname, res, inc_bin_deg=10):

    # Model prediction at each bin's geometry

    m = HapkeModel(enable_shoe=True, enable_roughness=True, fixed_parameters=fitting_cases[case])
    m.parameters.update(res.fitted_parameters)
    pred  = m._reflectance_numpy(geom)
    resid = obs - pred

    N, k = len(obs), len(res.fitted_parameters)
    dof  = N - k
    wts  = W[wname].values
    chi2 = 2 * res.objective_value    #np.sum((resid * wts) ** 2)

    # 2. Orthogonal decomposition by incidence bin
    inc   = np.rad2deg(geom.incidence)
    ibin  = (inc // inc_bin_deg).astype(int)
    trend = np.zeros_like(resid)
    for b in np.unique(ibin):
        sel = ibin == b
        trend[sel] = resid[sel].mean()
    other = resid - trend

    ratio = obs / pred
    return {
        "case": case, "weighting": wname, "k": k,
        "cv_rmse_%":   100 * np.sqrt(np.mean(resid**2)) / obs.mean(),   # Schröder Eq.14, vs Li ~5%
        "frms_%":      100 * np.sqrt(np.mean((resid / obs)**2)),        # per-bin normalised
        "red_chi2":    res.metadata["reduced_chi_square"], #chi2 / dof,                                      # meaningful for floor/statistical only
        "bias":        resid.mean(),
        "slope_inc":   np.polyfit(inc, ratio, 1)[0],                    # /deg
        "slope_emi":   np.polyfit(np.rad2deg(geom.emission), ratio, 1)[0],
        "slope_pha":   np.polyfit(np.rad2deg(geom.phase), ratio, 1)[0],
        "cv_trend_%":  100 * np.sqrt(np.mean(trend**2)) / obs.mean(),
        "cv_other_%":  100 * np.sqrt(np.mean(other**2)) / obs.mean(),
        "BIC":         chi2 + k * np.log(N),
    }

def metrics_df(results):
    
    df_m = pd.DataFrame([fit_metrics(c, w, r) for (c, w), r in results.items()])
    df_m = df_m.set_index(["case", "weighting"]).sort_index()
    df_m["quad_check_%"] = np.sqrt(df_m["cv_trend_%"]**2 + df_m["cv_other_%"]**2)
    df_m["dBIC"] = df_m["BIC"] - df_m.groupby(level="weighting")["BIC"].transform("min")
    
    return df_m



#####################################################  fitting diagnostics ########################################################


def fit_diagnostics(case, wname):
    """Observed vs modelled I/F for one (case, weighting) fit: per-bin table + summary metrics."""
    res = results[(case, wname)]
    m = HapkeModel(enable_shoe=True, enable_roughness=True, fixed_parameters=fitting_cases[case])
    m.parameters.update(res.fitted_parameters)
    pred = m._reflectance_numpy(geom)

    d = pd.DataFrame({
        "mean_iof":       obs,
        "modeled_iof":    pred,
        "ratio":          obs / pred,
        "mean_incidence": np.rad2deg(geom.incidence),
        "mean_emission":  np.rad2deg(geom.emission),
        "mean_phase":     np.rad2deg(geom.phase),
    })
    resid = d["mean_iof"] - d["modeled_iof"]
    stats = {
        "pearson_r": np.corrcoef(d["mean_iof"], d["modeled_iof"])[0, 1],
        "cv_rmse":   100 * np.sqrt(np.mean(resid**2)) / d["mean_iof"].mean(),
        "frms":      100 * np.sqrt(np.mean((resid / d["mean_iof"])**2)),
        "bias":      resid.mean(),
        "red_chi2":  res.metadata["reduced_chi_square"],
        "slope_inc": np.polyfit(d["mean_incidence"], d["ratio"], 1)[0],
        "slope_emi": np.polyfit(d["mean_emission"],  d["ratio"], 1)[0],
        "slope_pha": np.polyfit(d["mean_phase"],     d["ratio"], 1)[0],
    }
    return d, stats


def _binned_median(x, y, nbins=10, min_count=5):
    """Median and 16–84% band of y in equal-width bins of x."""
    edges = np.linspace(np.nanmin(x), np.nanmax(x), nbins + 1)
    xc, med, lo, hi = [], [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (x >= a) & (x <= b)
        if sel.sum() >= min_count:
            q16, q50, q84 = np.percentile(y[sel], [16, 50, 84])
            xc.append(0.5 * (a + b)); med.append(q50); lo.append(q16); hi.append(q84)
    return map(np.asarray, (xc, med, lo, hi))



METRIC_FMT = {
    "pearson_r": lambda s, w: rf"Pearson $r$: {s['pearson_r']:.4f}",
    "cv_rmse":   lambda s, w: rf"CV-RMSE: {s['cv_rmse']:.2f}%",
    "frms":      lambda s, w: rf"fRMS: {s['frms']:.2f}%",
    "bias":      lambda s, w: rf"bias: {s['bias']:+.4f}",
    "red_chi2":  lambda s, w: r"$\chi^2_\nu$: " + ("—" if w == "uniform" else f"{s['red_chi2']:.3g}"),
}


def plot_fit_diagnostics(case, wname, figsize=(7.2, 6.0), color_by="mean_phase",
                         metrics=("cv_rmse", "pearson_r", "red_chi2"),
                         nbins=10, ratio_lim=(0.7, 1.3), phase_max=None,
                         savepath=None, title=None):
    
    """2×2 diagnostics: (a) modelled vs measured I/F, (b–d) ratio vs i, e, α."""

    d, s = fit_diagnostics(case, wname)
    DOT = BLUE_RAMP[3]
    box = dict(boxstyle="round,pad=0.35", fc="white", ec=GRID, lw=0.6)

    with plt.rc_context(PUB_STYLE):
        
        fig, axes = plt.subplots(2, 2, figsize=figsize, constrained_layout=True)
        ax0 = axes[0, 0]

        # (a) Modelled vs measured — same panel size as (b–d)
        sc = ax0.scatter(d["mean_iof"], d["modeled_iof"], c=d[color_by], cmap=CMAP_SEQ,
                         s=6, alpha=0.85, lw=0, rasterized=True)
        lo_v = min(d["mean_iof"].min(), d["modeled_iof"].min())
        hi_v = max(d["mean_iof"].max(), d["modeled_iof"].max())
        pad = 0.03 * (hi_v - lo_v)
        lims = (lo_v - pad, hi_v + pad)
        ax0.plot(lims, lims, ls="--", lw=1.0, color=INK, zorder=0)
        ax0.set_xlim(lims); ax0.set_ylim(lims)                 # equal limits → 1:1 is the diagonal
        ax0.text(0.97, 0.90, "1:1", transform=ax0.transAxes, ha="right", va="top",
                 fontsize=8, color=INK)
        ax0.set_xlabel("Measured I/F"); ax0.set_ylabel("Modelled I/F")

        # inset colorbar in the empty lower-right corner
        cax = ax0.inset_axes([0.52, 0.10, 0.44, 0.035])
        cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
        cb.set_label(COLOR_LABEL.get(color_by, color_by), fontsize=7.5, labelpad=2)
        cb.ax.tick_params(labelsize=7, length=2)
        cb.ax.xaxis.set_label_position("top")
        cb.outline.set_linewidth(0.5)

        txt = "\n".join(METRIC_FMT[k](s, wname) for k in metrics)
        ax0.text(0.04, 0.96, txt, transform=ax0.transAxes, ha="left", va="top",
                 fontsize=7.5, color=INK2, linespacing=1.35, bbox=box)
        ax0.set_title("(a)", loc="left", fontsize=9.5, color=INK)

        # (b–d) Ratio vs geometry, shared y-axis
        panels = [(axes[0, 1], "mean_incidence", "slope_inc", "(b)"),
                  (axes[1, 0], "mean_emission",  "slope_emi", "(c)"),
                  (axes[1, 1], "mean_phase",     "slope_pha", "(d)")]
        for ax, col, skey, tag in panels:
            x, y = d[col].to_numpy(), d["ratio"].to_numpy()
            if col == "mean_phase" and phase_max is not None:
                keep = x <= phase_max
                x, y = x[keep], y[keep]
                ax.set_xlim(right=phase_max)
            ax.scatter(x, y, s=5, color=DOT, alpha=0.35, lw=0, rasterized=True)
            xc, med, lo, hi = _binned_median(x, y, nbins=nbins)
            ax.fill_between(xc, lo, hi, color=CURVE, alpha=0.18, lw=0)
            ax.plot(xc, med, "-o", color=CURVE, lw=1.4, ms=3, label="binned median (16–84%)")
            ax.axhline(1.0, color=INK, ls="--", lw=1.0)
            ax.set_ylim(*ratio_lim)
            ax.set_xlabel(COLOR_LABEL.get(col, col))
            ax.set_ylabel("Measured / modelled I/F")
            ax.text(0.97, 0.04, rf"slope: {s[skey]:+.2e} /°", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=7.5, color=INK2, bbox=box)
            ax.set_title(tag, loc="left", fontsize=9.5, color=INK)
        axes[0, 1].legend(loc="upper left", frameon=True, edgecolor=GRID)

        if title:
            fig.suptitle(title, fontsize=10.5, color=INK)
        if savepath:
            fig.savefig(f"{savepath}.pdf")
            fig.savefig(f"{savepath}.png")
    return fig, s



####################################### phase curves ########################################

def plot_phase_curve(case, wname="floor", color_by="mean_incidence", max_phase=80.0,
                     i_std=30.0, e_std=0.0, figsize=(7.0, 5.6), title=None, relative=False, save=None):
    
    """Disk-resolved phase curve (a) and residuals (b) for one stored fit.

    case      : key in results / fitting_cases, e.g. "case1"
    wname     : weighting key, e.g. "floor", "statistical", "uniform"
    color_by  : df column used for the colour scale (incidence, emission, ...)
    figsize   : (width, height) in inches
    title     : optional figure title (None = no title, for journal figures)
    relative  : residual panel in % of the model instead of I/F
    save      : file path (.pdf for the paper, .png for slides)
    """
    
    res = results[(case, wname)]
    p, err = res.fitted_parameters, res.parameter_errors
    model = HapkeModel(enable_shoe=True, enable_roughness=True,
                       fixed_parameters=fitting_cases[case])
    model.parameters.update(p)

    # data and model at each bin's geometry
    d = df[df["mean_phase"] <= max_phase]
    alpha = d["mean_phase"].to_numpy()
    iof   = d["mean_iof"].to_numpy()
    cval  = d[color_by].to_numpy()
    pred  = model._reflectance_numpy(GeometryBatch(
        incidence=np.deg2rad(d["mean_incidence"].to_numpy()),
        emission=np.deg2rad(d["mean_emission"].to_numpy()),
        phase=np.deg2rad(alpha)))
    resid = (iof - pred) / pred * 100 if relative else iof - pred

    # model at standard geometry (smooth curve)
    a_s = np.linspace(alpha.min(), max_phase, 300)
    curve = model._reflectance_numpy(GeometryBatch(
        incidence=np.full_like(a_s, np.deg2rad(i_std)),
        emission=np.full_like(a_s, np.deg2rad(e_std)),
        phase=np.deg2rad(a_s)))

    with plt.rc_context(PUB_STYLE):
        
        fig, (ax, axr) = plt.subplots(2, 1, figsize=figsize, sharex=True,
                                      gridspec_kw={"height_ratios": [3, 1.15], "hspace": 0.06})

        # (a) phase curve
        ax.scatter(alpha, pred, s=10, facecolors="none", edgecolors=MUTED,
                   linewidths=0.5, alpha=0.6, zorder=1, rasterized=True)
        sc = ax.scatter(alpha, iof, c=cval, cmap=CMAP_SEQ, s=9, linewidths=0,
                        alpha=0.9, zorder=2, rasterized=True)
        ax.plot(a_s, curve, color=CURVE, lw=1.8, zorder=3)
        ax.set_ylabel(r"Radiance factor, $I/F$")
        ax.legend(handles=[
            Line2D([], [], ls="none", marker="o", ms=4, mfc=BLUE_RAMP[3], mec="none",
                   label="Observed (binned)"),
            Line2D([], [], ls="none", marker="o", ms=4, mfc="none", mec=MUTED, mew=0.8,
                   label="Hapke model at bin geometry"),
            Line2D([], [], color=CURVE, lw=1.8,
                   label=fr"Model, $i={i_std:.0f}^\circ$, $e={e_std:.0f}^\circ$"),
        ], loc="upper right", frameon=False, handletextpad=0.4)

        def _fmt(k, v):
            nd = 2 if k == "theta_bar" else 3
            s = f"{PARAM_TEX.get(k, k)} = {v:.{nd}f} ± {err.get(k, np.nan):.{nd}f}"
            return s.replace("-", "−") + ("°" if k == "theta_bar" else "")
        txt = "\n".join(_fmt(k, v) for k, v in p.items())
        fixed = ", ".join(f"{PARAM_TEX.get(k, k)} = {v:g}" for k, v in fitting_cases[case].items())
        if fixed:
            txt += f"\n(fixed: {fixed})"
        ax.text(0.03, 0.05, txt, transform=ax.transAxes, va="bottom", ha="left",
                color=INK, fontsize=8.5, linespacing=1.4)
        ax.text(0.01, 0.97, "(a)", transform=ax.transAxes, va="top",
                fontweight="bold", color=INK)

        # (b) residuals
        axr.axhline(0, color=INK2, lw=0.8, zorder=1)
        axr.scatter(alpha, resid, c=cval, cmap=CMAP_SEQ, s=9, linewidths=0,
                    alpha=0.9, zorder=2, rasterized=True)
        lim = np.nanpercentile(np.abs(resid), 99.5) * 1.2
        axr.set_ylim(-lim, lim)
        axr.set_ylabel("Residual (%)" if relative else "Data − model")
        axr.set_xlabel(r"Phase angle, $\alpha$ (°)")
        axr.set_xlim(alpha.min() - 2, max_phase + 2)
        axr.text(0.01, 0.93, "(b)", transform=axr.transAxes, va="top",
                 fontweight="bold", color=INK)
        axr.text(0.99, 0.93, "+ data brighter than model", transform=axr.transAxes,
                 va="top", ha="right", color=MUTED, fontsize=8)

        cb = fig.colorbar(sc, ax=[ax, axr], fraction=0.035, pad=0.015)
        cb.set_label(COLOR_LABEL.get(color_by, color_by), color=INK)
        cb.outline.set_linewidth(0.6)
        cb.ax.minorticks_off()

        if title:
            fig.suptitle(title, color=INK, fontsize=11, y=0.94 + 0.02 * (figsize[1] / 5.6))

        if save:
            fig.savefig(save)
        plt.show()
        
    return fig





def phase_trend(case, wname, std_geom=(30.0, 0.0, 30.0), phase_range=(10, 80),
                bin_width=5.0, cf_limits=(0.5, 1.8)):
    
    """Phase-curve flattening metrics for one (case, weighting) fit."""

    res = results[(case, wname)]
    m = HapkeModel(enable_shoe=True, enable_roughness=True, fixed_parameters=fitting_cases[case])
    m.parameters.update(res.fitted_parameters)

    # Model at real geometry and at standard geometry
    N = len(obs)
    pred = m._reflectance_numpy(geom)
    i0, e0, a0 = np.deg2rad(std_geom)
    geom0 = GeometryBatch(incidence=np.full(N, i0), emission=np.full(N, e0), phase=np.full(N, a0))
    pred0 = m._reflectance_numpy(geom0)

    # Correction: mask (not clip) bins outside the allowed factor range
    cf = pred0 / pred
    valid = np.isfinite(cf) & (pred > 0) & (cf >= cf_limits[0]) & (cf <= cf_limits[1])
    corr = obs * cf
    phase = np.rad2deg(geom.phase)
    in_range = (phase >= phase_range[0]) & (phase <= phase_range[1])

    # n_pixels-weighted means per phase bin, with standard error of the mean
    edges = np.arange(phase_range[0], phase_range[1] + bin_width, bin_width)
    centres, raw_m, raw_e, cor_m, cor_e = [], [], [], [], []

    for lo, hi in zip(edges[:-1], edges[1:]):

        sel = valid & (phase >= lo) & (phase < hi)

        if sel.sum() < 3:
            continue
        
        wt = n[sel].astype(float)
        n_eff = wt.sum() ** 2 / np.sum(wt ** 2)
        
        for y, M, E in ((obs[sel], raw_m, raw_e), (corr[sel], cor_m, cor_e)):
            mu = np.average(y, weights=wt)
            sd = np.sqrt(np.average((y - mu) ** 2, weights=wt))
            M.append(mu)
            E.append(max(sd / np.sqrt(n_eff), 1e-12))
        centres.append(0.5 * (lo + hi))
    x, raw_m, raw_e, cor_m, cor_e = map(np.asarray, (centres, raw_m, raw_e, cor_m, cor_e))

    # Linear trend vs phase (weighted by 1/SEM), absolute and relative (%/deg)
    raw_fit, raw_cov = np.polyfit(x, raw_m, 1, w=1 / raw_e, cov=True)
    cor_fit, cor_cov = np.polyfit(x, cor_m, 1, w=1 / cor_e, cov=True)
    raw_rel = 100 * raw_fit[0] / raw_m.mean()
    cor_rel = 100 * cor_fit[0] / cor_m.mean()
    cor_rel_err = 100 * np.sqrt(cor_cov[0, 0]) / cor_m.mean()

    return {
        "case": case, "weighting": wname,
        "centres": x, "raw_mean": raw_m, "raw_sem": raw_e, "corr_mean": cor_m, "corr_sem": cor_e,
        "raw_fit": raw_fit, "corr_fit": cor_fit,
        "raw_slope": raw_fit[0], "raw_slope_err": np.sqrt(raw_cov[0, 0]),
        "corr_slope": cor_fit[0], "corr_slope_err": np.sqrt(cor_cov[0, 0]),
        "raw_rel": raw_rel, "corr_rel": cor_rel, "corr_rel_err": cor_rel_err,
        "reduction": 100 * (1 - abs(cor_rel) / abs(raw_rel)),
        "frms": 100 * np.sqrt(np.mean(((obs - pred) / obs) ** 2)),
        "red_chi2": res.metadata["reduced_chi_square"],
        "n_masked": int(np.sum(in_range & ~valid)),
    }


WEIGHT_LABEL = {"floor": "Floor-weighted", "uniform": "Uniform",
                "statistical": "Statistical", "robust_binned": "Robust (IQR)"}

CASE_LABEL = {"case1": r"Case 1 ($B_0$, $h$ fixed)", "case2": r"Case 2 ($h$ free)",
              "case3": r"Case 3 ($B_0$ free)",       "case4": r"Case 4 ($B_0$, $h$ free)"}

def plot_phase_trend(cases, weightings, figsize=None, savepath=None, title=None,
                     show_metrics=True, annot_x=None, legend_loc="upper right", **kw):
    
    """Phase-curve flattening, publication style.

    Rows = cases, columns = weightings. Points joined by lines (no fitted lines).
    An arrow between the raw and corrected curves is labelled with the slope reduction.

    figsize  : (w, h) inches. Default ≈ 3.5 × 2.8 in per panel.
    annot_x  : phase (deg) where the reduction arrow is drawn. Default: bin with the
               largest raw–corrected gap in the central part of the curve.
    kw       : passed to phase_trend (std_geom, phase_range, bin_width, cf_limits).

    
    """

    cases = [cases] if isinstance(cases, str) else list(cases)
    weightings = [weightings] if isinstance(weightings, str) else list(weightings)
    nr, nc = len(cases), len(weightings)
    
    if figsize is None:
        figsize = (3.5 * nc, 2.8 * nr + (0.3 if title else 0.0))

    RAW_C, COR_C = MUTED, BLUE_RAMP[4]

    with plt.rc_context(PUB_STYLE):

        fig, axes = plt.subplots(nr, nc, figsize=figsize, sharex=True, sharey=True,
                                 squeeze=False, constrained_layout=True)
        for r, case in enumerate(cases):
            for c, wname in enumerate(weightings):
                ax = axes[r, c]
                if (case, wname) not in results:
                    ax.set_visible(False)
                    continue
                t = phase_trend(case, wname, **kw)
                x, yr, yc = t["centres"], t["raw_mean"], t["corr_mean"]

               
                ax.errorbar(x, yr, yerr=t["raw_sem"], fmt="-o", lw=1.0, ms=3.6,
                            color=RAW_C, mfc="white", mec=RAW_C, mew=0.9,
                            elinewidth=0.7, capsize=1.5, label="Raw I/F", zorder=3)
                ax.errorbar(x, yc, yerr=t["corr_sem"], fmt="-s", lw=1.2, ms=3.6,
                            color=COR_C, mec=COR_C, elinewidth=0.7, capsize=1.5,
                            label="Corrected I/F", zorder=4)

               
                if annot_x is None:
                    core = (x >= np.percentile(x, 20)) & (x <= np.percentile(x, 75))
                    k = np.flatnonzero(core)[np.argmax(np.abs(yc - yr)[core])]
                else:
                    k = int(np.argmin(np.abs(x - annot_x)))

                xa, y_lo, y_hi = x[k], min(yr[k], yc[k]), max(yr[k], yc[k])
                ax.annotate("", xy=(xa, y_hi), xytext=(xa, y_lo),
                            arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.9,
                                            shrinkA=3, shrinkB=3), zorder=5)
                label = (f"Slope reduced by {t['reduction']:.1f}%\n"
                         rf"${t['raw_rel']:+.2f}$ → ${t['corr_rel']:+.2f}\pm{t['corr_rel_err']:.2f}$ %/°")
                ax.annotate(label, xy=(xa, y_hi), xytext=(0, 14), textcoords="offset points",
                            ha="center", va="bottom", fontsize=8, color=INK, linespacing=1.3,
                            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRID, lw=0.6),
                            zorder=6)

                if show_metrics:
                    chi = "" if wname == "uniform" else rf",  $\chi^2_\nu$ = {t['red_chi2']:.2f}"
                    ax.text(0.03, 0.04, f"fRMS = {t['frms']:.1f}%{chi}",
                            transform=ax.transAxes, ha="left", va="bottom",
                            fontsize=7.5, color=INK2)

                pad = 0.12 * (max(yr.max(), yc.max()) - min(yr.min(), yc.min()))
                ax.set_ylim(min(yr.min(), yc.min()) - pad, max(yr.max(), yc.max()) + pad)

                if r == 0 and nc > 1:
                    ax.set_title(wname.replace("_", " "), fontsize=9.5, color=INK)
                if c == 0:
                    ax.set_ylabel(("" if nr == 1 else f"{case.replace('case', 'Case ')}\n") + "Mean I/F")
                if r == nr - 1:
                    ax.set_xlabel(r"Phase angle, $\alpha$ (°)")

        axes[0, 0].legend(loc=legend_loc, frameon=True, framealpha=1.0, edgecolor=GRID,
                          handlelength=1.8, handletextpad=0.5, borderpad=0.4)
        if title:
            fig.suptitle(title, fontsize=10.5, color=INK)

        if savepath:
            fig.savefig(f"{savepath}.pdf")
            fig.savefig(f"{savepath}.png")
            
    return fig



    ############################################# correlation #########################################


PARAM_ORDER = ["w", "g", "theta_bar", "h", "B0"]
CMAP_DIV = LinearSegmentedColormap.from_list("div_blue_orange", [BLUE_RAMP[5], "#ffffff", CURVE])


def param_correlation(case, wname):

    """Correlation matrix (DataFrame) from the fit's covariance."""
    
    res = results[(case, wname)]
    names = list(res.fitted_parameters)                     # covariance order = fit order
    cov = np.asarray(res.metadata["parameter_covariance"], dtype=float)
    sig = np.sqrt(np.diag(cov))

    # sanity check: diagonal must reproduce the reported 1σ errors
    errs = np.array([res.parameter_errors.get(p, np.nan) for p in names], dtype=float)
    ok = np.isfinite(errs)
    assert np.allclose(sig[ok], errs[ok], rtol=1e-6), "covariance order ≠ parameter order"

    with np.errstate(invalid="ignore", divide="ignore"):
        corr = cov / np.outer(sig, sig)
    order = [p for p in PARAM_ORDER if p in names] + [p for p in names if p not in PARAM_ORDER]
    idx = [names.index(p) for p in order]

    return pd.DataFrame(corr[np.ix_(idx, idx)], index=order, columns=order)



def plot_param_correlation(cases, weightings, figsize=None, savepath=None, title=None,
                           strong=0.9):
    """Lower-triangle (incl. diagonal) correlation heatmaps: rows = cases, columns = weightings.
    Off-diagonal |r| >= `strong` is outlined as a degeneracy flag."""
    cases = [cases] if isinstance(cases, str) else list(cases)
    weightings = [weightings] if isinstance(weightings, str) else list(weightings)
    nr, nc = len(cases), len(weightings)
    if figsize is None:
        figsize = (2.8 * nc + 0.9, 2.7 * nr + (0.4 if title else 0.1))

    norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    style = {**PUB_STYLE, "axes.grid": False,
             "xtick.minor.visible": False, "ytick.minor.visible": False,
             "xtick.top": False, "ytick.right": False}

    with plt.rc_context(style):
        fig, axes = plt.subplots(nr, nc, figsize=figsize, squeeze=False, constrained_layout=True)
        im = None
        for r, case in enumerate(cases):
            for c, wname in enumerate(weightings):
                ax = axes[r, c]
                if (case, wname) not in results:
                    ax.set_visible(False)
                    continue

                C = param_correlation(case, wname)
                k = len(C)
                M = C.to_numpy().copy()
                M[np.triu_indices(k, k=1)] = np.nan               # keep lower triangle + diagonal

                im = ax.imshow(M, cmap=CMAP_DIV, norm=norm)
                for i in range(k):
                    for j in range(i + 1):                         # j == i → diagonal
                        v = C.iat[i, j]
                        if np.isfinite(v):
                            ax.text(j, i, "1" if i == j else f"{v:+.2f}",
                                    ha="center", va="center", fontsize=8,
                                    color="white" if abs(v) > 0.6 else INK)
                            if i != j and abs(v) >= strong:
                                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False,
                                                           ec=INK, lw=1.2))
                        else:
                            ax.text(j, i, "n/a", ha="center", va="center", fontsize=7, color=MUTED)

                labels = [PARAM_TEX.get(p, p) for p in C.index]
                ax.set_xticks(range(k), labels)
                ax.set_yticks(range(k), labels)
                ax.set_xlim(-0.5, k - 0.5)
                ax.set_ylim(k - 0.5, -0.5)
                ax.tick_params(length=0)
                for s in ax.spines.values():
                    s.set_visible(False)

                if r == 0 and nc > 1:
                    ax.set_title(wname.replace("_", " "), fontsize=9.5, color=INK)
                if c == 0:
                    ax.set_ylabel(case.replace("case", "Case "), fontsize=10, color=INK)

        if im is not None:
            cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
            cb.set_label(r"Correlation coefficient, $r$")
            cb.outline.set_linewidth(0.6)
        if title:
            fig.suptitle(title, fontsize=10.5, color=INK)
        if savepath:
            fig.savefig(f"{savepath}.pdf")
            fig.savefig(f"{savepath}.png")
    return fig




    ############################################# heterogeneity #########################################


def heterogeneity_test(case, wname, inc_bin_deg=10):

    """Does each bin's leftover residual (r_other) track its internal pixel spread?"""

    res = results[(case, wname)]
    m = HapkeModel(enable_shoe=True, enable_roughness=True, fixed_parameters=fitting_cases[case])
    m.parameters.update(res.fitted_parameters)
    pred  = m._reflectance_numpy(geom)
    resid = obs - pred

    # r_other = residual minus its incidence-group mean (same split as cv_other_%)
    inc  = np.rad2deg(geom.incidence)
    ibin = (inc // inc_bin_deg).astype(int)
    trend = pd.Series(resid).groupby(ibin).transform("mean").to_numpy()
    r_other = resid - trend

    t = pd.DataFrame({
        "abs_r_other": np.abs(r_other),                       # I/F units
        "rel_r_other": np.abs(r_other) / obs,                 # fraction of the bin's I/F
        "iqr":         df["iqr_iof"].to_numpy(),
        "rel_iqr":     (df["iqr_iof"] / df["median_iof"]).to_numpy(),
        "std":         df["std_iof"].to_numpy(),
        "log_n":       np.log10(df["n_pixels"].to_numpy()),
    })

    def partial_r(x, y, z):
        # correlation of x and y after removing the linear effect of z from both
        rx = x - np.polyval(np.polyfit(z, x, 1), z)
        ry = y - np.polyval(np.polyfit(z, y, 1), z)
        return pearsonr(rx, ry)[0]

    rows = []
    for label, x, y in [("absolute: |r_other| vs IQR",        t["iqr"],     t["abs_r_other"]),
                        ("absolute: |r_other| vs std",        t["std"],     t["abs_r_other"]),
                        ("relative: |r_other|/I/F vs IQR/med", t["rel_iqr"], t["rel_r_other"])]:
        rows.append({"test": label,
                     "pearson_r":  pearsonr(x, y)[0],
                     "spearman_r": spearmanr(x, y)[0],
                     "partial_r (ctrl log n)": partial_r(x.to_numpy(), y.to_numpy(), t["log_n"].to_numpy())})
    return pd.DataFrame(rows).set_index("test").round(3), t



    ########################################## corner plots ##########################################

W_COLOR = {"floor": BLUE_RAMP[5], "statistical": CURVE,
           "robust_binned": MUTED, "uniform": BLUE_RAMP[2]}
CHI2_2D = {1: 2.30, 2: 6.18}          # Δχ² enclosing 68.3% / 95.4% for 2 parameters


def _ellipse(ax, mu, cov2, nsig, color, ls):

    vals, vecs = np.linalg.eigh(cov2)
    vals, vecs = vals[::-1], vecs[:, ::-1]

    if np.any(~np.isfinite(vals)) or np.any(vals <= 0):
        return
    
    s = CHI2_2D[nsig]
    ang = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    ax.add_patch(Ellipse(mu, 2 * np.sqrt(s * vals[0]), 2 * np.sqrt(s * vals[1]), angle=ang,
                         fill=False, ec=color, lw=1.1 if nsig == 1 else 0.8, ls=ls))


def plot_corner(case, weightings=("floor", "statistical", "robust_binned"), figsize=None,
                show_starts=True, start_rel_tol=1e-3, nsig=(1, 2), savepath=None, title=None):
    
    """Corner plot for one case: covariance ellipses (68/95%) per weighting,
    best-fit markers, optional multistart end points, Gaussian marginals on the diagonal."""
    
    weightings = [w for w in ([weightings] if isinstance(weightings, str) else weightings)
                  if (case, w) in results]
    ref = results[(case, weightings[0])]
    params = [p for p in PARAM_ORDER if p in ref.fitted_parameters]
    k = len(params)
    if figsize is None:
        figsize = (1.9 * k + 0.6, 1.9 * k + 0.6)

    # mean, σ, covariance per weighting (in `params` order)
    info = {}
    for w in weightings:
        r = results[(case, w)]
        names = list(r.fitted_parameters)
        idx = [names.index(p) for p in params]
        cov = np.asarray(r.metadata["parameter_covariance"], float)[np.ix_(idx, idx)]
        info[w] = dict(mu=np.array([r.fitted_parameters[p] for p in params]),
                       sig=np.sqrt(np.diag(cov)), cov=cov)

    # shared axis limits per parameter
    lims = []

    for j, p in enumerate(params):

        lo = min(info[w]["mu"][j] - 3.5 * np.nan_to_num(info[w]["sig"][j], nan=0) for w in weightings)
        hi = max(info[w]["mu"][j] + 3.5 * np.nan_to_num(info[w]["sig"][j], nan=0) for w in weightings)
        if hi <= lo:
            lo, hi = lo - 1e-3, hi + 1e-3
        lims.append((lo, hi))

    with plt.rc_context({**PUB_STYLE, "axes.grid": False}):
        fig, axes = plt.subplots(k, k, figsize=figsize, squeeze=False)
        for i in range(k):
            for j in range(k):
                ax = axes[i, j]
                if j > i:
                    ax.set_visible(False)
                    continue

                if i == j:                                         # marginals
                    xx = np.linspace(*lims[j], 300)
                    for w in weightings:
                        mu, sg = info[w]["mu"][j], info[w]["sig"][j]
                        if np.isfinite(sg) and sg > 0:
                            ax.plot(xx, np.exp(-0.5 * ((xx - mu) / sg) ** 2), color=W_COLOR[w], lw=1.2)
                        ax.axvline(mu, color=W_COLOR[w], lw=0.8, ls=":")
                    mu0, sg0 = info[weightings[0]]["mu"][j], info[weightings[0]]["sig"][j]
                    ax.set_title(rf"{PARAM_TEX.get(params[j], params[j])} $= {mu0:.4g} \pm {sg0:.2g}$",
                                 fontsize=8.5, color=INK)
                    ax.set_yticks([]); ax.set_ylim(0, 1.15)
                else:                                              # pairs
                    for w in weightings:
                        mu = info[w]["mu"][[j, i]]
                        cov2 = info[w]["cov"][np.ix_([j, i], [j, i])]
                        if show_starts and (case, w) in starts:
                            st = starts[(case, w)]
                            good = st["cost"] <= st["cost"].min() * (1 + start_rel_tol)
                            ax.scatter(st.loc[good, params[j]], st.loc[good, params[i]], s=4,
                                       color=W_COLOR[w], alpha=0.35, lw=0, zorder=1)
                        for n_ in nsig:
                            _ellipse(ax, mu, cov2, n_, W_COLOR[w], "-" if n_ == 1 else "--")
                        ax.plot(*mu, marker="+", ms=7, mew=1.3, color=W_COLOR[w], zorder=3)
                    ax.set_ylim(*lims[i])

                ax.set_xlim(*lims[j])
                ax.xaxis.set_major_locator(MaxNLocator(4, prune="both"))
                ax.yaxis.set_major_locator(MaxNLocator(4, prune="both"))
                ax.ticklabel_format(useOffset=False, style="plain")
                if i == k - 1:
                    ax.set_xlabel(PARAM_TEX.get(params[j], params[j]))
                    ax.tick_params(axis="x", rotation=45)
                else:
                    ax.set_xticklabels([])
                if j == 0 and i > 0:
                    ax.set_ylabel(PARAM_TEX.get(params[i], params[i]))
                elif i != j:
                    ax.set_yticklabels([])

        handles = [plt.Line2D([], [], color=W_COLOR[w], lw=1.4, label=w.replace("_", " "))
                   for w in weightings]
        handles += [plt.Line2D([], [], color=INK2, ls="-", lw=1.1, label="68% (1σ)"),
                    plt.Line2D([], [], color=INK2, ls="--", lw=0.8, label="95% (2σ)")]
        
        fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.98, 0.98),
                   frameon=True, edgecolor=GRID, title=case.replace("case", "Case "))
        
        fig.subplots_adjust(wspace=0.08, hspace=0.08)
        
        if title:
            fig.suptitle(title, fontsize=10.5, color=INK)

        if savepath:
            fig.savefig(f"{savepath}.pdf")
            fig.savefig(f"{savepath}.png")
            
    return fig






PARAM_ORDER = ["w", "g", "theta_bar", "h", "B0"]

def convergence_summary(case, wname, rel_tol=1e-6):

    """How many starts reached the global minimum, and how tightly."""

    st = starts[(case, wname)]
    ok = st[st["success"]]
    cmin = ok["cost"].min()
    glob = ok[(ok["cost"] - cmin) / cmin <= rel_tol]
    params = [p for p in PARAM_ORDER if p in st.columns]
    out = {"case": case, "weighting": wname, "n_starts": len(st),
           "n_success": len(ok), "n_global": len(glob), "frac_global": len(glob) / len(st)}
    
    for p in params:
        out[f"{p}_spread"] = glob[p].max() - glob[p].min()

    return out


def plot_convergence(case, wname, figsize=None, rel_tol=1e-6, savepath=None, title=None):

    """Initial vs final value per parameter, plus the sorted cost ladder."""

    st = starts[(case, wname)]
    params = [p for p in PARAM_ORDER if p in st.columns]
    ok = st["success"].to_numpy()
    cmin = st.loc[ok, "cost"].min()
    drel = ((st["cost"] - cmin) / cmin).to_numpy()
    glob = ok & (drel <= rel_tol)
    s = convergence_summary(case, wname, rel_tol)

    n = len(params) + 1
    if figsize is None:
        figsize = (2.3 * n + 0.4, 2.5)
    C_GLOB, C_LOC, C_FAIL = BLUE_RAMP[5], CURVE, MUTED

    with plt.rc_context(PUB_STYLE):
        fig, axes = plt.subplots(1, n, figsize=figsize, constrained_layout=True)

        for k, (ax, p) in enumerate(zip(axes[:-1], params)):

            x0, x1 = st[f"init_{p}"], st[p]
            ax.scatter(x0[glob], x1[glob], s=9, color=C_GLOB, lw=0, label="global minimum")
            ax.scatter(x0[ok & ~glob], x1[ok & ~glob], s=9, color=C_LOC, lw=0, label="other minimum")
            if (~ok).any():
                ax.scatter(x0[~ok], np.full((~ok).sum(), np.nanmin(x1)), s=9, marker="x",
                           color=C_FAIL, lw=0.8, label="failed")
            ax.axhline(results[(case, wname)].fitted_parameters[p], color=INK, lw=0.8, ls="--")
            ax.set_xlabel(f"Initial {PARAM_TEX.get(p, p)}")
            ax.set_ylabel(f"Final {PARAM_TEX.get(p, p)}")
            ax.ticklabel_format(useOffset=False, style="plain")
            ax.text(0.04, 0.95, rf"spread $= {s[p + '_spread']:.1e}$", transform=ax.transAxes,
                    ha="left", va="top", fontsize=7.5, color=INK2,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRID, lw=0.6))
            ax.set_title(f"({chr(97 + k)})", loc="left", fontsize=9.5, color=INK)

        ax = axes[-1]
        d = np.sort(drel[ok])
        ax.semilogy(np.arange(1, len(d) + 1), np.maximum(d, 1e-16), "o-", ms=2.5, lw=0.8, color=C_GLOB)
        ax.axhline(rel_tol, color=CURVE, lw=0.8, ls="--", label=f"tolerance {rel_tol:.0e}")
        ax.set_xlabel("Start (sorted by cost)")
        ax.set_ylabel(r"$(\mathrm{cost}-\mathrm{cost}_{\min})/\mathrm{cost}_{\min}$")
        ax.text(0.04, 0.95, f"{s['n_global']}/{s['n_starts']} at global min\n"
                            f"{s['n_starts'] - s['n_success']} failed",
                transform=ax.transAxes, ha="left", va="top", fontsize=7.5, color=INK2,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRID, lw=0.6))
        ax.legend(loc="lower right", frameon=True, edgecolor=GRID)
        ax.set_title(f"({chr(97 + n - 1)})", loc="left", fontsize=9.5, color=INK)

        axes[0].legend(loc="lower right", frameon=True, edgecolor=GRID, fontsize=7)

        if title:
            fig.suptitle(title, fontsize=10.5, color=INK)

        if savepath:
            fig.savefig(f"{savepath}.pdf")
            fig.savefig(f"{savepath}.png")
            
    return fig, s




    ################################# residual budget ####################################

def residual_budget(case, wname, bin_deg=10, n_iter=10):

    """CV after removing i, e, α trends one by one (backfitted), vs the noise of the bin means."""

    res = results[(case, wname)]
    m = HapkeModel(enable_shoe=True, enable_roughness=True, fixed_parameters=fitting_cases[case])
    m.parameters.update(res.fitted_parameters)
    resid = obs - m._reflectance_numpy(geom)
    mu = obs.mean()
    cv = lambda r: 100 * np.sqrt(np.mean(r**2)) / mu

    groups = {
        "incidence": (np.rad2deg(geom.incidence) // bin_deg).astype(int),
        "emission":  (np.rad2deg(geom.emission)  // bin_deg).astype(int),
        "phase":     (np.rad2deg(geom.phase)     // bin_deg).astype(int),
    }
    group_mean = lambda r, g: pd.Series(r).groupby(g).transform("mean").to_numpy()

    rows = [("total residual (CV-RMSE)", cv(resid))]

    # Step-by-step, single pass
    r = resid.copy()
    removed = []
    for name, g in groups.items():
        r = r - group_mean(r, g)
        removed.append(name[0])
        rows.append((f"after removing {'+'.join(removed)} trend", cv(r)))

    # Backfitting: cycle until the 1-D trends stop changing
    f = {k: np.zeros_like(resid) for k in groups}
    for _ in range(n_iter):
        for k, g in groups.items():
            partial = resid - sum(f[j] for j in groups if j != k)
            f[k] = group_mean(partial, g)
    r_left = resid - sum(f.values())
    rows.append(("after i+e+α (backfitted, converged)", cv(r_left)))

    # Noise of the bin means
    noise_cv = 100 * np.sqrt(np.mean((df["std_iof"] / np.sqrt(df["n_pixels"]))**2)) / mu
    rows.append(("noise of bin means (std/√n)", noise_cv))

    out = pd.DataFrame(rows, columns=["component", "CV_%"]).set_index("component").round(3)
    geom_part = np.sqrt(max(cv(resid)**2 - cv(r_left)**2, 0))
    print(f"geometry-explained part : {geom_part:.2f}%")
    print(f"non-geometric leftover  : {cv(r_left):.2f}%")
    print(f"leftover / noise        : {cv(r_left)/noise_cv:.0f}×")
    
    return out, r_left