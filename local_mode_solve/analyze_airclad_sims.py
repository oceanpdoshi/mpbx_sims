"""
TE00 -> TE00 SHG phase mismatch Delta_k(lambda) of the air-clad TFLN ridge sweep (MPBX), its flat points, and the SH
transfer functions sinc^2(Delta_k_QPM L_pol / 2) of devices poled at those flat points.

Sweep: t_LN = 200-700 nm (100 nm steps), fully etched (etch depth = t_LN), W_wg = 300-2000 nm (100 nm steps),
70 deg sidewall (from horizontal), no cladding (air). Each geometry was solved at lambda = 400-2000 nm in 20 nm steps.

Run it cell by cell (#%%) in VS Code / Spyder, or top to bottom: `python analyze_airclad_sims.py`.

Units: lengths in nm unless a name says _um; wavenumbers and Delta_k in rad/um; poling period in um.
Convention (same as qpm_tools.py): Delta_k = k_SH - 2 k_FH, first-order QPM poling period Lambda = 2 pi / Delta_k.
"""
#%% Imports and constants
import getpass
import os
import platform
import re

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy.interpolate import CubicHermiteSpline, CubicSpline

SAVE_FIGS = True    # True: write each figure as .svg into OUT_DIR
SAVE_TABLES = False  # True: write the geometry, Delta_k, flat-point and SH-transfer device tables as .csv into OUT_DIR

LABEL_FS = 14
TITLE_FS = 14
LEGEND_FS = 12
TICK_FS = 12
FIGSIZE = (13.33, 7.5)  # default PowerPoint slide [in]
DPI = 300
FH_REF_LINES_NM = (1550, 1348, 1060)  # dashed vertical reference lines at these FH wavelengths [nm] (all plots)

# Each geometry was solved in wavelength chunks on different grids (seams at 600 / 1000 / 1300 / 1700 nm), which
# disagree slightly at the seams (TE00 n_eff by up to ~7e-4). True: offset each chunk so n_eff and n_g are continuous.
STITCH_SEAMS = True

# SH transfer-function plots (section 4)
L_POL_MM = 4  # poled length of the device [mm]
L_POL_UM = L_POL_MM * 1e3
# Widths [nm] to plot for each t_LN [nm]. Each width's device is poled for its black X (best flat point);
# red_x=True also adds a dashed device poled for each of that width's red X's.
TF_WIDTHS = {
    200: {"widths": range(300, 1600 + 1, 100), "red_x": False},
    300: {"widths": range(300, 1600 + 1, 100), "red_x": False},
    400: {"widths": range(300, 1500 + 1, 100), "red_x": False},
    500: {"widths": range(300, 1200 + 1, 100), "red_x": True},
    600: {"widths": range(300, 1100 + 1, 100), "red_x": True},
    700: {"widths": range(300, 800 + 1, 100), "red_x": True},
}
SHOW_INDIVIDUAL_FIGS = False  # section 6: also display the per-width figures (else they are only saved, with SAVE_FIGS)

#%% Paths (root prefix and user name depend on the platform)
SYSTEM = platform.system()
USER = getpass.getuser()
if SYSTEM == "Darwin":  # macOS
    ROOT_PREFIX = f"/Users/{USER}/"
elif SYSTEM == "Windows":
    ROOT_PREFIX = f"C:/Users/{USER}/"
else:
    raise OSError(f"Unsupported operating system: {SYSTEM}")

MPBX_SIMS_DIR = os.path.join(ROOT_PREFIX, "MIT Dropbox", "Sagar Doshi", "MPBX_SIMS")
SWEEP_DIR = os.path.join(MPBX_SIMS_DIR, "tLN200-700_etch200-700_w300-2000_sw70_airclad_11-24-02-29")
if not os.path.isdir(SWEEP_DIR):
    raise FileNotFoundError(f"Sweep folder not found: {SWEEP_DIR}")

# Outputs go next to this script, in local_mode_solve/airclad_sim_results/ (git-ignored).
# __file__ is undefined when the cells run in a Jupyter kernel: fall back to the working directory.
HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
if os.path.basename(HERE) != "local_mode_solve" and os.path.isdir(os.path.join(HERE, "local_mode_solve")):
    HERE = os.path.join(HERE, "local_mode_solve")  # the working directory was the repo root
OUT_DIR = os.path.join(HERE, "airclad_sim_results")

print(f"sweep:   {SWEEP_DIR}\noutputs: {OUT_DIR}")


#%% 1. Geometry table: one row per (t_LN, W_wg), with the paths of that geometry's result files
def build_geometry_table(sweep_dir):
    """
    Geometries of a sweep, indexed by (t_LN_nm, W_wg_nm), from the sweep's run_summary.csv (lengths in um there).

    Columns: etch_depth_nm, sidewall_deg (from horizontal), t_clad_nm (0 = air),
             fpath_tracks (<name>_tracks.csv: tracked TE00 ... TM30 branches vs. lambda),
             fpath_modes  (<name>_modes.csv: every solved mode vs. lambda).
    """
    summary = pd.read_csv(os.path.join(sweep_dir, "run_summary.csv"))
    incomplete = summary.loc[~summary["complete"].astype(bool), "name"].tolist()
    if incomplete:
        print(f"WARNING: {len(incomplete)} geometries did not finish: {incomplete}")

    um_to_nm = lambda s: np.rint(1000 * s).astype(int)
    geoms = pd.DataFrame({
        "t_LN_nm":       um_to_nm(summary["t_ln"]),
        "W_wg_nm":       um_to_nm(summary["w_top"]),
        "etch_depth_nm": um_to_nm(summary["etch_depth"]),
        "sidewall_deg":  summary["sidewall_deg"],
        "t_clad_nm":     um_to_nm(summary["t_clad"]),
        "fpath_tracks":  [os.path.join(sweep_dir, n, f"{n}_tracks.csv") for n in summary["name"]],
        "fpath_modes":   [os.path.join(sweep_dir, n, f"{n}_modes.csv") for n in summary["name"]],
    }).set_index(["t_LN_nm", "W_wg_nm"]).sort_index()

    if not geoms.index.is_unique:
        raise ValueError("More than one geometry with the same (t_LN, W_wg)")
    missing = [f for f in pd.concat([geoms["fpath_tracks"], geoms["fpath_modes"]]) if not os.path.isfile(f)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} result files missing, e.g. {missing[0]}")
    return geoms


SEAM_RE = re.compile(r"λ = (?P<lam_um>[\d.]+) µm\s+(?P<target>\w+)\s+(?P<chunk_lo>\S+) - (?P<chunk_hi>[^\s:]+):"
                     r"\s+Δn_eff (?P<dneff>\S+)\s+Δn_g (?P<dng>\S+)")


def load_seams(t_LN_nm, W_wg_nm):
    """
    Chunk seams of one geometry, from its <name>_summary.txt: at each chunk boundary the solver solved the same
    wavelength on both chunks' grids and listed, per mode, the lower-chunk minus upper-chunk n_eff and n_g.
    Columns: lam_um, target, chunk_lo, chunk_hi, dneff, dng.
    """
    fpath = GEOMS.loc[(t_LN_nm, W_wg_nm), "fpath_tracks"][:-len("_tracks.csv")] + "_summary.txt"
    with open(fpath, encoding="utf-8") as fh:
        seams = pd.DataFrame([m.groupdict() for m in SEAM_RE.finditer(fh.read())], columns=list(SEAM_RE.groupindex))
    return seams.astype({"lam_um": float, "dneff": float, "dng": float})


def stitch_chunks(track, seams):
    """
    Offset each solver chunk of a track so n_eff and n_g are continuous across the chunk seams, anchored to the track's
    first chunk (shortest wavelengths, finest grid): offset(upper chunk) = offset(lower chunk) + seam difference.
    The raw values jump at the seams because the chunks use different grids. That is discretization error, not
    physics, but it shows up wherever Delta_k is very flat. A chunk with no seam entry linking it to the chunks below
    keeps its raw values (offset NaN). Adds the offsets applied as columns neff_offset and ng_offset.
    """
    parts = []
    for target, tr in track.groupby("target", sort=False):
        offsets = {tr["chunk"].iloc[0]: (0.0, 0.0)}
        for _, s in seams[seams["target"] == target].sort_values("lam_um").iterrows():
            if s["chunk_lo"] in offsets:
                d_n, d_ng = offsets[s["chunk_lo"]]
                offsets[s["chunk_hi"]] = (d_n + s["dneff"], d_ng + s["dng"])
        tr = tr.assign(neff_offset=tr["chunk"].map(lambda c: offsets.get(c, (np.nan,))[0]),
                       ng_offset=tr["chunk"].map(lambda c: offsets.get(c, (np.nan, np.nan))[1]))
        parts.append(tr.assign(neff=tr["neff"] + tr["neff_offset"].fillna(0), ng=tr["ng"] + tr["ng_offset"].fillna(0)))
    return pd.concat(parts) if parts else track


def load_tracks(t_LN_nm, W_wg_nm, target="TE00", stitch=None):
    """
    Tracked mode branch `target` (TE00, TM00, TE10, ...; None = all) of one geometry, sorted by wavelength.
    A row exists only where that mode is guided, so the branch ends at its cutoff.
    stitch (default STITCH_SEAMS): make n_eff and n_g continuous across the solver's chunk seams (stitch_chunks).
    Columns: target, lam_um, lam_nm, chunk, mode, neff, ng, te_frac, edge_frac, flags (+ neff_offset, ng_offset).
    """
    df = pd.read_csv(GEOMS.loc[(t_LN_nm, W_wg_nm), "fpath_tracks"])
    if target is not None:
        df = df[df["target"] == target]
    df.insert(2, "lam_nm", np.rint(1000 * df["lam_um"]).astype(int))
    df = df.sort_values(["target", "lam_nm"])
    if stitch is None:
        stitch = STITCH_SEAMS
    if stitch:
        df = stitch_chunks(df, load_seams(t_LN_nm, W_wg_nm))
    return df.sort_values(["target", "lam_nm"]).reset_index(drop=True)


def load_modes(t_LN_nm, W_wg_nm):
    """Every solved mode of one geometry: one row per (lambda, mode), modes ranked by descending n_eff."""
    df = pd.read_csv(GEOMS.loc[(t_LN_nm, W_wg_nm), "fpath_modes"])
    df.insert(1, "lam_nm", np.rint(1000 * df["lam_um"]).astype(int))
    return df


GEOMS = build_geometry_table(SWEEP_DIR)

# The air-clad sweep by construction: full etch, 70 deg sidewall, no cladding
assert (GEOMS["etch_depth_nm"] == GEOMS.index.get_level_values("t_LN_nm")).all()
assert (GEOMS["sidewall_deg"] == 70).all() and (GEOMS["t_clad_nm"] == 0).all()

if STITCH_SEAMS:
    _offs = pd.concat([load_tracks(t, W, "TE00")[["chunk", "neff_offset", "ng_offset"]] for t, W in GEOMS.index])
    print(f"TE00 chunk seams stitched: |n_eff offset| up to {_offs['neff_offset'].abs().max():.1e}, "
          f"|n_g offset| up to {_offs['ng_offset'].abs().max():.1e}; "
          f"{_offs['neff_offset'].isna().sum()} points in chunks with no seam to align to (left as solved)")

T_LN_NM = GEOMS.index.unique("t_LN_nm").to_numpy()
W_WG_NM = GEOMS.index.unique("W_wg_nm").to_numpy()
print(f"{len(GEOMS)} geometries: t_LN = {T_LN_NM.tolist()} nm, W_wg = {W_WG_NM.min()}-{W_WG_NM.max()} nm "
      f"({len(W_WG_NM)} widths)")
print(GEOMS.drop(columns=["fpath_tracks", "fpath_modes"]).head())

# Example query, e.g. the TE00 dispersion of t_LN = 400 nm, W_wg = 1200 nm:
# te00 = load_tracks(400, 1200, "TE00"); te00.plot(x="lam_nm", y="neff")


#%% 2. Delta_k(lambda) = k_SH - 2 k_FH (TE00 -> TE00) for every geometry
LAM_FH_NM = np.arange(800, 2000 + 1, 1.0)  # FH grid [nm]; lambda_SH = lambda_FH / 2 spans 400-1000 nm
TABLE_STEP_NM = 10                          # FH step of the saved Delta_k table [nm]


def _within_solved(lam_nm, lam_solved_nm):
    """True where lam_nm lies between two solved wavelengths that are adjacent on the solver grid (no gap)."""
    i = np.clip(np.searchsorted(lam_solved_nm, lam_nm), 1, len(lam_solved_nm) - 1)
    step = np.median(np.diff(lam_solved_nm))
    no_gap = (lam_solved_nm[i] - lam_solved_nm[i - 1]) <= 1.5 * step
    return (lam_nm >= lam_solved_nm[0]) & (lam_nm <= lam_solved_nm[-1]) & no_gap


def delta_k_TE00(te00, lam_FH_nm):
    """
    Delta_k = 2 pi n_SH / lambda_SH - 2 * 2 pi n_FH / lambda_FH [rad/um] on the FH grid lam_FH_nm, lambda_SH = lambda_FH / 2.

    te00: the TE00 track of one geometry (load_tracks). The solver grid is 20 nm, so lambda_SH = lambda_FH / 2 is
    mostly off-grid: n_eff is interpolated with a cubic Hermite spline that passes through every solved n_eff AND
    matches the solver's slope there, dn_eff/dlambda = (n_eff - n_g) / lambda (n_g includes material dispersion).
    NaN where the FH or SH wavelength is outside the solved TE00 branch (TE00 cut off at long wavelengths).
    te_frac_FH / te_frac_SH: TE00 polarization purity, linearly interpolated; it dips at TE/TM anticrossings.

    The slope comes from the solver's group indices, which is exactly the derivative of the Delta_k above:
        dDelta_k/dlambda_SH = -2 pi (n_g,SH - n_g,FH) / lambda_SH^2   [rad/um per nm of SH wavelength]
    It is zero where the FH and SH group velocities match (the flat points, section 2b). Because the Hermite n_eff
    honours the same n_g, the flat points sit where the Delta_k used for plotting and for the transfer functions is
    flat, also next to under-resolved TE/TM anticrossings (a plain n_eff spline put them up to ~20 nm off there).
    The slope is not taken by differentiating the Delta_k curve, which would pick up small kinks where the solver
    grid changes (chunk seams, e.g. 1300 nm).
    """
    lam_s = te00["lam_nm"].to_numpy(float)
    lam_FH = np.asarray(lam_FH_nm, dtype=float)
    lam_SH = lam_FH / 2
    ok = _within_solved(lam_FH, lam_s) & _within_solved(lam_SH, lam_s)
    on_branch = lambda spline, lam: np.where(ok, spline(lam), np.nan)

    n_s, ng_s = te00["neff"].to_numpy(), te00["ng"].to_numpy()
    neff = CubicHermiteSpline(lam_s, n_s, (n_s - ng_s) / lam_s)  # slope per nm, consistent with lam_s in nm
    n_FH, n_SH = on_branch(neff, lam_FH), on_branch(neff, lam_SH)
    k_FH = 2 * np.pi * n_FH / (lam_FH / 1000)  # [rad/um]
    k_SH = 2 * np.pi * n_SH / (lam_SH / 1000)
    delta_k = k_SH - 2 * k_FH

    ng = CubicSpline(lam_s, ng_s)
    ng_FH, ng_SH = on_branch(ng, lam_FH), on_branch(ng, lam_SH)
    slope = -2 * np.pi * (ng_SH - ng_FH) / (lam_SH / 1000) ** 2 / 1000  # [rad/um per nm]

    te_frac = lambda lam: np.where(ok, np.interp(lam, lam_s, te00["te_frac"].to_numpy()), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        period_um = 2 * np.pi / delta_k
    return pd.DataFrame({"lam_FH_nm": lam_FH, "lam_SH_nm": lam_SH, "neff_FH": n_FH, "neff_SH": n_SH,
                         "ng_FH": ng_FH, "ng_SH": ng_SH, "te_frac_FH": te_frac(lam_FH), "te_frac_SH": te_frac(lam_SH),
                         "delta_k_rad_per_um": delta_k, "period_um": period_um,
                         "dDk_dlamSH_rad_per_um_per_nm": slope})


# One row per (t_LN, W_wg, lambda_FH); NaN rows (past the TE00 cutoff) are kept so the plotted lines break there
DK = pd.concat([delta_k_TE00(load_tracks(t, W, "TE00"), LAM_FH_NM).assign(t_LN_nm=t, W_wg_nm=W)
                for t, W in GEOMS.index], ignore_index=True)
DK = DK[["t_LN_nm", "W_wg_nm"] + [c for c in DK.columns if c not in ("t_LN_nm", "W_wg_nm")]]

valid = DK.dropna(subset=["delta_k_rad_per_um"])
if (valid["delta_k_rad_per_um"] <= 0).any():
    print("WARNING: Delta_k <= 0 somewhere: the poling-period axis is undefined there")
print(f"Delta_k range: {valid['delta_k_rad_per_um'].min():.3f} - {valid['delta_k_rad_per_um'].max():.3f} rad/um "
      f"(Lambda = {valid['period_um'].min():.3f} - {valid['period_um'].max():.3f} um)")
print("\nLongest FH wavelength with a guided TE00 at both FH and SH [nm] (TE00 cutoff):")
print(valid.groupby(["t_LN_nm", "W_wg_nm"])["lam_FH_nm"].max().unstack("W_wg_nm").astype(int).to_string())
print("\nPoling period at lambda_FH = 1550 nm [um] (NaN: TE00 cut off):")
print(DK[DK["lam_FH_nm"] == 1550].pivot(index="t_LN_nm", columns="W_wg_nm", values="period_um").round(3).to_string())


#%% 2b. Flat points: where Delta_k is (near-)constant vs. wavelength
def flat_points(dk_geom):
    """
    Flat points of one geometry's Delta_k curve (its DK rows on the 1 nm FH grid).

    Every zero of dDelta_k/dlambda_SH (n_g,SH = n_g,FH: group-velocity matching; a local min or max of Delta_k) is a
    flat point. The best one is the zero with the smallest curvature |d^2 Delta_k/dlambda_SH^2|, i.e. the widest
    SHG bandwidth. A curve with no zero (Delta_k monotonic) has one flat point: its smallest |dDelta_k/dlambda_SH|.
    Returns those DK rows plus d2Dk_dlamSH2 [rad/um per nm^2], kind ('zero' or 'min_slope') and best (bool).
    """
    d = dk_geom.reset_index(drop=True)
    s = d["dDk_dlamSH_rad_per_um_per_nm"].to_numpy()
    if np.isnan(s).all():
        return d.iloc[:0]
    curv = np.gradient(s, d["lam_SH_nm"].to_numpy())
    k = np.flatnonzero(s[:-1] * s[1:] <= 0)                       # sign change between k and k+1 (NaN: False)
    idx = np.unique(np.where(np.abs(s[k]) <= np.abs(s[k + 1]), k, k + 1))  # grid point closer to the zero
    if idx.size:
        kind, best = "zero", idx[np.argmin(np.nan_to_num(np.abs(curv[idx]), nan=np.inf))]
    else:
        kind, best = "min_slope", np.nanargmin(np.abs(s))
        idx = np.array([best])
    return d.iloc[idx].assign(d2Dk_dlamSH2_rad_per_um_per_nm2=curv[idx], kind=kind, best=idx == best)


FLAT = pd.concat([flat_points(d) for _, d in DK.groupby(["t_LN_nm", "W_wg_nm"])], ignore_index=True)

n_zero = FLAT[FLAT["kind"] == "zero"].groupby(["t_LN_nm", "W_wg_nm"]).size()
print(f"{len(FLAT)} flat points: {len(n_zero)} curves have zeros of dDelta_k/dlambda_SH "
      f"({n_zero.value_counts().sort_index().to_dict()} curves with 1/2/3... zeros), "
      f"{(FLAT['kind'] == 'min_slope').sum()} are monotonic (min |slope| only)")
print("\nFH wavelength of the best flat point (black X) [nm]:")
print(FLAT[FLAT["best"]].pivot(index="t_LN_nm", columns="W_wg_nm", values="lam_FH_nm").astype(int).to_string())


#%% 3. Plot Delta_k vs. lambda_FH: one figure per t_LN, one curve per W_wg
def width_colors(widths):
    """{W_wg: color}: viridis over every simulated width, so a width has the same color in every figure."""
    colors = plt.cm.viridis(np.linspace(0, 0.92, len(W_WG_NM)))
    return {W: colors[np.flatnonzero(W_WG_NM == W)[0]] for W in widths}


def setup_wavelength_axes(ax, xlim=None, fh_step=100):
    """
    FH wavelength x-axis with the SH wavelength (= FH / 2) twin axis on top, whose ticks are the FH ticks / 2 and so
    sit exactly on them; the major grid; and the FH reference lines. Returns the SH axis.
    xlim: FH range [nm] (default: the full 800-2000 nm); fh_step: FH tick step [nm] (default 100, so 50 nm SH ticks).
    """
    xlim = (LAM_FH_NM[0], LAM_FH_NM[-1]) if xlim is None else xlim
    for lam in FH_REF_LINES_NM:
        ax.axvline(lam, color="k", ls="--", lw=1, alpha=0.5)
    ax.set_xlim(*xlim)
    fh_ticks = fh_step * np.arange(np.ceil(xlim[0] / fh_step - 1e-9), np.floor(xlim[1] / fh_step + 1e-9) + 1)
    tick_label = mticker.FuncFormatter(lambda v, _: f"{round(v, 6):.10g}")  # plain numbers, no offset / float noise
    ax.set_xticks(fh_ticks)
    ax.xaxis.set_major_formatter(tick_label)
    ax.set_xlabel("FH wavelength (nm)", fontsize=LABEL_FS)
    ax.tick_params(labelsize=TICK_FS)
    ax.grid(True, which="major", axis="both", color="k", alpha=0.5)

    ax_sh = ax.secondary_xaxis("top", functions=(lambda x: x / 2, lambda x: 2 * x))
    ax_sh.set_xticks(fh_ticks / 2)
    ax_sh.xaxis.set_major_formatter(tick_label)
    ax_sh.set_xlabel("SH wavelength (nm)", fontsize=LABEL_FS)
    ax_sh.tick_params(labelsize=TICK_FS)
    return ax_sh


def dk_to_period(x):
    """Lambda = 2 pi / Delta_k; the map is its own inverse, so it also converts Lambda -> Delta_k."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return 2 * np.pi / np.asarray(x, dtype=float)


class ReciprocalLocator(mticker.Locator):
    """
    Round tick values for the poling-period axis, drawn at their exact (reciprocal) heights Delta_k = 2 pi / Lambda.
    Equal Lambda steps crowd together toward small Delta_k (long periods, bottom of the axis), so no fixed step works.
    Instead, candidates are added roundest first (1, 2, 5 x 10^n, then 2.5, 3, 4, ...) and kept only if they are at
    least min_frac of the axis height away from every tick already kept, which fills the axis about evenly.
    When zoomed in so far that fewer than 3 survive, it falls back to evenly stepped round values.
    """
    TIERS = ((1, 2, 5), (2.5, 3, 4), (1.5, 6, 8), (1.2, 1.4, 1.6, 1.8, 3.5, 4.5, 7, 9))

    def __init__(self, to_parent, min_frac=0.06):
        self.to_parent, self.min_frac = to_parent, min_frac

    def __call__(self):
        return self.tick_values(*self.axis.get_view_interval())

    def tick_values(self, vmin, vmax):
        vmin, vmax = sorted((vmin, vmax))
        if not (np.isfinite(vmin) and np.isfinite(vmax) and vmin > 0):
            return np.array([])
        span = abs(np.diff(self.to_parent([vmin, vmax]))[0])
        decades = range(int(np.floor(np.log10(vmin))), int(np.ceil(np.log10(vmax))) + 1)
        kept = []
        for tier in self.TIERS:
            for e in decades:
                for m in tier:
                    v = round(m * 10.0**e, 12)
                    if vmin <= v <= vmax and all(abs(self.to_parent(v) - self.to_parent(k)) >= self.min_frac * span
                                                 for k in kept):
                        kept.append(v)
        if len(kept) < 3:
            ticks = mticker.MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]).tick_values(vmin, vmax)
            return ticks[(ticks >= vmin) & (ticks <= vmax)]
        return np.sort(kept)


def plot_delta_k(dk_t, flat_t, t_LN_nm):
    """
    Delta_k(lambda_FH) for every W_wg of one t_LN, with SH wavelength (top) and poling period (right) axes.
    Flat points (flat_t, from flat_points) are marked with an X: red for every one, black for each curve's best.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE, tight_layout=True)
    for W, color in width_colors(np.sort(dk_t["W_wg_nm"].unique())).items():
        d = dk_t[dk_t["W_wg_nm"] == W]
        ax.plot(d["lam_FH_nm"], d["delta_k_rad_per_um"], color=color, lw=2, label=f"{W}", rasterized=True)

    # No label, so the markers stay out of the legend; clip_on=False keeps an X at the 2000 nm edge whole
    # (skip empty sets: an empty unclipped line has a (0, 0) bbox that tight_layout would make room for)
    for best, color in ((False, "red"), (True, "black")):
        f = flat_t[flat_t["best"] == best]
        if f.empty:
            continue
        ax.plot(f["lam_FH_nm"], f["delta_k_rad_per_um"], ls="none", marker="x", ms=8, mew=2, color=color,
                zorder=3, clip_on=False, rasterized=True)

    setup_wavelength_axes(ax)
    ax.set_ylabel(r"$\Delta k(\lambda)$ (rad/µm)", fontsize=LABEL_FS)
    ax.set_title(rf"$t_{{LN}}$ = {t_LN_nm} nm, airclad", fontsize=TITLE_FS, pad=12)  # pad: clear the SH axis label
    if ax.get_ylim()[0] <= 0:  # keep Delta_k > 0 so the poling-period axis stays finite
        ax.set_ylim(bottom=0.5 * np.nanmin(dk_t["delta_k_rad_per_um"]))

    # Right: poling period that compensates Delta_k (round values, reciprocal spacing)
    ax_pp = ax.secondary_yaxis("right", functions=(dk_to_period, dk_to_period))
    ax_pp.yaxis.set_major_locator(ReciprocalLocator(dk_to_period))
    ax_pp.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax_pp.set_ylabel(r"Poling period $\Lambda = 2\pi/\Delta k$ (µm)", fontsize=LABEL_FS)
    ax_pp.tick_params(labelsize=TICK_FS)

    ax.legend(title=r"$W_{wg}$ (nm)", fontsize=LEGEND_FS, title_fontsize=LEGEND_FS,
              loc="center left", bbox_to_anchor=(1.1, 0.5))
    return fig, ax


for _fig in globals().get("FIGS", {}).values():  # re-running this cell: close the previous run's figures
    plt.close(_fig)
FIGS = {}
for t_LN, dk_t in DK.groupby("t_LN_nm"):
    fig, ax = plot_delta_k(dk_t, FLAT[FLAT["t_LN_nm"] == t_LN], t_LN)
    FIGS[t_LN] = fig
    if SAVE_FIGS:
        os.makedirs(OUT_DIR, exist_ok=True)
        fig.savefig(os.path.join(OUT_DIR, f"delta_k_TE00_SHG_tLN{t_LN}nm_airclad.svg"), dpi=DPI, transparent=True)
plt.show()
if SAVE_FIGS:
    print(f"saved {len(FIGS)} Delta_k figures to {OUT_DIR}")


#%% 4. SH transfer function sinc^2(Delta_k_QPM L_pol / 2) of devices poled at the flat points
TF_X_MAX = 40        # fine grid wherever |Delta_k_QPM L/2| < this [rad] (elsewhere T < 1/40^2 ~ 6e-4: 1 nm grid)
TF_PHASE_STEP = 0.05  # fine-grid step: largest change of the sinc argument per step [rad] (>= ~55 samples per FWHM)


def _fine_grid(lam_c, x_c, rate_c):
    """
    Fine FH grid [nm] over every stretch of the coarse grid lam_c where the transfer function can be non-negligible:
    |x_c| < TF_X_MAX, or x_c changes sign between two coarse points (a phase-matching point in between). x_c is the
    sinc argument Delta_k_QPM L/2 and rate_c = |dx/dlambda_FH| [rad/nm] on lam_c. Each stretch gets its own step,
    TF_PHASE_STEP / (max rate in it), capped at 0.1 nm.
    """
    sign_change = np.sign(x_c[:-1]) * np.sign(x_c[1:]) < 0
    need = np.abs(x_c) < TF_X_MAX
    need[:-1] |= sign_change
    need[1:] |= sign_change
    need[1:] |= need[:-1].copy()  # widen each stretch by one coarse point on both sides
    need[:-1] |= need[1:].copy()
    idx = np.flatnonzero(need)
    if not idx.size:
        return np.array([])
    breaks = np.flatnonzero(np.diff(idx) > 1)
    grids = []
    for i0, i1 in zip(np.r_[idx[0], idx[breaks + 1]], np.r_[idx[breaks], idx[-1]]):
        rate = np.nanmax(rate_c[i0:i1 + 1]) if np.isfinite(rate_c[i0:i1 + 1]).any() else 0
        step = min(TF_PHASE_STEP / rate, 0.1) if rate > 0 else 0.1
        grids.append(np.arange(lam_c[i0], lam_c[i1] + step / 2, step))
    return np.concatenate(grids)


def _half_max_edges(lam, T, i0):
    """
    Half-max crossings (left, right) [nm] of the lobe of T that contains index i0 (linear interpolation);
    NaN on a side where the lobe runs off the data (range edge or TE00 cutoff). FWHM = right - left.
    """
    stop = ~(T >= 0.5)  # below half max, or NaN (past the TE00 cutoff)
    left, right = np.flatnonzero(stop[:i0]), i0 + np.flatnonzero(stop[i0:])
    cross = lambda a, b: lam[a] + (0.5 - T[a]) * (lam[b] - lam[a]) / (T[b] - T[a])
    lo = cross(left[-1], left[-1] + 1) if left.size and not np.isnan(T[left[-1]]) else np.nan
    hi = cross(right[0] - 1, right[0]) if right.size and not np.isnan(T[right[0]]) else np.nan
    return lo, hi


def sh_transfer(te00, dk_geom, flat_pt, L_um):
    """
    SH transfer function of one device: TE00 -> TE00 SHG in one geometry, first-order QPM with the poling period that
    phase-matches the flat point flat_pt (a FLAT row at lambda_0), Lambda = 2 pi / Delta_k(lambda_0):
        Delta_k_QPM(lambda) = Delta_k(lambda) - Delta_k(lambda_0)
        T(lambda) = sinc^2(Delta_k_QPM L / 2),   sinc(x) = sin(x) / x,   so T(lambda_0) = 1
    Where Delta_k is not monotonic, it can return to Delta_k(lambda_0) at other wavelengths: the same poling period
    phase-matches there too, so T has more peaks of height 1 (usually narrow, where Delta_k is steep).
    Evaluated on the 1 nm FH grid plus a fine grid (_fine_grid) over every stretch where T can be non-negligible,
    so the step adapts to L and to the dispersion (~0.003 nm for the narrowest t_LN = 200 nm peaks at 4 mm).

    te00: the geometry's TE00 track (load_tracks); dk_geom: its DK rows (1 nm grid, with the slope).
    Returns (curve, info): curve has lam_FH_nm, lam_SH_nm, dk_qpm_rad_per_um, transfer; info is a dict for DEVICES.
    """
    lam0, dk0 = flat_pt["lam_FH_nm"], flat_pt["delta_k_rad_per_um"]
    lam_c = dk_geom["lam_FH_nm"].to_numpy()
    x_c = (dk_geom["delta_k_rad_per_um"].to_numpy() - dk0) * L_um / 2
    rate_c = np.abs(dk_geom["dDk_dlamSH_rad_per_um_per_nm"].to_numpy()) / 2 * L_um / 2  # |dx/dlambda_FH| [rad/nm]
    fine = _fine_grid(lam_c, x_c, rate_c)
    lam = np.union1d(np.union1d(lam_c, fine[(fine >= lam_c[0]) & (fine <= lam_c[-1])]), [lam0])

    dk_qpm = delta_k_TE00(te00, lam)["delta_k_rad_per_um"].to_numpy() - dk0
    transfer = np.sinc(dk_qpm * L_um / 2 / np.pi) ** 2  # np.sinc(x) = sin(pi x) / (pi x)
    curve = pd.DataFrame({"lam_FH_nm": lam, "lam_SH_nm": lam / 2, "dk_qpm_rad_per_um": dk_qpm, "transfer": transfer})

    i0 = int(np.searchsorted(lam, lam0))
    lobe_lo, lobe_hi = _half_max_edges(lam, transfer, i0)
    fwhm = lobe_hi - lobe_lo  # NaN if the main lobe runs off the data
    step0 = np.diff(lam[max(i0 - 1, 0):i0 + 2]).max()  # grid step at lambda_0
    above = np.r_[False, transfer > 0.5, False]
    n_lobes = int(np.sum(above[1:] & ~above[:-1]))  # separate stretches above half max
    info = {"lam0_FH_nm": lam0, "lam0_SH_nm": lam0 / 2, "delta_k0_rad_per_um": dk0, "period_um": flat_pt["period_um"],
            "fwhm_FH_nm": fwhm, "fwhm_SH_nm": fwhm / 2, "lobe_lo_FH_nm": lobe_lo, "lobe_hi_FH_nm": lobe_hi,
            "fine_step_nm": step0, "samples_per_fwhm": fwhm / step0, "n_lobes_above_half": n_lobes}
    return curve, info


# One device per (t_LN, W_wg, flat point) to plot; TF_CURVES[i] is the transfer function of DEVICES row i
dev_rows, TF_CURVES = [], []
for t_LN, cfg in TF_WIDTHS.items():
    for W in cfg["widths"]:
        if (t_LN, W) not in GEOMS.index:
            raise KeyError(f"TF_WIDTHS: no simulated geometry t_LN = {t_LN} nm, W_wg = {W} nm")
        pts = FLAT[(FLAT["t_LN_nm"] == t_LN) & (FLAT["W_wg_nm"] == W) & (FLAT["best"] | cfg["red_x"])]
        te00 = load_tracks(t_LN, W, "TE00")
        dk_geom = DK[(DK["t_LN_nm"] == t_LN) & (DK["W_wg_nm"] == W)]
        for _, p in pts.sort_values("best", ascending=False).iterrows():  # black X first
            curve, info = sh_transfer(te00, dk_geom, p, L_POL_UM)
            dev_rows.append({"t_LN_nm": t_LN, "W_wg_nm": W, "x_point": "black" if p["best"] else "red",
                             "kind": p["kind"], **info})
            TF_CURVES.append(curve)
if not dev_rows:
    raise ValueError("TF_WIDTHS selects no geometries: nothing for section 4 to plot")
DEVICES = pd.DataFrame(dev_rows)

print(f"L_pol = {L_POL_MM:g} mm: {len(DEVICES)} devices ({(DEVICES['x_point'] == 'red').sum()} at red X's)")
print(DEVICES[["t_LN_nm", "W_wg_nm", "x_point", "lam0_FH_nm", "period_um", "fwhm_FH_nm", "samples_per_fwhm",
               "n_lobes_above_half"]].round({"period_um": 3, "fwhm_FH_nm": 3, "samples_per_fwhm": 0}).to_string(index=False))
print("(n_lobes_above_half > 1: the same poling period also phase-matches other wavelengths)")
if (DEVICES["samples_per_fwhm"] < 20).any():
    print("WARNING: some peaks have < 20 samples across their FWHM: lower TF_PHASE_STEP")
if DEVICES["fwhm_FH_nm"].isna().any():
    print("NOTE: NaN FWHM = the main lobe runs off the 800-2000 nm range or into the TE00 cutoff")


def _fmt_3sig(v):
    """3 significant figures without a trailing '.' (0.190, 41.6, 118); 'n/a' for NaN (peak runs off the data)."""
    if not np.isfinite(v):
        return "n/a"
    v = float(f"{v:.3g}")  # round first, so e.g. 99.96 -> 100 (not 100.0)
    return f"{v:.{max(0, 2 - int(np.floor(np.log10(abs(v)))))}f}" if v else "0"


def _nice_fh_step(span_nm, max_ticks=8):
    """Smallest FH tick step of 1, 2 or 5 x 10^n nm giving at most max_ticks ticks over span_nm (SH step = half)."""
    for e in range(-4, 4):
        for m in (1, 2, 5):
            if span_nm / (m * 10.0**e) <= max_ticks:
                return m * 10.0**e
    return 100.0


def plot_sh_transfer(dev_t, curves_t, t_LN_nm, W_wg_nm=None, xlim=None):
    """
    SH transfer functions of the devices of one t_LN (dev_t: DEVICES rows; curves_t: their TF_CURVES), with the SH
    wavelength twin axis. Solid: poled for the black X; dashed: poled for a red X. Legend: width and poling period.
    W_wg_nm: put the width in the title (one-width figures). xlim: zoom to this FH range [nm], widened to round FH
    ticks (1/2/5 x 10^n nm steps; the SH ticks are half of them, so both axes stay aligned). Default: 800-2000 nm.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE, tight_layout=True)
    colors = width_colors(dev_t["W_wg_nm"].unique())  # same color per width as in the Delta_k figures
    for (_, dev), curve in zip(dev_t.iterrows(), curves_t):
        ax.plot(curve["lam_FH_nm"], curve["transfer"], color=colors[dev["W_wg_nm"]], lw=2,
                ls="-" if dev["x_point"] == "black" else "--",
                label=rf"{dev['W_wg_nm']}, $\Lambda$ = {dev['period_um']:.3f} µm", rasterized=True)

    if xlim is None:
        setup_wavelength_axes(ax)
    else:
        step = _nice_fh_step(xlim[1] - xlim[0])
        lo = max(np.floor(xlim[0] / step) * step, LAM_FH_NM[0])
        hi = min(np.ceil(xlim[1] / step) * step, LAM_FH_NM[-1])
        setup_wavelength_axes(ax, (lo, hi), step)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(r"SH transfer function $\mathrm{sinc}^2(\Delta k_{QPM} L_{pol}/2)$", fontsize=LABEL_FS)
    width = "" if W_wg_nm is None else rf"$W_{{wg}}$ = {W_wg_nm} nm, "
    title = rf"$t_{{LN}}$ = {t_LN_nm} nm, {width}airclad, $L_{{pol}}$ = {L_POL_MM:g} mm"
    if W_wg_nm is not None:  # one-width figures: second line with each device's FWHM (keyed by Lambda if several)
        fwhms = [_fmt_3sig(d["fwhm_FH_nm"]) + " nm" + (rf" ($\Lambda$ = {d['period_um']:.3f} µm)" if len(dev_t) > 1 else "")
                 for _, d in dev_t.iterrows()]
        title += "\nFWHM (FH) = " + ", ".join(fwhms)
    ax.set_title(title, fontsize=TITLE_FS, pad=12)
    ax.legend(title=r"$W_{wg}$ (nm)", fontsize=LEGEND_FS, title_fontsize=LEGEND_FS,
              loc="center left", bbox_to_anchor=(1.01, 0.5))
    return fig, ax


for _fig in globals().get("TF_FIGS", {}).values():  # re-running this cell: close the previous run's figures
    plt.close(_fig)
TF_FIGS = {}
for t_LN, dev_t in DEVICES.groupby("t_LN_nm"):
    fig, ax = plot_sh_transfer(dev_t, [TF_CURVES[i] for i in dev_t.index], t_LN)
    TF_FIGS[t_LN] = fig
    if SAVE_FIGS:
        os.makedirs(OUT_DIR, exist_ok=True)
        fig.savefig(os.path.join(OUT_DIR, f"sh_transfer_TE00_SHG_tLN{t_LN}nm_Lpol{L_POL_MM:g}mm_airclad.svg"), dpi=DPI, transparent=True)
plt.show()
if SAVE_FIGS:
    print(f"saved {len(TF_FIGS)} SH transfer-function figures (L_pol = {L_POL_MM:g} mm) to {OUT_DIR}")


#%% 5. Save the tables
if SAVE_TABLES:
    os.makedirs(OUT_DIR, exist_ok=True)
    GEOMS.to_csv(os.path.join(OUT_DIR, "geometries.csv"))
    table = DK[(DK["lam_FH_nm"] % TABLE_STEP_NM == 0)].dropna(subset=["delta_k_rad_per_um"])
    table.to_csv(os.path.join(OUT_DIR, "delta_k_TE00_SHG_airclad.csv"), index=False, float_format="%.8g")
    FLAT.to_csv(os.path.join(OUT_DIR, "flat_points_TE00_SHG_airclad.csv"), index=False, float_format="%.8g")
    dev_name = f"sh_transfer_devices_Lpol{L_POL_MM:g}mm_airclad.csv"
    DEVICES.to_csv(os.path.join(OUT_DIR, dev_name), index=False, float_format="%.8g")
    print(f"saved geometries.csv, delta_k_TE00_SHG_airclad.csv ({len(table)} rows), "
          f"flat_points_TE00_SHG_airclad.csv ({len(FLAT)} rows) and {dev_name} ({len(DEVICES)} rows) to {OUT_DIR}")


#%% 6. Each requested width on its own: SH transfer function zoomed to its peak(s), saved in a subfolder per t_LN
ZOOM_MARGIN_FWHM = 2  # zoom: show this many FWHMs beyond the outermost half-max edges (the first few sidelobes)


def zoom_window(dev_w):
    """
    FH range [nm] spanning the main lobes (the peaks at their X's) of these devices, plus ZOOM_MARGIN_FWHM FWHMs on each
    side. The full 800-2000 nm range if a main lobe runs off the data. Secondary phase-matching peaks elsewhere are
    not included (they are in the section 4 figures).
    """
    if dev_w["fwhm_FH_nm"].isna().any():
        return LAM_FH_NM[0], LAM_FH_NM[-1]
    lo = (dev_w["lobe_lo_FH_nm"] - ZOOM_MARGIN_FWHM * dev_w["fwhm_FH_nm"]).min()
    hi = (dev_w["lobe_hi_FH_nm"] + ZOOM_MARGIN_FWHM * dev_w["fwhm_FH_nm"]).max()
    return max(lo, LAM_FH_NM[0]), min(hi, LAM_FH_NM[-1])


for _fig in globals().get("IND_FIGS", {}).values():  # re-running this cell: close the previous run's figures
    plt.close(_fig)
IND_FIGS = {}
IND_DIR = os.path.join(OUT_DIR, f"sh_transfer_per_width_Lpol{L_POL_MM:g}mm")  # one tLN<t>nm subfolder per t_LN
if not (SAVE_FIGS or SHOW_INDIVIDUAL_FIGS):
    print("section 6: SAVE_FIGS and SHOW_INDIVIDUAL_FIGS are both False, so no per-width figures were made")
else:
    for (t_LN, W), dev_w in DEVICES.groupby(["t_LN_nm", "W_wg_nm"]):
        fig, ax = plot_sh_transfer(dev_w, [TF_CURVES[i] for i in dev_w.index], t_LN, W_wg_nm=W, xlim=zoom_window(dev_w))
        if SAVE_FIGS:
            sub_dir = os.path.join(IND_DIR, f"tLN{t_LN}nm")
            os.makedirs(sub_dir, exist_ok=True)
            fig.savefig(os.path.join(sub_dir, f"sh_transfer_TE00_SHG_tLN{t_LN}nm_W{W}nm_Lpol{L_POL_MM:g}mm_airclad.svg"),
                        dpi=DPI, transparent=True)
        if SHOW_INDIVIDUAL_FIGS:
            IND_FIGS[(t_LN, W)] = fig
        else:
            plt.close(fig)
    if SHOW_INDIVIDUAL_FIGS:
        plt.show()
    if SAVE_FIGS:
        n_w = DEVICES.groupby(["t_LN_nm", "W_wg_nm"]).ngroups
        print(f"saved {n_w} per-width SH transfer-function figures to {IND_DIR}{os.sep}tLN<t_LN>nm")
