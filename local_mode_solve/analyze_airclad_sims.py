"""
TE00 -> TE00 SHG phase mismatch Delta_k(lambda) of the air-clad TFLN ridge sweep (MPBX), its flat points, and the SH
transfer functions sinc^2(Delta_k_QPM L_pol / 2) of devices poled at those flat points (sections 1-6); then the same
for sum-frequency generation with a fixed lambda_2 and a design lambda_1 (sections 7-10); then SFG with lambda_1 and
lambda_2 both free: Delta_k(lambda_1, lambda_2) maps, their 2D flat points, and transfer functions there (sections 11-12).

Sweep: t_LN = 200-700 nm (100 nm steps), fully etched (etch depth = t_LN), W_wg = 300-2000 nm (100 nm steps),
70 deg sidewall (from horizontal), no cladding (air). Each geometry was solved at lambda = 400-2000 nm in 20 nm steps.

Run it cell by cell (#%%) in VS Code / Spyder, or top to bottom: `python analyze_airclad_sims.py`.

Units: lengths in nm unless a name says _um; wavenumbers and Delta_k in rad/um; poling period in um.
Convention (same as qpm_tools.py): Delta_k = k_SH - 2 k_FH, first-order QPM poling period Lambda = 2 pi / Delta_k.
"""
#%% Imports and constants
import getpass
import glob
import os
import platform
import re

import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from mpl_toolkits.axes_grid1 import make_axes_locatable
import pandas as pd
from scipy.interpolate import CubicHermiteSpline, CubicSpline
from scipy.ndimage import binary_dilation, binary_erosion, label

SAVE_FIGS = True    # True: write each figure as .svg into OUT_DIR
SAVE_TABLES = False  # True: write the geometry, Delta_k, flat-point and SH-transfer device tables as .csv into OUT_DIR

LABEL_FS = 14
TITLE_FS = 14
LEGEND_FS = 12
TICK_FS = 12
FIGSIZE = (13.33, 7.5)  # default PowerPoint slide [in]
DPI = 300
plt.rcParams["figure.max_open_warning"] = 0  # one open figure per t_LN per plot set (24+) is deliberate; re-runs close them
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
SHOW_INDIVIDUAL_FIGS = False  # sections 6, 10-12: also display the per-geometry figures (else only saved, with SAVE_FIGS)

# Sum-frequency generation (sections 7-10): TE00(lambda_1) + TE00(lambda_2) -> TE00(lambda_3),
# omega_3 = omega_1 + omega_2 (1/lambda_3 = 1/lambda_1 + 1/lambda_2), Delta_k = k_3 - k_2 - k_1
LAMBDA_2_SFG = 1270          # fixed input wavelength lambda_2 [nm] (in the SFG plot titles)
LAMBDA_1_SFG = (1020, 1100)  # swept input wavelength lambda_1 range [nm] (x-axis of every SFG plot)
LAMBDA_1_QPM_SFG = 1060      # lambda_1 [nm] each SFG device is poled for (Delta_k_QPM = 0; black X); inside LAMBDA_1_SFG
# Widths [nm] to plot SFG transfer functions for, per t_LN [nm] (geometries with TE00 cut off are skipped)
SFG_TF_WIDTHS = {
    200: range(300, 2000 + 1, 100),
    300: range(300, 2000 + 1, 100),
    400: range(300, 2000 + 1, 100),
    500: range(300, 2000 + 1, 100),
    600: range(300, 2000 + 1, 100),
    700: range(300, 2000 + 1, 100),
}

# 2D SFG (sections 11-12): lambda_1 and lambda_2 both free over the solved 400-2000 nm, all three waves TE00
SFG2D_STEP_NM = 2            # grid step of the Delta_k(lambda_1, lambda_2) maps [nm]
SFG2D_EDGE_MARGIN_NM = 10    # 2D flat points must be this far from every edge (400 / 2000 nm, lambda_3 = 400 nm, cutoff)
SFG2D_TE_FRAC_MIN = 0.9      # ... and not on a TE/TM anticrossing: te_frac >= this at all three waves
SFG2D_NG_GAP_MAX = 0.02      # ... and no under-resolved feature: |chord n_g - solver n_g| <= this in each wave's interval

# Check the SFG constants now, before the SHG sections run (every geometry of this sweep was solved at 400-2000 nm)
LAM_SOLVED_NM = (400, 2000)
if not LAMBDA_1_SFG[0] < LAMBDA_1_SFG[1]:
    raise ValueError(f"LAMBDA_1_SFG = {LAMBDA_1_SFG} nm: need (low, high) with low < high")
if not LAMBDA_1_SFG[0] <= LAMBDA_1_QPM_SFG <= LAMBDA_1_SFG[1]:
    raise ValueError(f"LAMBDA_1_QPM_SFG = {LAMBDA_1_QPM_SFG} nm is outside LAMBDA_1_SFG = {LAMBDA_1_SFG} nm")
for _name, _lam in (("LAMBDA_2_SFG", LAMBDA_2_SFG), ("LAMBDA_1_QPM_SFG", LAMBDA_1_QPM_SFG),
                    ("lambda_3 at LAMBDA_1_QPM_SFG", 1 / (1 / LAMBDA_1_QPM_SFG + 1 / LAMBDA_2_SFG))):
    if not LAM_SOLVED_NM[0] <= _lam <= LAM_SOLVED_NM[1]:
        raise ValueError(f"{_name} = {_lam:.1f} nm is outside the solved {LAM_SOLVED_NM[0]}-{LAM_SOLVED_NM[1]} nm range")
_n_steps = (LAM_SOLVED_NM[1] - LAM_SOLVED_NM[0]) / SFG2D_STEP_NM if SFG2D_STEP_NM > 0 else np.nan
if not (np.isfinite(_n_steps) and abs(_n_steps - round(_n_steps)) < 1e-9):
    raise ValueError(f"SFG2D_STEP_NM = {SFG2D_STEP_NM} nm must be positive and divide the solved "
                     f"{LAM_SOLVED_NM[1] - LAM_SOLVED_NM[0]} nm range (e.g. 1, 2, 4, 5)")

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


def te00_interpolants(te00):
    """
    Interpolants of one TE00 track (load_tracks) between its solved wavelengths [nm]: (lam_solved, n_eff, n_g, te_frac).
    n_eff: cubic Hermite spline through every solved n_eff that also matches the solver's slope there,
    dn_eff/dlambda = (n_eff - n_g) / lambda (n_g includes material dispersion); n_g: cubic spline; te_frac: linear.
    """
    lam_s = te00["lam_nm"].to_numpy(float)
    n_s, ng_s = te00["neff"].to_numpy(), te00["ng"].to_numpy()
    neff = CubicHermiteSpline(lam_s, n_s, (n_s - ng_s) / lam_s)  # slope per nm, consistent with lam_s in nm
    ng = CubicSpline(lam_s, ng_s)
    te_frac = lambda lam: np.interp(lam, lam_s, te00["te_frac"].to_numpy())
    return lam_s, neff, ng, te_frac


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
    lam_s, neff, ng, te_frac_lin = te00_interpolants(te00)
    lam_FH = np.asarray(lam_FH_nm, dtype=float)
    lam_SH = lam_FH / 2
    ok = _within_solved(lam_FH, lam_s) & _within_solved(lam_SH, lam_s)
    on_branch = lambda spline, lam: np.where(ok, spline(lam), np.nan)

    n_FH, n_SH = on_branch(neff, lam_FH), on_branch(neff, lam_SH)
    k_FH = 2 * np.pi * n_FH / (lam_FH / 1000)  # [rad/um]
    k_SH = 2 * np.pi * n_SH / (lam_SH / 1000)
    delta_k = k_SH - 2 * k_FH

    ng_FH, ng_SH = on_branch(ng, lam_FH), on_branch(ng, lam_SH)
    slope = -2 * np.pi * (ng_SH - ng_FH) / (lam_SH / 1000) ** 2 / 1000  # [rad/um per nm]

    te_frac = lambda lam: on_branch(te_frac_lin, lam)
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


def plot_delta_k(dk_t, flat_t, t_LN_nm, x_col="lam_FH_nm", setup_axes=None, title=None):
    """
    Delta_k(lambda_FH) for every W_wg of one t_LN, with SH wavelength (top) and poling period (right) axes.
    Flat points (flat_t, from flat_points) are marked with an X: red for every one, black for each curve's best.
    For other processes (SFG): x_col = the x-axis column of dk_t / flat_t, setup_axes(ax) = its wavelength axes
    (default setup_wavelength_axes), title = the figure title. Widths with no valid Delta_k (cut off) are left out.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE, tight_layout=True)
    for W, color in width_colors(np.sort(dk_t["W_wg_nm"].unique())).items():
        d = dk_t[dk_t["W_wg_nm"] == W]
        if d["delta_k_rad_per_um"].isna().all():
            continue
        ax.plot(d[x_col], d["delta_k_rad_per_um"], color=color, lw=2, label=f"{W}", rasterized=True)

    # No label, so the markers stay out of the legend; clip_on=False keeps an X at the 2000 nm edge whole
    # (skip empty sets: an empty unclipped line has a (0, 0) bbox that tight_layout would make room for)
    for best, color in ((False, "red"), (True, "black")):
        f = flat_t[flat_t["best"] == best]
        if f.empty:
            continue
        ax.plot(f[x_col], f["delta_k_rad_per_um"], ls="none", marker="x", ms=8, mew=2, color=color,
                zorder=3, clip_on=False, rasterized=True)

    (setup_wavelength_axes if setup_axes is None else setup_axes)(ax)
    ax.set_ylabel(r"$\Delta k(\lambda)$ (rad/µm)", fontsize=LABEL_FS)
    title = rf"$t_{{LN}}$ = {t_LN_nm} nm, airclad" if title is None else title
    ax.set_title(title, fontsize=TITLE_FS, pad=12)  # pad: clear the top axis label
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


def qpm_transfer(dk_fun, lam_c, dk_c, rate_x_c, lam0, dk0, L_um):
    """
    First-order QPM transfer function of one device vs. a wavelength lambda (FH for SHG, lambda_1 for SFG):
        Delta_k_QPM(lambda) = Delta_k(lambda) - dk0,   T(lambda) = sinc^2(Delta_k_QPM L / 2),   sinc(x) = sin(x) / x
    with dk0 = Delta_k(lam0), so T(lam0) = 1 (poling period 2 pi / dk0). Evaluated on the coarse grid lam_c plus a fine
    grid (_fine_grid) over every stretch where T can be non-negligible.
    dk_fun(lam) -> Delta_k [rad/um] at any wavelengths; dk_c: Delta_k on lam_c; rate_x_c: |d(Delta_k L/2)/dlambda| on
    lam_c [rad/nm] (sets the fine step). Returns (lam, dk_qpm, transfer, info); info: lobe_lo_nm, lobe_hi_nm (half-max
    edges of the main lobe at lam0), fwhm_nm, fine_step_nm (grid step at lam0), samples_per_fwhm, n_lobes_above_half.
    """
    x_c = (dk_c - dk0) * L_um / 2
    fine = _fine_grid(lam_c, x_c, rate_x_c)
    lam = np.union1d(np.union1d(lam_c, fine[(fine >= lam_c[0]) & (fine <= lam_c[-1])]), [lam0])

    dk_qpm = dk_fun(lam) - dk0
    transfer = np.sinc(dk_qpm * L_um / 2 / np.pi) ** 2  # np.sinc(x) = sin(pi x) / (pi x)

    i0 = int(np.searchsorted(lam, lam0))
    lobe_lo, lobe_hi = _half_max_edges(lam, transfer, i0)
    fwhm = lobe_hi - lobe_lo  # NaN if the main lobe runs off the data
    step0 = np.diff(lam[max(i0 - 1, 0):i0 + 2]).max()  # grid step at lam0
    for w in range(2, 6):  # lam0 numerically on top of grid points: look a little further for the real step
        if step0 > 1e-6:
            break
        d = np.diff(lam[max(i0 - w, 0):i0 + w + 1])
        step0 = d[d > 1e-6].max() if (d > 1e-6).any() else step0
    above = np.r_[False, transfer > 0.5, False]
    n_lobes = int(np.sum(above[1:] & ~above[:-1]))  # separate stretches above half max
    info = {"lobe_lo_nm": lobe_lo, "lobe_hi_nm": lobe_hi, "fwhm_nm": fwhm, "fine_step_nm": step0,
            "samples_per_fwhm": fwhm / step0, "n_lobes_above_half": n_lobes}
    return lam, dk_qpm, transfer, info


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
    rate_x = np.abs(dk_geom["dDk_dlamSH_rad_per_um_per_nm"].to_numpy()) / 2 * L_um / 2  # |dx/dlambda_FH| [rad/nm]
    lam, dk_qpm, transfer, q = qpm_transfer(lambda lam: delta_k_TE00(te00, lam)["delta_k_rad_per_um"].to_numpy(),
                                            dk_geom["lam_FH_nm"].to_numpy(), dk_geom["delta_k_rad_per_um"].to_numpy(),
                                            rate_x, lam0, dk0, L_um)
    curve = pd.DataFrame({"lam_FH_nm": lam, "lam_SH_nm": lam / 2, "dk_qpm_rad_per_um": dk_qpm, "transfer": transfer})
    info = {"lam0_FH_nm": lam0, "lam0_SH_nm": lam0 / 2, "delta_k0_rad_per_um": dk0, "period_um": flat_pt["period_um"],
            "fwhm_FH_nm": q["fwhm_nm"], "fwhm_SH_nm": q["fwhm_nm"] / 2, "lobe_lo_FH_nm": q["lobe_lo_nm"],
            "lobe_hi_FH_nm": q["lobe_hi_nm"], "fine_step_nm": q["fine_step_nm"], "samples_per_fwhm": q["samples_per_fwhm"],
            "n_lobes_above_half": q["n_lobes_above_half"]}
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
DEV_SETTINGS = (L_POL_MM, STITCH_SEAMS)  # what DEVICES / TF_CURVES were computed with (checked in section 6)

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


def plot_transfer(dev_t, curves_t, x_col, setup_axes, bounds, ylabel, title, fwhm_col=None, fwhm_label="", xlim=None):
    """
    QPM transfer functions of some devices (dev_t: device-table rows, with W_wg_nm, x_point, period_um; curves_t: their
    curves, with x_col and transfer). Solid: poled for a black X; dashed: poled for a red X. Legend: width and poling
    period. setup_axes(ax[, xlim, step]): the wavelength axes; bounds: the full x range [nm]. xlim: zoom to this range,
    widened to round ticks (1/2/5 x 10^n nm steps) inside bounds. fwhm_col: add a second title line with each device's
    FWHM (keyed by Lambda if several), labelled 'FWHM (fwhm_label)'.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE, tight_layout=True)
    colors = width_colors(dev_t["W_wg_nm"].unique())  # same color per width as in the Delta_k figures
    for (_, dev), curve in zip(dev_t.iterrows(), curves_t):
        ax.plot(curve[x_col], curve["transfer"], color=colors[dev["W_wg_nm"]], lw=2,
                ls="-" if dev["x_point"] == "black" else "--",
                label=rf"{dev['W_wg_nm']}, $\Lambda$ = {dev['period_um']:.3f} µm", rasterized=True)

    if xlim is None:
        setup_axes(ax)
    else:
        step = _nice_fh_step(xlim[1] - xlim[0])
        lo = max(np.floor(xlim[0] / step) * step, bounds[0])
        hi = min(np.ceil(xlim[1] / step) * step, bounds[1])
        setup_axes(ax, (lo, hi), step)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(ylabel, fontsize=LABEL_FS)
    if fwhm_col is not None:
        fwhms = [_fmt_3sig(d[fwhm_col]) + (" nm" if np.isfinite(d[fwhm_col]) else "")
                 + (rf" ($\Lambda$ = {d['period_um']:.3f} µm)" if len(dev_t) > 1 else "") for _, d in dev_t.iterrows()]
        title += f"\nFWHM ({fwhm_label}) = " + ", ".join(fwhms)
    ax.set_title(title, fontsize=TITLE_FS, pad=12)
    ax.legend(title=r"$W_{wg}$ (nm)", fontsize=LEGEND_FS, title_fontsize=LEGEND_FS,
              loc="center left", bbox_to_anchor=(1.01, 0.5))
    return fig, ax


def plot_sh_transfer(dev_t, curves_t, t_LN_nm, W_wg_nm=None, xlim=None):
    """
    SH transfer functions of the devices of one t_LN (dev_t: DEVICES rows; curves_t: their TF_CURVES), with the SH
    wavelength twin axis. Solid: poled for the black X; dashed: poled for a red X. Legend: width and poling period.
    W_wg_nm: put the width in the title, plus a line with the FWHM(s) (one-width figures). xlim: zoom to this FH range
    [nm], widened to round FH ticks (the SH ticks are half of them, so both axes stay aligned). Default: 800-2000 nm.
    """
    width = "" if W_wg_nm is None else rf"$W_{{wg}}$ = {W_wg_nm} nm, "
    return plot_transfer(dev_t, curves_t, "lam_FH_nm", setup_wavelength_axes, (LAM_FH_NM[0], LAM_FH_NM[-1]),
                         r"SH transfer function $\mathrm{sinc}^2(\Delta k_{QPM} L_{pol}/2)$",
                         rf"$t_{{LN}}$ = {t_LN_nm} nm, {width}airclad, $L_{{pol}}$ = {L_POL_MM:g} mm",
                         fwhm_col=None if W_wg_nm is None else "fwhm_FH_nm", fwhm_label="FH", xlim=xlim)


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


def zoom_window(dev_w, suffix="FH", bounds=None):
    """
    Range [nm] spanning the main lobes (the peaks at their X's) of these devices, plus ZOOM_MARGIN_FWHM FWHMs on each
    side, inside bounds (default: the full 800-2000 nm FH range). If a lobe runs off the data on one side (e.g. its X
    is at the range edge), its width is estimated from the other side; if on both sides, the full bounds are returned.
    Secondary phase-matching peaks elsewhere are not included (they are in the combined figures).
    suffix: the device-table column suffix of the x-axis wavelength (FH for SHG, lam1 for SFG).
    """
    bounds = (LAM_FH_NM[0], LAM_FH_NM[-1]) if bounds is None else bounds
    lo_e, hi_e = dev_w[f"lobe_lo_{suffix}_nm"], dev_w[f"lobe_hi_{suffix}_nm"]
    if (lo_e.isna() & hi_e.isna()).any():
        return bounds
    lam0 = dev_w[f"lam0_{suffix}_nm"]
    fwhm = dev_w[f"fwhm_{suffix}_nm"].fillna(2 * np.fmax(lam0 - lo_e, hi_e - lam0))  # one-sided estimate
    lo = (lo_e.fillna(bounds[0]) - ZOOM_MARGIN_FWHM * fwhm).min()
    hi = (hi_e.fillna(bounds[1]) + ZOOM_MARGIN_FWHM * fwhm).max()
    return max(lo, bounds[0]), min(hi, bounds[1])


if DEV_SETTINGS != (L_POL_MM, STITCH_SEAMS):
    raise RuntimeError("L_POL_MM or STITCH_SEAMS changed since section 4 computed the devices: re-run section 4 first")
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


#%% 7. SFG: Delta_k(lambda_1) = k_3 - k_2 - k_1 (TE00 + TE00 -> TE00) for every geometry, lambda_2 fixed
SFG_STEP_NM = 0.1  # lambda_1 grid step [nm]
if LAMBDA_1_SFG[1] - LAMBDA_1_SFG[0] < 2 * SFG_STEP_NM:
    raise ValueError(f"LAMBDA_1_SFG = {LAMBDA_1_SFG} nm: the range must be at least {2 * SFG_STEP_NM:g} nm wide")
LAM1_SFG_NM = np.linspace(LAMBDA_1_SFG[0], LAMBDA_1_SFG[1],
                          int(round((LAMBDA_1_SFG[1] - LAMBDA_1_SFG[0]) / SFG_STEP_NM)) + 1)


def lam3_sfg(lam1_nm, lam2_nm=None):
    """SFG output wavelength lambda_3 = 1 / (1/lambda_1 + 1/lambda_2) [nm]; lambda_2 defaults to LAMBDA_2_SFG."""
    lam2 = LAMBDA_2_SFG if lam2_nm is None else lam2_nm
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1 / (1 / np.asarray(lam1_nm, dtype=float) + 1 / lam2)


def lam1_sfg(lam3_nm, lam2_nm=None):
    """Inverse of lam3_sfg: lambda_1 = 1 / (1/lambda_3 - 1/lambda_2) [nm]; lambda_2 defaults to LAMBDA_2_SFG."""
    lam2 = LAMBDA_2_SFG if lam2_nm is None else lam2_nm
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1 / (1 / np.asarray(lam3_nm, dtype=float) - 1 / lam2)


def _sfg_settings():
    """The constants sections 7-10 depend on: sections 8-10 refuse to run on data computed with different ones."""
    return LAMBDA_2_SFG, tuple(LAMBDA_1_SFG), LAMBDA_1_QPM_SFG, SFG_STEP_NM, STITCH_SEAMS


def _check_sfg_settings(computed, now, rerun):
    """Raise if a cell would mix results computed with other SFG constants (cells re-run out of order)."""
    if computed != now:
        raise RuntimeError(f"SFG constants changed since the SFG data were computed: re-run {rerun} first")


def delta_k_SFG(te00, lam1_nm, lam2_nm):
    """
    TE00(lambda_1) + TE00(lambda_2) -> TE00(lambda_3) sum-frequency generation, 1/lambda_3 = 1/lambda_1 + 1/lambda_2:
        Delta_k = k_3 - k_2 - k_1 = 2 pi (n_3 / lambda_3 - n_2 / lambda_2 - n_1 / lambda_1)   [rad/um]
    on the lambda_1 grid lam1_nm, for a fixed lambda_2 = lam2_nm, with the same n_eff interpolation as delta_k_TE00.
    Slope (lambda_2 fixed, dlambda_3/dlambda_1 = (lambda_3/lambda_1)^2):
        dDelta_k/dlambda_1 = 2 pi (n_g1 - n_g3) / lambda_1^2   [rad/um per nm of lambda_1]
    zero where the lambda_1 and lambda_3 group velocities match. Here n_g = n_eff - lambda dn_eff/dlambda of the
    interpolated n_eff (equal to the solver's n_g at solved wavelengths), so the slope is the exact derivative of this
    Delta_k, also next to TE/TM anticrossings, where a separately interpolated solver n_g can miss under-resolved
    features (SFG uses the slope only for the transfer-function grid, not for flat points).
    NaN where any of the three wavelengths is outside the solved TE00 branch (e.g. TE00 cut off at lambda_2).
    With lambda_1 = lambda_2 its Delta_k reduces to delta_k_TE00 (SHG).
    """
    sfg = sfg_arrays(te00_interpolants(te00), lam1_nm, float(lam2_nm))
    sfg.pop("dDk_dlam2_rad_per_um_per_nm")
    return pd.DataFrame(sfg)


def sfg_arrays(interps, lam1_nm, lam2_nm):
    """
    The quantities of delta_k_SFG as a dict of arrays, for lambda_1 and lambda_2 of any broadcastable shapes (e.g. a 2D
    (lambda_1, lambda_2) grid). interps: te00_interpolants(te00). Also has the slope at fixed lambda_1,
        dDelta_k/dlambda_2 = 2 pi (n_g2 - n_g3) / lambda_2^2   [rad/um per nm of lambda_2]   (dDk_dlam2_rad_per_um_per_nm)
    """
    lam_s, neff, _, te_frac_lin = interps
    lam1, lam2 = (np.array(a) for a in np.broadcast_arrays(np.asarray(lam1_nm, dtype=float),
                                                           np.asarray(lam2_nm, dtype=float)))
    with np.errstate(divide="ignore", invalid="ignore"):
        lam3 = 1 / (1 / lam1 + 1 / lam2)
    ok = _within_solved(lam1, lam_s) & _within_solved(lam2, lam_s) & _within_solved(lam3, lam_s)
    on_branch = lambda spline, lam: np.where(ok, spline(lam), np.nan)

    n1, n2, n3 = on_branch(neff, lam1), on_branch(neff, lam2), on_branch(neff, lam3)
    k = lambda n, lam: 2 * np.pi * n / (lam / 1000)  # [rad/um]
    delta_k = k(n3, lam3) - k(n2, lam2) - k(n1, lam1)

    dneff = neff.derivative()
    group_index = lambda lam: neff(lam) - lam * dneff(lam)  # of the interpolated n_eff
    ng1, ng2, ng3 = on_branch(group_index, lam1), on_branch(group_index, lam2), on_branch(group_index, lam3)
    slope1 = 2 * np.pi * (ng1 - ng3) / (lam1 / 1000) ** 2 / 1000  # [rad/um per nm]
    slope2 = 2 * np.pi * (ng2 - ng3) / (lam2 / 1000) ** 2 / 1000
    with np.errstate(divide="ignore", invalid="ignore"):
        period_um = 2 * np.pi / delta_k
    return {"lam1_nm": lam1, "lam2_nm": lam2, "lam3_nm": lam3, "neff_1": n1, "neff_2": n2, "neff_3": n3,
            "ng_1": ng1, "ng_2": ng2, "ng_3": ng3, "te_frac_1": on_branch(te_frac_lin, lam1),
            "te_frac_2": on_branch(te_frac_lin, lam2), "te_frac_3": on_branch(te_frac_lin, lam3),
            "delta_k_rad_per_um": delta_k, "period_um": period_um, "dDk_dlam1_rad_per_um_per_nm": slope1,
            "dDk_dlam2_rad_per_um_per_nm": slope2}


# One row per (t_LN, W_wg, lambda_1); NaN rows (TE00 cut off at lambda_1, 2 or 3) are kept so plotted lines break
DK_SFG = pd.concat([delta_k_SFG(load_tracks(t, W, "TE00"), LAM1_SFG_NM, LAMBDA_2_SFG).assign(t_LN_nm=t, W_wg_nm=W)
                    for t, W in GEOMS.index], ignore_index=True)
DK_SFG = DK_SFG[["t_LN_nm", "W_wg_nm"] + [c for c in DK_SFG.columns if c not in ("t_LN_nm", "W_wg_nm")]]
# The design point of every geometry: lambda_1 = LAMBDA_1_QPM_SFG, where its SFG devices are poled (black X)
SFG_DESIGN = pd.concat([delta_k_SFG(load_tracks(t, W, "TE00"), [LAMBDA_1_QPM_SFG], LAMBDA_2_SFG)
                        .assign(t_LN_nm=t, W_wg_nm=W, best=True) for t, W in GEOMS.index], ignore_index=True)

valid_sfg = DK_SFG.dropna(subset=["delta_k_rad_per_um"])
no_sfg = sorted(set(GEOMS.index) - set(zip(valid_sfg["t_LN_nm"], valid_sfg["W_wg_nm"])))
print(f"SFG: lambda_2 = {LAMBDA_2_SFG:g} nm, lambda_1 = {LAMBDA_1_SFG[0]:g}-{LAMBDA_1_SFG[1]:g} nm -> lambda_3 = "
      f"{lam3_sfg(LAMBDA_1_SFG[0]):.1f}-{lam3_sfg(LAMBDA_1_SFG[1]):.1f} nm; QPM design lambda_1 = {LAMBDA_1_QPM_SFG:g} nm "
      f"(lambda_3 = {lam3_sfg(LAMBDA_1_QPM_SFG):.1f} nm)")
print(f"{len(GEOMS) - len(no_sfg)} geometries with a guided TE00 at all three wavelengths (for at least part of the "
      f"lambda_1 range); none for {no_sfg}")
if len(valid_sfg):
    if (valid_sfg["delta_k_rad_per_um"] <= 0).any():
        print("WARNING: SFG Delta_k <= 0 somewhere: the poling-period axis is undefined there")
    print(f"SFG Delta_k range: {valid_sfg['delta_k_rad_per_um'].min():.3f} - {valid_sfg['delta_k_rad_per_um'].max():.3f}"
          f" rad/um (Lambda = {valid_sfg['period_um'].min():.3f} - {valid_sfg['period_um'].max():.3f} um)")
    print(f"\nSFG poling period at lambda_1 = {LAMBDA_1_QPM_SFG:g} nm [um] (NaN: TE00 cut off):")
    print(SFG_DESIGN.pivot(index="t_LN_nm", columns="W_wg_nm", values="period_um").round(3).to_string())
SFG_SETTINGS = _sfg_settings()  # the constants DK_SFG / SFG_DESIGN were computed with


#%% 8. Plot SFG Delta_k vs. lambda_1: one figure per t_LN, one curve per W_wg
def setup_sfg_axes(ax, xlim=None, step=None, lam2=None, xlabel=None):
    """
    lambda_1 x-axis (default: LAMBDA_1_SFG, round ticks of 1/2/5 x 10^n nm) with the SFG output wavelength lambda_3 twin
    axis on top. lambda_3 is not proportional to lambda_1, so its ticks are placed exactly above the lambda_1 ticks and
    labelled with their lambda_3 values (decimals to resolve the step); the major grid; and the reference lines.
    lam2: the fixed partner wavelength [nm] (default LAMBDA_2_SFG); xlabel: x-axis label (default lambda_1).
    """
    lo, hi = LAMBDA_1_SFG if xlim is None else xlim
    step = _nice_fh_step(hi - lo) if step is None else step
    for lam in FH_REF_LINES_NM:
        ax.axvline(lam, color="k", ls="--", lw=1, alpha=0.5)
    ax.set_xlim(lo, hi)
    ticks = step * np.arange(np.ceil(lo / step - 1e-9), np.floor(hi / step + 1e-9) + 1)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{round(v, 6):.10g}"))
    ax.set_xlabel(r"$\lambda_1$ wavelength (nm)" if xlabel is None else xlabel, fontsize=LABEL_FS)
    ax.tick_params(labelsize=TICK_FS)
    ax.grid(True, which="major", axis="both", color="k", alpha=0.5)

    lam2 = float(LAMBDA_2_SFG if lam2 is None else lam2)  # fixed now, so an open figure keeps its lambda_3 axis
    ax_3 = ax.secondary_xaxis("top", functions=(lambda x: lam3_sfg(x, lam2), lambda x: lam1_sfg(x, lam2)))
    step_3 = step * (lam3_sfg((lo + hi) / 2, lam2) / ((lo + hi) / 2)) ** 2  # ~ lambda_3 spacing of the ticks
    decimals = max(1, int(np.ceil(-np.log10(step_3))) + 1)
    ax_3.set_xticks(lam3_sfg(ticks, lam2))
    ax_3.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.{decimals}f}"))
    ax_3.set_xlabel(r"SFG wavelength $\lambda_3$ (nm)", fontsize=LABEL_FS)
    ax_3.tick_params(labelsize=TICK_FS)
    return ax_3


def sfg_title(t_LN_nm, W_wg_nm=None, transfer=False):
    """SFG figure title: geometry, lambda_2 and the QPM design lambda_1 (+ L_pol for transfer functions)."""
    width = "" if W_wg_nm is None else rf"$W_{{wg}}$ = {W_wg_nm} nm, "
    base = rf"$t_{{LN}}$ = {t_LN_nm} nm, {width}airclad, SFG: $\lambda_2$ = {LAMBDA_2_SFG:g} nm"
    if transfer:
        return base + rf", QPM at $\lambda_1$ = {LAMBDA_1_QPM_SFG:g} nm, $L_{{pol}}$ = {L_POL_MM:g} mm"
    return base + rf", black X: QPM design $\lambda_1$ = {LAMBDA_1_QPM_SFG:g} nm"


_check_sfg_settings(SFG_SETTINGS, _sfg_settings(), "section 7")
for _fig in globals().get("SFG_FIGS", {}).values():  # re-running this cell: close the previous run's figures
    plt.close(_fig)
SFG_FIGS = {}
for t_LN, dk_t in DK_SFG.groupby("t_LN_nm"):
    if dk_t["delta_k_rad_per_um"].isna().all():
        continue
    design_t = SFG_DESIGN[(SFG_DESIGN["t_LN_nm"] == t_LN)].dropna(subset=["delta_k_rad_per_um"])
    fig, ax = plot_delta_k(dk_t, design_t, t_LN, x_col="lam1_nm", setup_axes=setup_sfg_axes, title=sfg_title(t_LN))
    SFG_FIGS[t_LN] = fig
    if SAVE_FIGS:
        os.makedirs(OUT_DIR, exist_ok=True)
        fig.savefig(os.path.join(OUT_DIR, f"delta_k_TE00_SFG_lam2-{LAMBDA_2_SFG:g}nm_tLN{t_LN}nm_airclad.svg"),
                    dpi=DPI, transparent=True)
plt.show()
if SAVE_FIGS:
    print(f"saved {len(SFG_FIGS)} SFG Delta_k figures to {OUT_DIR}")


#%% 9. SFG transfer function sinc^2(Delta_k_QPM L_pol / 2) of devices poled at lambda_1 = LAMBDA_1_QPM_SFG
def sfg_transfer(te00, dk_geom, design_pt, L_um):
    """
    SFG transfer function of one device vs. lambda_1 (lambda_2 fixed), poled to phase-match the design point design_pt
    (an SFG_DESIGN row): Delta_k_QPM(lambda_1) = Delta_k(lambda_1) - Delta_k(LAMBDA_1_QPM_SFG), T = sinc^2(Delta_k_QPM L/2)
    (qpm_transfer). te_frac_min_design: lowest TE00 polarization purity of the three waves at the design point; below
    ~0.9 a wave sits on a TE/TM anticrossing (hybrid mode, under-resolved by the 20 nm solver grid): the curve shape is
    then uncertain and sinc^2 is optimistic (it ignores the reduced mode overlap).
    te00: the geometry's TE00 track; dk_geom: its DK_SFG rows. Returns (curve, info) like sh_transfer, in lambda_1.
    """
    lam0, dk0 = design_pt["lam1_nm"], design_pt["delta_k_rad_per_um"]
    lam_c, dk_c = dk_geom["lam1_nm"].to_numpy(), dk_geom["delta_k_rad_per_um"].to_numpy()
    rate_x = np.abs(dk_geom["dDk_dlam1_rad_per_um_per_nm"].to_numpy()) * L_um / 2  # exact |dx/dlambda_1| [rad/nm]
    lam, dk_qpm, transfer, q = qpm_transfer(
        lambda lam: delta_k_SFG(te00, lam, LAMBDA_2_SFG)["delta_k_rad_per_um"].to_numpy(),
        lam_c, dk_c, rate_x, lam0, dk0, L_um)
    curve = pd.DataFrame({"lam1_nm": lam, "lam3_nm": lam3_sfg(lam), "dk_qpm_rad_per_um": dk_qpm, "transfer": transfer})
    info = {"lam0_lam1_nm": lam0, "lam0_lam3_nm": float(lam3_sfg(lam0)), "delta_k0_rad_per_um": dk0,
            "period_um": design_pt["period_um"], "fwhm_lam1_nm": q["fwhm_nm"],
            "fwhm_lam3_nm": float(lam3_sfg(q["lobe_hi_nm"]) - lam3_sfg(q["lobe_lo_nm"])),
            "lobe_lo_lam1_nm": q["lobe_lo_nm"], "lobe_hi_lam1_nm": q["lobe_hi_nm"], "fine_step_nm": q["fine_step_nm"],
            "samples_per_fwhm": q["samples_per_fwhm"], "n_lobes_above_half": q["n_lobes_above_half"],
            "te_frac_min_design": float(min(design_pt["te_frac_1"], design_pt["te_frac_2"], design_pt["te_frac_3"]))}
    return curve, info


# One device per (t_LN, W_wg) in SFG_TF_WIDTHS with a guided TE00 at the design point; SFG_CURVES[i] <-> SFG_DEVICES row i
_check_sfg_settings(SFG_SETTINGS, _sfg_settings(), "section 7")
sfg_rows, SFG_CURVES, sfg_skipped = [], [], []
for t_LN, widths in SFG_TF_WIDTHS.items():
    for W in widths:
        if (t_LN, W) not in GEOMS.index:
            raise KeyError(f"SFG_TF_WIDTHS: no simulated geometry t_LN = {t_LN} nm, W_wg = {W} nm")
        design = SFG_DESIGN[(SFG_DESIGN["t_LN_nm"] == t_LN) & (SFG_DESIGN["W_wg_nm"] == W)].iloc[0]
        if not np.isfinite(design["delta_k_rad_per_um"]):
            sfg_skipped.append((t_LN, W))
            continue
        dk_geom = DK_SFG[(DK_SFG["t_LN_nm"] == t_LN) & (DK_SFG["W_wg_nm"] == W)]
        curve, info = sfg_transfer(load_tracks(t_LN, W, "TE00"), dk_geom, design, L_POL_UM)
        sfg_rows.append({"t_LN_nm": t_LN, "W_wg_nm": W, "x_point": "black", **info})
        SFG_CURVES.append(curve)
if not sfg_rows:
    raise ValueError("SFG_TF_WIDTHS selects no geometry with a guided TE00 at the SFG wavelengths: nothing to plot")
SFG_DEVICES = pd.DataFrame(sfg_rows)
SFG_DEV_SETTINGS = (SFG_SETTINGS, L_POL_MM)  # what SFG_DEVICES / SFG_CURVES were computed with

print(f"SFG, L_pol = {L_POL_MM:g} mm: {len(SFG_DEVICES)} devices poled for lambda_1 = {LAMBDA_1_QPM_SFG:g} nm"
      + (f"; skipped (TE00 cut off): {sfg_skipped}" if sfg_skipped else ""))
print(SFG_DEVICES[["t_LN_nm", "W_wg_nm", "period_um", "fwhm_lam1_nm", "fwhm_lam3_nm", "samples_per_fwhm",
                   "n_lobes_above_half"]].round({"period_um": 3, "fwhm_lam1_nm": 3, "fwhm_lam3_nm": 3,
                                                 "samples_per_fwhm": 0}).to_string(index=False))
if (SFG_DEVICES["samples_per_fwhm"] < 20).any():
    print("WARNING: some SFG peaks have < 20 samples across their FWHM: lower TF_PHASE_STEP")
if SFG_DEVICES["fwhm_lam1_nm"].isna().any():
    print(f"NOTE: NaN FWHM = the main lobe runs off the lambda_1 = {LAMBDA_1_SFG[0]:g}-{LAMBDA_1_SFG[1]:g} nm range, or "
          f"into a lambda_1 where TE00 (at lambda_1, 2 or 3) is cut off")
_hybrid = SFG_DEVICES[SFG_DEVICES["te_frac_min_design"] < 0.9]
if len(_hybrid):
    print("NOTE: at the design point these devices have a TE00 wave on a TE/TM anticrossing (te_frac < 0.9), so their "
          "transfer function is uncertain and optimistic:",
          [(t, W, round(f, 3)) for t, W, f in _hybrid[["t_LN_nm", "W_wg_nm", "te_frac_min_design"]].itertuples(index=False)])
# Curves that do have a flat point (dDelta_k/dlambda_1 = 0) inside the window: there the same poling period can also
# phase-match a second lambda_1, so the transfer function may show a second peak, or two peaks merged into one lobe
_flat_in_window = []
for (t_LN, W), g in DK_SFG.groupby(["t_LN_nm", "W_wg_nm"]):
    s, lam = g["dDk_dlam1_rad_per_um_per_nm"].to_numpy(), g["lam1_nm"].to_numpy()
    zeros = np.flatnonzero(s[:-1] * s[1:] < 0)
    if zeros.size:
        _flat_in_window.append((t_LN, W, [round(float(lam[i]), 1) for i in zeros]))
if _flat_in_window:
    print("NOTE: SFG Delta_k is flat (dDelta_k/dlambda_1 = 0) inside the lambda_1 range for (t_LN, W_wg, lambda_1 [nm]):",
          _flat_in_window, "- their transfer functions can have a second peak or merged lobes")


def plot_sfg_transfer(dev_t, curves_t, t_LN_nm, W_wg_nm=None, xlim=None):
    """SFG transfer functions vs. lambda_1 (lambda_3 on top) of some SFG_DEVICES rows; like plot_sh_transfer."""
    return plot_transfer(dev_t, curves_t, "lam1_nm", setup_sfg_axes, LAMBDA_1_SFG,
                         r"SFG transfer function $\mathrm{sinc}^2(\Delta k_{QPM} L_{pol}/2)$",
                         sfg_title(t_LN_nm, W_wg_nm, transfer=True),
                         fwhm_col=None if W_wg_nm is None else "fwhm_lam1_nm", fwhm_label=r"$\lambda_1$", xlim=xlim)


for _fig in globals().get("SFG_TF_FIGS", {}).values():  # re-running this cell: close the previous run's figures
    plt.close(_fig)
SFG_TF_FIGS = {}
for t_LN, dev_t in SFG_DEVICES.groupby("t_LN_nm"):
    fig, ax = plot_sfg_transfer(dev_t, [SFG_CURVES[i] for i in dev_t.index], t_LN)
    SFG_TF_FIGS[t_LN] = fig
    if SAVE_FIGS:
        os.makedirs(OUT_DIR, exist_ok=True)
        fig.savefig(os.path.join(OUT_DIR, f"sfg_transfer_TE00_lam2-{LAMBDA_2_SFG:g}nm_qpm-{LAMBDA_1_QPM_SFG:g}nm_"
                                          f"tLN{t_LN}nm_Lpol{L_POL_MM:g}mm_airclad.svg"), dpi=DPI, transparent=True)
plt.show()
if SAVE_FIGS:
    print(f"saved {len(SFG_TF_FIGS)} SFG transfer-function figures (L_pol = {L_POL_MM:g} mm) to {OUT_DIR}")


#%% 10. Each SFG width on its own: transfer function zoomed to its peak, saved in a subfolder per t_LN; SFG tables
_check_sfg_settings(SFG_DEV_SETTINGS, (_sfg_settings(), L_POL_MM), "sections 7 and 9")
for _fig in globals().get("SFG_IND_FIGS", {}).values():  # re-running this cell: close the previous run's figures
    plt.close(_fig)
SFG_IND_FIGS = {}
SFG_IND_DIR = os.path.join(OUT_DIR, f"sfg_transfer_per_width_lam2-{LAMBDA_2_SFG:g}nm_qpm-{LAMBDA_1_QPM_SFG:g}nm_"
                                    f"Lpol{L_POL_MM:g}mm")  # one tLN<t>nm subfolder per t_LN
if not (SAVE_FIGS or SHOW_INDIVIDUAL_FIGS):
    print("section 10: SAVE_FIGS and SHOW_INDIVIDUAL_FIGS are both False, so no per-width SFG figures were made")
else:
    for (t_LN, W), dev_w in SFG_DEVICES.groupby(["t_LN_nm", "W_wg_nm"]):
        fig, ax = plot_sfg_transfer(dev_w, [SFG_CURVES[i] for i in dev_w.index], t_LN, W_wg_nm=W,
                                    xlim=zoom_window(dev_w, suffix="lam1", bounds=LAMBDA_1_SFG))
        if SAVE_FIGS:
            sub_dir = os.path.join(SFG_IND_DIR, f"tLN{t_LN}nm")
            os.makedirs(sub_dir, exist_ok=True)
            fig.savefig(os.path.join(sub_dir, f"sfg_transfer_TE00_tLN{t_LN}nm_W{W}nm_lam2-{LAMBDA_2_SFG:g}nm_"
                                              f"qpm-{LAMBDA_1_QPM_SFG:g}nm_Lpol{L_POL_MM:g}mm_airclad.svg"),
                        dpi=DPI, transparent=True)
        if SHOW_INDIVIDUAL_FIGS:
            SFG_IND_FIGS[(t_LN, W)] = fig
        else:
            plt.close(fig)
    if SHOW_INDIVIDUAL_FIGS:
        plt.show()
    if SAVE_FIGS:
        print(f"saved {len(SFG_DEVICES)} per-width SFG transfer-function figures to {SFG_IND_DIR}{os.sep}tLN<t_LN>nm")

if SAVE_TABLES:
    os.makedirs(OUT_DIR, exist_ok=True)
    tag = f"lam2-{LAMBDA_2_SFG:g}nm"
    # Every whole nm of lambda_1 in the range (evaluated directly, so any LAMBDA_1_SFG endpoints work)
    lam1_table = np.arange(np.ceil(LAMBDA_1_SFG[0] - 1e-9), np.floor(LAMBDA_1_SFG[1] + 1e-9) + 1)
    sfg_table = pd.concat([delta_k_SFG(load_tracks(t, W, "TE00"), lam1_table, LAMBDA_2_SFG).assign(t_LN_nm=t, W_wg_nm=W)
                           for t, W in GEOMS.index], ignore_index=True)[DK_SFG.columns]
    sfg_table = sfg_table.dropna(subset=["delta_k_rad_per_um"])
    sfg_table.to_csv(os.path.join(OUT_DIR, f"delta_k_TE00_SFG_{tag}_airclad.csv"), index=False, float_format="%.8g")
    sfg_dev_name = f"sfg_transfer_devices_{tag}_qpm-{LAMBDA_1_QPM_SFG:g}nm_Lpol{L_POL_MM:g}mm_airclad.csv"
    SFG_DEVICES.to_csv(os.path.join(OUT_DIR, sfg_dev_name), index=False, float_format="%.8g")
    print(f"saved delta_k_TE00_SFG_{tag}_airclad.csv ({len(sfg_table)} rows) and {sfg_dev_name} "
          f"({len(SFG_DEVICES)} rows) to {OUT_DIR}")


#%% 11. 2D SFG: Delta_k(lambda_1, lambda_2) with both wavelengths free (400-2000 nm), maps and 2D flat points
LAM2D_NM = np.arange(LAM_SOLVED_NM[0], LAM_SOLVED_NM[1] + SFG2D_STEP_NM / 2, SFG2D_STEP_NM)  # both map axes [nm]
SFG2D_DIR = os.path.join(OUT_DIR, "sfg2d_TE00")  # one tLN<t>nm/W<W>nm subfolder per geometry
FLAT2D_MERGE_NM = 20  # flat cells closer than this belong to one flat region (broad valleys come out fragmented)
FLAT2D_GRAD_TOL = 1e-7  # [rad/um per nm] a refined point counts as stationary only if |grad Delta_k| < this
FLAT2D_COLUMNS = ["lam1_nm", "lam2_nm", "lam3_nm", "delta_k_rad_per_um", "period_um", "grad_rad_per_um_per_nm",
                  "d2Dk_dlam2_2_rad_per_um_per_nm2", "te_frac_min", "region_extent_nm", "best"]


def te_frac_nodes_min(te00, lam_nm):
    """
    The smaller te_frac of the two solved wavelengths bracketing lam_nm (of the node itself if lam_nm is solved).
    Next to a TE/TM anticrossing the n_eff interpolation is unreliable over the whole solver interval, while the
    linearly interpolated te_frac can still look fine there; this flags the whole interval.
    """
    lam_s, te = te00["lam_nm"].to_numpy(float), te00["te_frac"].to_numpy()
    lam = np.asarray(lam_nm, dtype=float)
    lo = np.clip(np.searchsorted(lam_s, lam, side="right") - 1, 0, len(lam_s) - 1)
    hi = np.clip(np.searchsorted(lam_s, lam, side="left"), 0, len(lam_s) - 1)
    return np.minimum(te[lo], te[hi])


def ng_gap_nodes(te00, lam_nm):
    """
    How badly the solver interval [lam_i, lam_i+1] around lam_nm is resolved: |n_g of the n_eff chord - the mean solver
    n_g of its two ends|, with chord n_g = mean n_eff - lam_mid (n_i+1 - n_i) / (lam_i+1 - lam_i). Smooth intervals give
    ~1e-3; an under-resolved TE/TM anticrossing inside the interval gives several 1e-2, even when te_frac at both ends
    still looks fine (e.g. t_LN = 500 nm, W = 1800 nm at 920-940 nm: 0.046 with te_frac 0.91).
    """
    lam_s, n, ng = te00["lam_nm"].to_numpy(float), te00["neff"].to_numpy(), te00["ng"].to_numpy()
    i = np.clip(np.searchsorted(lam_s, np.asarray(lam_nm, dtype=float), side="right") - 1, 0, len(lam_s) - 2)
    chord_ng = (n[i] + n[i + 1]) / 2 - (lam_s[i] + lam_s[i + 1]) / 2 * (n[i + 1] - n[i]) / (lam_s[i + 1] - lam_s[i])
    return np.abs(chord_ng - (ng[i] + ng[i + 1]) / 2)


def sfg2d_reliable(te00, lam1_nm, lam2_nm, lam3_nm):
    """
    True where the interpolated TE00 data are trustworthy at all three SFG waves: te_frac_nodes_min >= SFG2D_TE_FRAC_MIN
    (no TE/TM anticrossing at the bracketing solved points) and ng_gap_nodes <= SFG2D_NG_GAP_MAX (no under-resolved
    feature inside the solver interval).
    """
    ok = np.ones(np.broadcast(lam1_nm, lam2_nm, lam3_nm).shape, bool)
    for lam in (lam1_nm, lam2_nm, lam3_nm):
        ok &= (te_frac_nodes_min(te00, lam) >= SFG2D_TE_FRAC_MIN) & (ng_gap_nodes(te00, lam) <= SFG2D_NG_GAP_MAX)
    return ok


def sfg2d_maps(te00):
    """
    Delta_k(lambda_1, lambda_2) of one geometry (its TE00 track) on the LAM2D_NM x LAM2D_NM grid, rows = lambda_2 and
    columns = lambda_1, with 1/lambda_3 = 1/lambda_1 + 1/lambda_2: the sfg_arrays dict of 2D arrays. NaN where lambda_1,
    lambda_2 or lambda_3 is outside the solved 400-2000 nm or TE00 is cut off; lambda_3 >= 400 nm removes the
    short-wavelength corner (1/lambda_1 + 1/lambda_2 <= 1/400 nm). Delta_k(lambda_1, lambda_2) = Delta_k(lambda_2, lambda_1).
    """
    L1, L2 = np.meshgrid(LAM2D_NM, LAM2D_NM)
    return sfg_arrays(te00_interpolants(te00), L1, L2)


def _sign_change_cells(A):
    """True for the grid cells (2 x 2 corner groups) over which A changes sign, with all four corners finite."""
    q = np.stack([A[:-1, :-1], A[1:, :-1], A[:-1, 1:], A[1:, 1:]])
    with np.errstate(invalid="ignore"):
        return np.all(np.isfinite(q), axis=0) & (q.min(axis=0) < 0) & (q.max(axis=0) > 0)


def sfg2d_flat_points(te00, maps):
    """
    2D flat points of one geometry's Delta_k(lambda_1, lambda_2) map (sfg2d_maps): stationary points, grad Delta_k = 0,
    i.e. n_g1 = n_g2 = n_g3 (all three waves group-velocity matched), where Delta_k is flat in every direction.
    Found as grid cells where both dDelta_k/dlambda_1 and dDelta_k/dlambda_2 change sign. Such cells closer than
    FLAT2D_MERGE_NM form one flat region (regions can be extended: e.g. a valley along the anti-diagonal through an SHG
    flat point when the group index is nearly constant, which the sign changes only catch in fragments). Each region's
    cells are tried from the flattest down, refining |grad Delta_k| on nested local grids (+-1 step, then step/20,
    then step/400); the first that reaches a true stationary point (|grad| < FLAT2D_GRAD_TOL) represents the region.
    Regions with none are dropped (listed in the result's attrs["dropped"]). region_extent_nm = the size of the region.
    Edge care: every cell corner must be at least SFG2D_EDGE_MARGIN_NM from any invalid point (the 400 / 2000 nm limits,
    lambda_3 = 400 nm, the TE00 cutoff), and the data must be reliable at all three waves (sfg2d_reliable: no TE/TM
    anticrossing at the bracketing solved points, no under-resolved feature inside the solver interval), since both
    make spurious sign changes. Delta_k is symmetric, so points are stored with lambda_1 <= lambda_2 (lambda_1 = the
    shorter wavelength, fixed in section 12); mirror duplicates merge. best: the smallest |d^2 Delta_k / dlambda_2^2|,
    i.e. the flattest when the longer wavelength is tuned (SHG rule: smallest curvature).
    Returns a DataFrame with FLAT2D_COLUMNS (empty if the geometry has no 2D flat point).
    """
    interps = te00_interpolants(te00)
    dk, g1, g2 = maps["delta_k_rad_per_um"], maps["dDk_dlam1_rad_per_um_per_nm"], maps["dDk_dlam2_rad_per_um_per_nm"]
    L1, L2, L3 = maps["lam1_nm"], maps["lam2_nm"], maps["lam3_nm"]
    margin = int(np.ceil(SFG2D_EDGE_MARGIN_NM / SFG2D_STEP_NM))
    inner = np.isfinite(dk)
    if margin:
        inner = binary_erosion(inner, structure=np.ones((3, 3), bool), iterations=margin, border_value=0)
    good = inner & sfg2d_reliable(te00, L1, L2, L3)
    corners = good[:-1, :-1] & good[1:, :-1] & good[:-1, 1:] & good[1:, 1:]
    cand = _sign_change_cells(g1) & _sign_change_cells(g2) & corners & (L2[:-1, :-1] + SFG2D_STEP_NM >= L1[:-1, :-1])

    grad_of = lambda s: np.hypot(s["dDk_dlam1_rad_per_um_per_nm"], s["dDk_dlam2_rad_per_um_per_nm"])
    grad_grid = np.hypot(g1, g2)
    grad_cell = (grad_grid[:-1, :-1] + grad_grid[1:, :-1] + grad_grid[:-1, 1:] + grad_grid[1:, 1:]) / 4
    reach = int(np.ceil(FLAT2D_MERGE_NM / 2 / SFG2D_STEP_NM))  # dilate by half the merge distance: fragments join
    joined = binary_dilation(cand, structure=np.ones((3, 3), bool), iterations=reach) if reach else cand
    regions, n_regions = label(joined, structure=np.ones((3, 3), bool))

    def refine(i, j):
        """Minimize |grad Delta_k| around cell (i, j) on nested 41 x 41 grids; returns (|grad|, lambda_1, lambda_2)."""
        lam1, lam2, grad = L1[i, j] + SFG2D_STEP_NM / 2, L2[i, j] + SFG2D_STEP_NM / 2, np.inf  # cell center
        for half in (SFG2D_STEP_NM, SFG2D_STEP_NM / 20, SFG2D_STEP_NM / 400):
            a1, a2 = np.meshgrid(np.linspace(lam1 - half, lam1 + half, 41), np.linspace(lam2 - half, lam2 + half, 41))
            grad_local = grad_of(sfg_arrays(interps, a1, a2))
            if np.isnan(grad_local).all():
                break
            k = np.nanargmin(grad_local)
            lam1, lam2, grad = a1.flat[k], a2.flat[k], float(grad_local.flat[k])
        return grad, lam1, lam2

    pts, dropped = [], []
    for r in range(1, n_regions + 1):
        cells = np.argwhere(cand & (regions == r))
        extent = float(np.hypot(*(np.ptp(cells, axis=0) + 1)) * SFG2D_STEP_NM)
        best_try = (np.inf, np.nan, np.nan)
        for i, j in cells[np.argsort(grad_cell[tuple(cells.T)])]:  # flattest cell first
            best_try = min(best_try, refine(i, j))
            if best_try[0] < FLAT2D_GRAD_TOL:
                break
        grad, lam1, lam2 = best_try
        if grad < FLAT2D_GRAD_TOL and sfg2d_reliable(te00, lam1, lam2, lam3_sfg(lam1, lam2)):
            pts.append((grad, min(lam1, lam2), max(lam1, lam2), extent))
        else:  # sign changes without a common zero (|grad| never vanishes): not a flat point
            dropped.append((round(min(lam1, lam2), 1), round(max(lam1, lam2), 1)))
    kept = []
    for p in sorted(pts):  # mirror images / near-duplicates (within 2 grid steps) merge, keeping the smallest |grad|
        if all(np.hypot(p[1] - q[1], p[2] - q[2]) > 2 * SFG2D_STEP_NM for q in kept):
            kept.append(p)
    if not kept:
        flat = pd.DataFrame(columns=FLAT2D_COLUMNS)
        flat.attrs["dropped"] = dropped
        return flat
    lam1, lam2 = np.array([p[1] for p in kept]), np.array([p[2] for p in kept])
    s = sfg_arrays(interps, lam1, lam2)
    h = 0.05  # [nm] finite-difference step for the curvature along the tuned (longer) wavelength
    curv = (sfg_arrays(interps, lam1, lam2 + h)["dDk_dlam2_rad_per_um_per_nm"]
            - sfg_arrays(interps, lam1, lam2 - h)["dDk_dlam2_rad_per_um_per_nm"]) / (2 * h)
    te_min = np.minimum(np.minimum(te_frac_nodes_min(te00, lam1), te_frac_nodes_min(te00, lam2)),
                        te_frac_nodes_min(te00, s["lam3_nm"]))
    flat = pd.DataFrame({"lam1_nm": lam1, "lam2_nm": lam2, "lam3_nm": s["lam3_nm"], "delta_k_rad_per_um": s["delta_k_rad_per_um"],
                         "period_um": s["period_um"], "grad_rad_per_um_per_nm": grad_of(s),
                         "d2Dk_dlam2_2_rad_per_um_per_nm2": curv, "te_frac_min": te_min,
                         "region_extent_nm": [p[3] for p in kept]}).sort_values("lam1_nm").reset_index(drop=True)
    flat["best"] = np.arange(len(flat)) == np.argmin(np.abs(flat["d2Dk_dlam2_2_rad_per_um_per_nm2"]))
    flat = flat[FLAT2D_COLUMNS]
    flat.attrs["dropped"] = dropped
    return flat


def plot_sfg2d_map(maps, flat, t_LN_nm, W_wg_nm):
    """
    Delta_k(lambda_1, lambda_2) map of one geometry: inferno, color range clipped to the 2nd-98th percentile (colorbar
    arrows), poling-period twin axis on the colorbar, white contours at its round poling periods (each contour = every
    (lambda_1, lambda_2) pair that period phase-matches), the lambda_1 = lambda_2 (SHG) diagonal, and the 2D flat
    points (both mirror images; black = best). Grey: lambda_3 < 400 nm or TE00 cut off.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE, tight_layout=True)
    dk = maps["delta_k_rad_per_um"]
    vmin, vmax = np.nanpercentile(dk, [2, 98])
    cmap = plt.get_cmap("inferno").with_extremes(bad="0.85")  # invalid region: light grey
    half = SFG2D_STEP_NM / 2
    extent = (LAM2D_NM[0] - half, LAM2D_NM[-1] + half, LAM2D_NM[0] - half, LAM2D_NM[-1] + half)
    im = ax.imshow(np.ma.masked_invalid(dk.astype(np.float32)), origin="lower", extent=extent, cmap=cmap, vmin=vmin,
                   vmax=vmax, interpolation="nearest", rasterized=True)  # float32: an open map keeps ~4x less memory

    levels = np.sort(2 * np.pi / ReciprocalLocator(dk_to_period).tick_values(2 * np.pi / vmax, 2 * np.pi / vmin))
    levels = levels[(levels > vmin) & (levels < vmax)]
    if levels.size:
        cs = ax.contour(LAM2D_NM[::2], LAM2D_NM[::2], dk[::2, ::2], levels=levels, colors="w", linewidths=0.8, alpha=0.8)
        # one label per contour, at its point farthest from the frame, with a dark halo (readable on yellow and grey)
        manual = []
        for segs in cs.allsegs:
            pts = np.concatenate(segs) if len(segs) else np.empty((0, 2))
            if len(pts):
                to_frame = np.min(np.abs(np.c_[pts - [extent[0], extent[2]], [extent[1], extent[3]] - pts]), axis=1)
                manual.append(pts[np.argmax(to_frame)])
        for txt in ax.clabel(cs, fmt={lv: f"{2 * np.pi / lv:g} µm" for lv in cs.levels}, fontsize=TICK_FS, manual=manual):
            txt.set_path_effects([patheffects.withStroke(linewidth=2.5, foreground="k")])
    ax.plot(extent[:2], extent[2:], ls=":", color="w", lw=1, alpha=0.8)  # lambda_1 = lambda_2: SHG
    for best, color in ((False, "red"), (True, "black")):
        f = flat[flat["best"] == best]
        if f.empty:
            continue
        ax.plot(np.r_[f["lam1_nm"], f["lam2_nm"]], np.r_[f["lam2_nm"], f["lam1_nm"]], ls="none", marker="x", ms=10,
                mew=2.5, color=color, zorder=4, clip_on=False,  # an X near the 2000 nm frame stays whole
                path_effects=[patheffects.Stroke(linewidth=5, foreground="w"), patheffects.Normal()])

    ticks = np.arange(LAM2D_NM[0], LAM2D_NM[-1] + 1, 200)
    ax.set_xlim(extent[:2])
    ax.set_ylim(extent[2:])
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\lambda_1$ (nm)", fontsize=LABEL_FS)
    ax.set_ylabel(r"$\lambda_2$ (nm)", fontsize=LABEL_FS)
    ax.tick_params(labelsize=TICK_FS)
    ax.grid(True, which="major", axis="both", color="k", alpha=0.5)
    n = len(flat)
    ax.set_title(rf"$t_{{LN}}$ = {t_LN_nm} nm, $W_{{wg}}$ = {W_wg_nm} nm, airclad: SFG $\Delta k(\lambda_1, \lambda_2)$, "
                 rf"$1/\lambda_3 = 1/\lambda_1 + 1/\lambda_2$" + "\n"
                 + (f"{n} 2D flat point{'s' if n > 1 else ''} (X, black = best)" if n else "no 2D flat point")
                 + r"; grey: $\lambda_3$ < 400 nm or TE00 cut off; dotted: $\lambda_1 = \lambda_2$ (SHG)",
                 fontsize=TITLE_FS, pad=12)

    # Colorbar right next to the (equal-aspect) map; the pad leaves room for its left-side Delta_k ticks and label
    cax = make_axes_locatable(ax).append_axes("right", size="4%", pad=1.1)
    cbar = fig.colorbar(im, cax=cax, extend="both")
    cbar.ax.yaxis.set_ticks_position("left")
    cbar.ax.yaxis.set_label_position("left")
    cbar.set_label(r"$\Delta k$ (rad/µm)", fontsize=LABEL_FS)
    cbar.ax.tick_params(labelsize=TICK_FS)
    ax_pp = cbar.ax.secondary_yaxis("right", functions=(dk_to_period, dk_to_period))
    ax_pp.yaxis.set_major_locator(ReciprocalLocator(dk_to_period))
    ax_pp.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax_pp.set_ylabel(r"Poling period $\Lambda = 2\pi/\Delta k$ (µm)", fontsize=LABEL_FS)
    ax_pp.tick_params(labelsize=TICK_FS)
    return fig, ax


def sfg2d_geometry_dir(t_LN_nm, W_wg_nm):
    """The output subfolder of one geometry's 2D-SFG figures."""
    return os.path.join(SFG2D_DIR, f"tLN{t_LN_nm}nm", f"W{W_wg_nm}nm")


for _fig in globals().get("SFG2D_MAP_FIGS", {}).values():  # re-running this cell: close the previous run's figures
    plt.close(_fig)
SFG2D_MAP_FIGS = {}
flat2d_rows, flat2d_dropped = [], []
for t_LN, W in GEOMS.index:
    te00 = load_tracks(t_LN, W, "TE00")
    maps2d = sfg2d_maps(te00)
    flat2d = sfg2d_flat_points(te00, maps2d)
    flat2d_dropped += [(t_LN, W, *p) for p in flat2d.attrs.get("dropped", [])]
    flat2d_rows.append(flat2d.assign(t_LN_nm=t_LN, W_wg_nm=W))
    if SAVE_FIGS or SHOW_INDIVIDUAL_FIGS:
        fig, ax = plot_sfg2d_map(maps2d, flat2d, t_LN, W)
        if SAVE_FIGS:
            os.makedirs(sfg2d_geometry_dir(t_LN, W), exist_ok=True)
            fig.savefig(os.path.join(sfg2d_geometry_dir(t_LN, W), f"sfg2d_delta_k_TE00_tLN{t_LN}nm_W{W}nm_airclad.svg"),
                        dpi=DPI, transparent=True)
        if SHOW_INDIVIDUAL_FIGS:
            SFG2D_MAP_FIGS[(t_LN, W)] = fig
        else:
            plt.close(fig)
SFG2D_FLAT = pd.concat([f for f in flat2d_rows if len(f)] or [pd.DataFrame(columns=FLAT2D_COLUMNS + ["t_LN_nm", "W_wg_nm"])],
                       ignore_index=True)
SFG2D_FLAT = SFG2D_FLAT[["t_LN_nm", "W_wg_nm"] + FLAT2D_COLUMNS]
SFG2D_SETTINGS = (SFG2D_STEP_NM, SFG2D_EDGE_MARGIN_NM, SFG2D_TE_FRAC_MIN, SFG2D_NG_GAP_MAX, STITCH_SEAMS)  # section 12
if SHOW_INDIVIDUAL_FIGS:
    plt.show()

n_geo = SFG2D_FLAT.groupby(["t_LN_nm", "W_wg_nm"]).ngroups
print(f"2D SFG: {len(SFG2D_FLAT)} flat points (grad Delta_k = 0) in {n_geo} of {len(GEOMS)} geometries, "
      f"{(np.abs(SFG2D_FLAT['lam1_nm'] - SFG2D_FLAT['lam2_nm']) > 1).sum()} of them off the lambda_1 = lambda_2 (SHG) diagonal")
if len(SFG2D_FLAT):
    print(SFG2D_FLAT[["t_LN_nm", "W_wg_nm", "lam1_nm", "lam2_nm", "lam3_nm", "period_um", "te_frac_min",
                      "region_extent_nm", "best"]]
          .round({"lam1_nm": 1, "lam2_nm": 1, "lam3_nm": 1, "period_um": 3, "te_frac_min": 2, "region_extent_nm": 0})
          .to_string(index=False))
    print("(region_extent_nm: size of the connected flat region the point represents; large = an extended flat valley)")
    print("(diagonal points use the group index of the interpolated n_eff; section 2b's SHG flat points use a separate "
          "spline of the solver n_g, so where Delta_k is very flat the two can differ by ~15 nm)")
if flat2d_dropped:
    print("NOTE: sign changes without a common zero of grad Delta_k (not flat points), dropped for (t_LN, W_wg, "
          "lambda_1, lambda_2):", flat2d_dropped)
if not (SAVE_FIGS or SHOW_INDIVIDUAL_FIGS):
    print("section 11: SAVE_FIGS and SHOW_INDIVIDUAL_FIGS are both False, so no 2D-SFG maps were made")
if SAVE_FIGS:
    print(f"saved {len(GEOMS)} 2D-SFG Delta_k maps to {SFG2D_DIR}{os.sep}tLN<t_LN>nm{os.sep}W<W>nm")


#%% 12. 2D SFG transfer functions: at each 2D flat point, the shorter wavelength fixed and the longer one tuned
SFG2D_TF_STEP_NM = 0.1  # coarse grid of the tuned wavelength [nm] (refined where the transfer function is non-zero)
LAM2D_TF_NM = np.linspace(LAM_SOLVED_NM[0], LAM_SOLVED_NM[1],
                          int(round((LAM_SOLVED_NM[1] - LAM_SOLVED_NM[0]) / SFG2D_TF_STEP_NM)) + 1)


def sfg2d_transfer(te00, flat_pt, L_um):
    """
    SFG transfer function of the device poled for one 2D flat point (a SFG2D_FLAT row): the shorter wavelength
    lambda_short = flat_pt lam1_nm is fixed (a fixed laser) and the longer one is tuned over its whole valid range
    (lambda_3 >= 400 nm, TE00 guided):
        Delta_k_QPM(lambda) = Delta_k(lambda_short, lambda) - Delta_k(lambda_short, lambda_0),  T = sinc^2(Delta_k_QPM L/2)
    with lambda_0 = flat_pt lam2_nm (T(lambda_0) = 1, Lambda = 2 pi / Delta_k(lambda_short, lambda_0)); qpm_transfer.
    Returns (curve, info): curve has lam_long_nm, lam3_nm, dk_qpm_rad_per_um, transfer.
    """
    lam_fix, lam0 = float(flat_pt["lam1_nm"]), float(flat_pt["lam2_nm"])
    dk_fun = lambda lam: delta_k_SFG(te00, lam, lam_fix)["delta_k_rad_per_um"].to_numpy()  # tuned = its lambda_1
    coarse = delta_k_SFG(te00, LAM2D_TF_NM, lam_fix)
    dk0 = dk_fun(np.array([lam0]))[0]
    rate_x = np.abs(coarse["dDk_dlam1_rad_per_um_per_nm"].to_numpy()) * L_um / 2  # exact |dx/dlambda| [rad/nm]
    lam, dk_qpm, transfer, q = qpm_transfer(dk_fun, LAM2D_TF_NM, coarse["delta_k_rad_per_um"].to_numpy(), rate_x,
                                            lam0, dk0, L_um)
    tunable = LAM2D_TF_NM[np.isfinite(coarse["delta_k_rad_per_um"].to_numpy())]
    reliable = sfg2d_reliable(te00, lam, np.full_like(lam, lam_fix), lam3_sfg(lam, lam_fix))  # False: anticrossing
    curve = pd.DataFrame({"lam_long_nm": lam, "lam3_nm": lam3_sfg(lam, lam_fix), "dk_qpm_rad_per_um": dk_qpm,
                          "transfer": transfer, "reliable": reliable})
    lobe = (lam >= np.nan_to_num(q["lobe_lo_nm"], nan=tunable.min())) & (lam <= np.nan_to_num(q["lobe_hi_nm"], nan=tunable.max()))
    info = {"lam_fixed_nm": lam_fix, "lam0_long_nm": lam0, "lam0_lam3_nm": float(lam3_sfg(lam0, lam_fix)),
            "delta_k0_rad_per_um": dk0, "period_um": 2 * np.pi / dk0, "fwhm_long_nm": q["fwhm_nm"],
            "fwhm_lam3_nm": float(lam3_sfg(q["lobe_hi_nm"], lam_fix) - lam3_sfg(q["lobe_lo_nm"], lam_fix)),
            "lobe_lo_long_nm": q["lobe_lo_nm"], "lobe_hi_long_nm": q["lobe_hi_nm"],
            "tuning_lo_nm": tunable.min(), "tuning_hi_nm": tunable.max(), "fine_step_nm": q["fine_step_nm"],
            "samples_per_fwhm": q["samples_per_fwhm"], "n_lobes_above_half": q["n_lobes_above_half"],
            "te_frac_min": flat_pt["te_frac_min"], "main_lobe_reliable": bool(reliable[lobe].all())}
    return curve, info


def plot_sfg2d_transfer(dev, curve):
    """
    One 2D-SFG device (a one-row SFG2D_DEVICES frame): transfer function vs. the tuned wavelength (the longer one at the
    flat point; the zoom can extend below the fixed one), zoomed to its peak, with lambda_3 on top. If the main lobe runs
    past the end of the tunable range, the zoom uses its known half and the title gives a lower bound for the FWHM.
    Grey bands: tuned wavelengths where one of the three waves is on a TE/TM anticrossing (sfg2d_reliable is False),
    where the curve is not trustworthy.
    """
    d = dev.iloc[0]
    bounds = (d["tuning_lo_nm"], d["tuning_hi_nm"])
    setup = lambda ax, xlim=None, step=None: setup_sfg_axes(ax, bounds if xlim is None else xlim, step,
                                                            lam2=d["lam_fixed_nm"], xlabel="tuned wavelength (nm)")
    one_sided = d["fwhm_long_nm"] if np.isfinite(d["fwhm_long_nm"]) else (
        d["tuning_hi_nm"] - d["lobe_lo_long_nm"] if np.isfinite(d["lobe_lo_long_nm"]) else d["lobe_hi_long_nm"] - d["tuning_lo_nm"])
    xlim = zoom_window(dev.assign(fwhm_long_nm=one_sided), suffix="long", bounds=bounds)
    if np.isfinite(d["fwhm_long_nm"]):
        fwhm = f"FWHM = {_fmt_3sig(d['fwhm_long_nm'])} nm"
    elif np.isfinite(one_sided):
        fwhm = f"FWHM > {_fmt_3sig(one_sided)} nm (the main lobe runs past the end of the tunable range)"
    else:
        fwhm = "FWHM n/a"
    title = (rf"$t_{{LN}}$ = {d['t_LN_nm']} nm, $W_{{wg}}$ = {d['W_wg_nm']} nm, airclad, SFG: fixed "
             rf"$\lambda$ = {d['lam_fixed_nm']:.1f} nm, $L_{{pol}}$ = {L_POL_MM:g} mm" + "\n" + fwhm)
    fig, ax = plot_transfer(dev, [curve], "lam_long_nm", setup, bounds,
                            r"SFG transfer function $\mathrm{sinc}^2(\Delta k_{QPM} L_{pol}/2)$", title, xlim=xlim)
    # Grey bands over the unreliable stretches of the tuned wavelength that are in view (title note only if any)
    lo, hi = ax.get_xlim()
    lam, bad = curve["lam_long_nm"].to_numpy(), ~curve["reliable"].to_numpy() & np.isfinite(curve["transfer"].to_numpy())
    edges = np.flatnonzero(np.diff(np.r_[0, bad.astype(int), 0]))
    spans = [(lam[a], lam[b - 1]) for a, b in zip(edges[::2], edges[1::2]) if lam[b - 1] >= lo and lam[a] <= hi]
    for a, b in spans:
        ax.axvspan(max(a, lo), min(b, hi), color="0.85", zorder=0, lw=0)
    if spans:
        ax.set_title(title + "; grey: TE/TM anticrossing (unreliable)", fontsize=TITLE_FS, pad=12)
        ax.set_xlim(lo, hi)
    return fig, ax


if SFG2D_SETTINGS != (SFG2D_STEP_NM, SFG2D_EDGE_MARGIN_NM, SFG2D_TE_FRAC_MIN, SFG2D_NG_GAP_MAX, STITCH_SEAMS):
    raise RuntimeError("2D-SFG constants changed since section 11 found the flat points: re-run section 11 first")
for _fig in globals().get("SFG2D_TF_FIGS", {}).values():  # re-running this cell: close the previous run's figures
    plt.close(_fig)
SFG2D_TF_FIGS = {}
sfg2d_rows, SFG2D_CURVES = [], []
for _, fp in SFG2D_FLAT.iterrows():
    curve, info = sfg2d_transfer(load_tracks(fp["t_LN_nm"], fp["W_wg_nm"], "TE00"), fp, L_POL_UM)
    sfg2d_rows.append({"t_LN_nm": fp["t_LN_nm"], "W_wg_nm": fp["W_wg_nm"], "x_point": "black" if fp["best"] else "red",
                       **info})
    SFG2D_CURVES.append(curve)
SFG2D_DEVICES = pd.DataFrame(sfg2d_rows)

if len(SFG2D_DEVICES):
    print(f"2D SFG, L_pol = {L_POL_MM:g} mm: {len(SFG2D_DEVICES)} devices (one per 2D flat point; shorter wavelength fixed)")
    print(SFG2D_DEVICES[["t_LN_nm", "W_wg_nm", "x_point", "lam_fixed_nm", "lam0_long_nm", "lam0_lam3_nm", "period_um",
                         "fwhm_long_nm", "samples_per_fwhm", "n_lobes_above_half"]]
          .round({"lam_fixed_nm": 1, "lam0_long_nm": 1, "lam0_lam3_nm": 1, "period_um": 3, "fwhm_long_nm": 3,
                  "samples_per_fwhm": 0}).to_string(index=False))
    if (SFG2D_DEVICES["samples_per_fwhm"] < 20).any():
        print("WARNING: some 2D-SFG peaks have < 20 samples across their FWHM: lower TF_PHASE_STEP")
    if SFG2D_DEVICES["fwhm_long_nm"].isna().any():
        print("NOTE: NaN FWHM = the main lobe runs off the tunable range (400-2000 nm, lambda_3 >= 400 nm, TE00 cutoff)")
    _unrel = SFG2D_DEVICES[~SFG2D_DEVICES["main_lobe_reliable"]]
    if len(_unrel):
        print("NOTE: the main lobe of these devices crosses a TE/TM anticrossing (grey bands in their plots), so its shape "
              "and FWHM are uncertain:", [(t, W, round(l, 1)) for t, W, l in
                                          _unrel[["t_LN_nm", "W_wg_nm", "lam_fixed_nm"]].itertuples(index=False)])
else:
    print("2D SFG: no flat points, so no transfer functions")

if not (SAVE_FIGS or SHOW_INDIVIDUAL_FIGS):
    print("section 12: SAVE_FIGS and SHOW_INDIVIDUAL_FIGS are both False, so no 2D-SFG transfer-function figures were made")
else:
    if SAVE_FIGS:  # this L_pol's transfer plots from earlier runs: their fixed wavelengths may differ now (stale)
        stale = glob.glob(os.path.join(SFG2D_DIR, "tLN*nm", "W*nm",
                                       f"sfg2d_transfer_TE00_tLN*nm_W*nm_fixed-*nm_Lpol{L_POL_MM:g}mm_airclad.svg"))
        for f in stale:
            os.remove(f)
        if stale:
            print(f"removed {len(stale)} 2D-SFG transfer plots (L_pol = {L_POL_MM:g} mm) from an earlier run before saving")
    for i, dev in SFG2D_DEVICES.iterrows():
        fig, ax = plot_sfg2d_transfer(SFG2D_DEVICES.loc[[i]], SFG2D_CURVES[i])
        if SAVE_FIGS:
            t_LN, W = dev["t_LN_nm"], dev["W_wg_nm"]
            os.makedirs(sfg2d_geometry_dir(t_LN, W), exist_ok=True)
            fig.savefig(os.path.join(sfg2d_geometry_dir(t_LN, W), f"sfg2d_transfer_TE00_tLN{t_LN}nm_W{W}nm_fixed-"
                                     f"{dev['lam_fixed_nm']:.1f}nm_Lpol{L_POL_MM:g}mm_airclad.svg"), dpi=DPI, transparent=True)
        if SHOW_INDIVIDUAL_FIGS:
            SFG2D_TF_FIGS[i] = fig
        else:
            plt.close(fig)
    if SHOW_INDIVIDUAL_FIGS:
        plt.show()
    if SAVE_FIGS:
        print(f"saved {len(SFG2D_DEVICES)} 2D-SFG transfer-function figures to the geometry subfolders of {SFG2D_DIR}")

if SAVE_TABLES:
    os.makedirs(OUT_DIR, exist_ok=True)
    SFG2D_FLAT.to_csv(os.path.join(OUT_DIR, "sfg2d_flat_points_TE00_airclad.csv"), index=False, float_format="%.8g")
    SFG2D_DEVICES.to_csv(os.path.join(OUT_DIR, f"sfg2d_transfer_devices_Lpol{L_POL_MM:g}mm_airclad.csv"), index=False,
                         float_format="%.8g")
    print(f"saved sfg2d_flat_points_TE00_airclad.csv ({len(SFG2D_FLAT)} rows) and "
          f"sfg2d_transfer_devices_Lpol{L_POL_MM:g}mm_airclad.csv ({len(SFG2D_DEVICES)} rows) to {OUT_DIR}")
