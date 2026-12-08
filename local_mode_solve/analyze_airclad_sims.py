"""
TE00 -> TE00 SHG phase mismatch Delta_k(lambda) of the air-clad TFLN ridge sweep (MPBX), its flat points, and the SH
transfer functions sinc^2(Delta_k_QPM L_pol / 2) of devices poled at those flat points (sections 1-6; section 3b: the
SHG group-velocity mismatch 1/v_g,SH - 1/v_g,FH at one FH wavelength vs. W_wg; section 6b: the SH transfer function of
every width poled for one SH wavelength, SH_TRANSFER_FUNC_SEL_WAV); then the same
for sum-frequency generation with a fixed lambda_2 and a design lambda_1 (sections 7-10); then SFG with lambda_1 and
lambda_2 both free: Delta_k(lambda_1, lambda_2) maps, their 2D flat points, and transfer functions there (sections 11-12).

Sweep: t_LN = 200-700 nm (100 nm steps), fully etched (etch depth = t_LN), W_wg = 300-2000 nm (100 nm steps),
70 deg sidewall (from horizontal), no cladding (air). Each geometry was solved at lambda = 400-2000 nm in 20 nm steps.

Run it cell by cell (#%%) in VS Code / Spyder, or top to bottom: `python analyze_airclad_sims.py`.

Units: lengths in nm unless a name says _um; wavenumbers and Delta_k in rad/um; poling period in um.
Convention (same as qpm_tools.py): Delta_k = k_SH - 2 k_FH, first-order QPM poling period Lambda = 2 pi / Delta_k.
Helpers shared with analyze_undercut_sims.py and SFG_2799.py (sweep loading, Delta_k, flat points, QPM transfer
functions, plot formatting) live in analyze_sims_common.py; the SFG ones (Delta_k = k_3 - k_2 - k_1, the 2D maps, their
flat points and transfer functions, the SFG plots) in analyze_sfg_common.py.
"""
#%% Imports and constants
import glob
import importlib
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# This script's folder, local_mode_solve/: it holds the helpers shared with the other analysis scripts and the outputs.
# __file__ is undefined when the cells run in a Jupyter kernel: fall back to the working directory.
HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
if os.path.basename(HERE) != "local_mode_solve" and os.path.isdir(os.path.join(HERE, "local_mode_solve")):
    HERE = os.path.join(HERE, "local_mode_solve")  # the working directory was the repo root
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import analyze_sims_common
import analyze_sfg_common
importlib.reload(analyze_sims_common)  # re-running this cell picks up edits to the shared modules
importlib.reload(analyze_sfg_common)   # (after analyze_sims_common, which it imports)
from analyze_sims_common import (C_UM_PER_FS, DPI, FIGSIZE, LABEL_FS, LAM_FH_NM, LEGEND_FS, MPBX_SIMS_DIR, TICK_FS,
                                 TITLE_FS, build_geometry_table, delta_k_TE00, flat_points, gvm_shg, plot_delta_k_curves,
                                 plot_transfer_curves, qpm_transfer, read_modes, read_seams, read_tracks,
                                 setup_wavelength_axes, sh_transfer, sweep_colors, te_frac_nodes_min, zoom_window)
from analyze_sfg_common import (FLAT2D_COLUMNS, delta_k_SFG, lam3_sfg, plot_sfg2d_map, plot_sfg2d_transfer,
                                setup_sfg_axes, sfg2d_flat_points, sfg2d_maps, sfg2d_transfer)

SAVE_FIGS = True    # True: write each figure as .svg into OUT_DIR
SAVE_TABLES = False  # True: write the geometry, Delta_k, flat-point, GVM and SH-transfer device tables as .csv into OUT_DIR

# Plot formatting (LABEL_FS, TITLE_FS, LEGEND_FS, TICK_FS, FIGSIZE, DPI), the FH reference lines (FH_REF_LINES_NM) and
# the SHG FH grid (LAM_FH_NM) are shared with analyze_undercut_sims.py: set them in analyze_sims_common.py
plt.rcParams["figure.max_open_warning"] = 0  # one open figure per t_LN per plot set (24+) is deliberate; re-runs close them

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
SHOW_INDIVIDUAL_FIGS = False  # sections 6, 6b, 10-12: also display the per-geometry figures (else only saved, with SAVE_FIGS)
# Section 6b: every width poled for this SH wavelength (Delta_k_QPM = 0 at lambda_SH = SH_TRANSFER_FUNC_SEL_WAV, i.e. at
# lambda_FH = 2 x it), one SH transfer-function figure per width in sh_transfer_per_width_SH-<rounded>nm_Lpol<L>mm/
SH_TRANSFER_FUNC_SEL_WAV = 577  # (nm)

# SHG group-velocity mismatch vs. W_wg (section 3b): TE00 fundamental (FH) at this wavelength, TE00 second harmonic (SH)
# at half of it; GVM = 1/v_g2 - 1/v_g1 = (n_g,SH - n_g,FH) / c (2: SH, 1: FH)
GVM_MISMATCH_WAV = 1154  # FH wavelength [nm]
GVM_TE_FRAC_MIN = 0.9    # hollow markers where te_frac < this at the FH or SH (TE/TM anticrossing: n_g uncertain)

# Sum-frequency generation (sections 7-10): TE00(lambda_1) + TE00(lambda_2) -> TE00(lambda_3),
# omega_3 = omega_1 + omega_2 (1/lambda_3 = 1/lambda_1 + 1/lambda_2), Delta_k = k_3 - k_2 - k_1
LAMBDA_2_SFG = 1040          # fixed input wavelength lambda_2 [nm] (in the SFG plot titles)
LAMBDA_1_SFG = (1250, 1350)  # swept input wavelength lambda_1 range [nm] (x-axis of every SFG plot)
LAMBDA_1_QPM_SFG = 1300      # lambda_1 [nm] each SFG device is poled for (Delta_k_QPM = 0; black X); inside LAMBDA_1_SFG
# Widths [nm] to plot SFG transfer functions for, per t_LN [nm] (geometries with TE00 cut off are skipped)
SFG_TF_WIDTHS = {
    200: range(300, 2000 + 1, 100),
    300: range(300, 2000 + 1, 100),
    400: range(300, 2000 + 1, 100),
    500: range(300, 2000 + 1, 100),
    600: range(300, 2000 + 1, 100),
    700: range(300, 2000 + 1, 100),
}
ISOSBESTIC_PTS = [584.0, 570.0, 548.0, 525.0]  # isosbestic points to mark on the transfer plots [nm]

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
                    ("lambda_3 at LAMBDA_1_QPM_SFG", 1 / (1 / LAMBDA_1_QPM_SFG + 1 / LAMBDA_2_SFG)),
                    ("GVM_MISMATCH_WAV", GVM_MISMATCH_WAV), ("its SH wavelength GVM_MISMATCH_WAV / 2", GVM_MISMATCH_WAV / 2),
                    ("SH_TRANSFER_FUNC_SEL_WAV", SH_TRANSFER_FUNC_SEL_WAV),
                    ("its FH wavelength 2 x SH_TRANSFER_FUNC_SEL_WAV", 2 * SH_TRANSFER_FUNC_SEL_WAV)):
    if not LAM_SOLVED_NM[0] <= _lam <= LAM_SOLVED_NM[1]:
        raise ValueError(f"{_name} = {_lam:.1f} nm is outside the solved {LAM_SOLVED_NM[0]}-{LAM_SOLVED_NM[1]} nm range")
_n_steps = (LAM_SOLVED_NM[1] - LAM_SOLVED_NM[0]) / SFG2D_STEP_NM if SFG2D_STEP_NM > 0 else np.nan
if not (np.isfinite(_n_steps) and abs(_n_steps - round(_n_steps)) < 1e-9):
    raise ValueError(f"SFG2D_STEP_NM = {SFG2D_STEP_NM} nm must be positive and divide the solved "
                     f"{LAM_SOLVED_NM[1] - LAM_SOLVED_NM[0]} nm range (e.g. 1, 2, 4, 5)")

#%% Paths (MPBX_SIMS_DIR, in analyze_sims_common.py, depends on the platform)
SWEEP_DIR = os.path.join(MPBX_SIMS_DIR, "tLN200-700_etch200-700_w300-2000_sw70_airclad_11-24-02-29")
if not os.path.isdir(SWEEP_DIR):
    raise FileNotFoundError(f"Sweep folder not found: {SWEEP_DIR}")

# Outputs go next to this script, in local_mode_solve/airclad_sim_results/ (git-ignored)
OUT_DIR = os.path.join(HERE, "airclad_sim_results")

print(f"sweep:   {SWEEP_DIR}\noutputs: {OUT_DIR}")


#%% 1. Geometry table: one row per (t_LN, W_wg), with the paths of that geometry's result files
def load_seams(t_LN_nm, W_wg_nm):
    """Chunk seams of one geometry (read_seams). Columns: lam_um, target, chunk_lo, chunk_hi, dneff, dng."""
    return read_seams(GEOMS.loc[(t_LN_nm, W_wg_nm), "fpath_tracks"])


def load_tracks(t_LN_nm, W_wg_nm, target="TE00", stitch=None):
    """
    Tracked mode branch `target` (TE00, TM00, TE10, ...; None = all) of one geometry, sorted by wavelength (read_tracks).
    A row exists only where that mode is guided, so the branch ends at its cutoff.
    stitch (default STITCH_SEAMS): make n_eff and n_g continuous across the solver's chunk seams (stitch_chunks).
    Columns: target, lam_um, lam_nm, chunk, mode, neff, ng, te_frac, edge_frac, flags (+ neff_offset, ng_offset).
    """
    return read_tracks(GEOMS.loc[(t_LN_nm, W_wg_nm), "fpath_tracks"], target, STITCH_SEAMS if stitch is None else stitch)


def load_modes(t_LN_nm, W_wg_nm):
    """Every solved mode of one geometry: one row per (lambda, mode), modes ranked by descending n_eff."""
    return read_modes(GEOMS.loc[(t_LN_nm, W_wg_nm), "fpath_modes"])


# One row per (t_LN, W_wg): etch_depth_nm, sidewall_deg, t_clad_nm and the result-file paths (build_geometry_table)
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
# FH grid: LAM_FH_NM (800-2000 nm, 1 nm steps; lambda_SH = lambda_FH / 2 spans 400-1000 nm), in analyze_sims_common.py
# Delta_k of one geometry: delta_k_TE00 (Hermite n_eff interpolation honouring the solver's n_g), ibid.
TABLE_STEP_NM = 10  # FH step of the saved Delta_k table [nm]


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
# flat_points (analyze_sims_common.py): every zero of dDelta_k/dlambda_SH (group-velocity matching) is a flat point
# (red X); the best (black X) is the zero with the smallest curvature, i.e. the widest SHG bandwidth. A curve with no
# zero (Delta_k monotonic) has one flat point: its smallest |dDelta_k/dlambda_SH|.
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
    return sweep_colors(W_WG_NM, widths, plt.cm.viridis)


def plot_delta_k(dk_t, flat_t, t_LN_nm, x_col="lam_FH_nm", setup_axes=None, title=None):
    """
    Delta_k(lambda_FH) for every W_wg of one t_LN, with SH wavelength (top) and poling period (right) axes.
    Flat points (flat_t, from flat_points) are marked with an X: red for every one, black for each curve's best.
    For other processes (SFG): x_col = the x-axis column of dk_t / flat_t, setup_axes(ax) = its wavelength axes
    (default setup_wavelength_axes), title = the figure title. Widths with no valid Delta_k (cut off) are left out.
    """
    title = rf"$t_{{LN}}$ = {t_LN_nm} nm, airclad" if title is None else title
    return plot_delta_k_curves(dk_t, flat_t, "W_wg_nm", width_colors(dk_t["W_wg_nm"].unique()), r"$W_{wg}$ (nm)",
                               title, x_col=x_col, setup_axes=setup_axes)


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


#%% 3b. SHG group-velocity mismatch at lambda_FH = GVM_MISMATCH_WAV vs. W_wg: one figure per t_LN
# GVM = 1/v_g,SH - 1/v_g,FH = (n_g,SH - n_g,FH) / c, TE00 FH at GVM_MISMATCH_WAV and TE00 SH at half of it (gvm_shg,
# analyze_sims_common.py). n_g is the solver's group index (material dispersion included), spline-interpolated between
# solved wavelengths, as in delta_k_TE00: GVM = 0 exactly where dDelta_k/dlambda = 0, i.e. at a flat point (section 2b).


def gvm_table(fh_nm):
    """
    GVM of every geometry at FH wavelength fh_nm (gvm_shg): t_LN_nm, W_wg_nm, lam_FH_nm, lam_SH_nm, ng_FH, ng_SH,
    dng = n_g,SH - n_g,FH, gvm_fs_per_mm = dng / c, te_frac_min (smaller te_frac of the solved points bracketing the FH
    and the SH: below GVM_TE_FRAC_MIN, a TE/TM anticrossing makes n_g uncertain). NaN where TE00 is cut off at the FH.
    """
    return pd.DataFrame([{"t_LN_nm": t, "W_wg_nm": W, **gvm_shg(load_tracks(t, W, "TE00"), fh_nm)} for t, W in GEOMS.index])


def plot_gvm(gvm_t, t_LN_nm):
    """
    GVM vs. W_wg of one t_LN (gvm_t: its gvm_table rows), with n_g,SH - n_g,FH on the right axis and the GVM = 0
    (group-velocity matched) line. Hollow markers: TE/TM anticrossing at the FH or SH (te_frac < GVM_TE_FRAC_MIN).
    """
    fig, ax = plt.subplots(figsize=FIGSIZE, tight_layout=True)
    W, gvm = gvm_t["W_wg_nm"].to_numpy(), gvm_t["gvm_fs_per_mm"].to_numpy()
    hybrid = gvm_t["te_frac_min"].to_numpy() < GVM_TE_FRAC_MIN
    ax.plot(W, gvm, "-", color="C0", lw=2, zorder=2)  # NaN (TE00 cut off) breaks the line
    ax.plot(W[~hybrid], gvm[~hybrid], "o", color="C0", ms=8, zorder=3, label="TE00 FH, TE00 SH")
    if (hybrid & np.isfinite(gvm)).any():
        ax.plot(W[hybrid], gvm[hybrid], "o", mfc="w", mec="C0", mew=2, ms=8, zorder=3,
                label=f"TE/TM anticrossing at FH or SH\n(te_frac < {GVM_TE_FRAC_MIN:g}: $n_g$ uncertain)")
    ax.axhline(0, color="k", ls="--", lw=1, alpha=0.7, label=r"GVM = 0: group-velocity matched")
    step = W_WG_NM[1] - W_WG_NM[0]
    ax.set_xlim(W_WG_NM[0] - step / 2, W_WG_NM[-1] + step / 2)
    ax.set_xticks(W_WG_NM)
    ax.set_xlabel(r"$W_{wg}$ (nm)", fontsize=LABEL_FS)
    ax.set_ylabel(r"GVM $= 1/v_{g,SH} - 1/v_{g,FH}$ (fs/mm)", fontsize=LABEL_FS)
    ax.tick_params(labelsize=TICK_FS)
    ax.grid(True, which="major", axis="both", color="k", alpha=0.5)
    cut = W[np.isnan(gvm)]
    ax.set_title(rf"$t_{{LN}}$ = {t_LN_nm} nm, airclad: TE00 SHG group-velocity mismatch at $\lambda_{{FH}}$ = "
                 rf"{GVM_MISMATCH_WAV:g} nm ($\lambda_{{SH}}$ = {GVM_MISMATCH_WAV / 2:g} nm)"
                 + (f"\nno point at $W_{{wg}}$ = {', '.join(f'{w:g}' for w in cut)} nm: TE00 cut off" if cut.size else ""),
                 fontsize=TITLE_FS)
    ax_n = ax.secondary_yaxis("right", functions=(lambda g: g * C_UM_PER_FS / 1e3, lambda d: d / C_UM_PER_FS * 1e3))
    ax_n.set_ylabel(r"$n_{g,SH} - n_{g,FH}$", fontsize=LABEL_FS)
    ax_n.tick_params(labelsize=TICK_FS)
    ax.legend(fontsize=LEGEND_FS, loc="center left", bbox_to_anchor=(1.1, 0.5))
    return fig, ax


GVM = gvm_table(GVM_MISMATCH_WAV)
GVM_SETTINGS = (GVM_MISMATCH_WAV, STITCH_SEAMS)  # what GVM was computed with
print(f"GVM = 1/v_g,SH - 1/v_g,FH [fs/mm], TE00 FH at {GVM_MISMATCH_WAV:g} nm, TE00 SH at {GVM_MISMATCH_WAV / 2:g} nm "
      "(NaN: TE00 cut off):")
print(GVM.pivot(index="t_LN_nm", columns="W_wg_nm", values="gvm_fs_per_mm").round(0).to_string())
_hyb = GVM[(GVM["te_frac_min"] < GVM_TE_FRAC_MIN) & GVM["gvm_fs_per_mm"].notna()]
if len(_hyb):
    print(f"TE/TM anticrossing at the FH or SH (te_frac < {GVM_TE_FRAC_MIN:g}, hollow markers) for (t_LN, W_wg):",
          list(_hyb[["t_LN_nm", "W_wg_nm"]].itertuples(index=False, name=None)))

for _fig in globals().get("GVM_FIGS", {}).values():  # re-running this cell: close the previous run's figures
    plt.close(_fig)
GVM_FIGS = {}
for t_LN, gvm_t in GVM.groupby("t_LN_nm"):
    fig, ax = plot_gvm(gvm_t, t_LN)
    GVM_FIGS[t_LN] = fig
    if SAVE_FIGS:
        os.makedirs(OUT_DIR, exist_ok=True)
        fig.savefig(os.path.join(OUT_DIR, f"gvm_TE00_SHG_FH{GVM_MISMATCH_WAV:g}nm_tLN{t_LN}nm_airclad.svg"), dpi=DPI,
                    transparent=True)
plt.show()
if SAVE_FIGS:
    print(f"saved {len(GVM_FIGS)} GVM figures to {OUT_DIR}")
if SAVE_TABLES:
    os.makedirs(OUT_DIR, exist_ok=True)
    GVM.to_csv(os.path.join(OUT_DIR, f"gvm_TE00_SHG_FH{GVM_MISMATCH_WAV:g}nm_airclad.csv"), index=False,
               float_format="%.8g")
    print(f"saved gvm_TE00_SHG_FH{GVM_MISMATCH_WAV:g}nm_airclad.csv ({len(GVM)} rows) to {OUT_DIR}")


#%% 4. SH transfer function sinc^2(Delta_k_QPM L_pol / 2) of devices poled at the flat points
# Fine-grid settings of the transfer functions (TF_X_MAX, TF_PHASE_STEP) and qpm_transfer / sh_transfer:
# analyze_sims_common.py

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
    print("WARNING: some peaks have < 20 samples across their FWHM: lower TF_PHASE_STEP (analyze_sims_common.py)")
if DEVICES["fwhm_FH_nm"].isna().any():
    print("NOTE: NaN FWHM = the main lobe runs off the 800-2000 nm range or into the TE00 cutoff")


def plot_transfer(dev_t, curves_t, x_col, setup_axes, bounds, ylabel, title, fwhm_col=None, fwhm_label="", xlim=None):
    """
    QPM transfer functions of some devices (dev_t: device-table rows, with W_wg_nm, x_point, period_um; curves_t: their
    curves, with x_col and transfer), colored by width (plot_transfer_curves). Solid: poled for a black X; dashed: poled
    for a red X. Legend: width and poling period. setup_axes(ax[, xlim, step]): the wavelength axes; bounds: the full x
    range [nm]. xlim: zoom to this range, widened to round ticks (1/2/5 x 10^n nm steps) inside bounds. fwhm_col: add a
    second title line with each device's FWHM (keyed by Lambda if several), labelled 'FWHM (fwhm_label)'.
    """
    return plot_transfer_curves(dev_t, curves_t, x_col, setup_axes, bounds, ylabel, title, "W_wg_nm",
                                width_colors(dev_t["W_wg_nm"].unique()),  # same color per width as in the Delta_k figures
                                r"$W_{wg}$ (nm)", fwhm_col=fwhm_col, fwhm_label=fwhm_label, xlim=xlim)


def plot_sh_transfer(dev_t, curves_t, t_LN_nm, W_wg_nm=None, xlim=None, qpm_sh_nm=None):
    """
    SH transfer functions of the devices of one t_LN (dev_t: DEVICES rows; curves_t: their TF_CURVES), with the SH
    wavelength twin axis. Solid: poled for the black X; dashed: poled for a red X. Legend: width and poling period.
    W_wg_nm: put the width in the title, plus a line with the FWHM(s) in SH wavelength (one-width figures). xlim: zoom
    to this FH range [nm], widened to round FH ticks (the SH ticks are half of them, so both axes stay aligned).
    Default: 800-2000 nm. qpm_sh_nm: the SH wavelength the devices are poled for, added to the title (section 6b).
    """
    width = "" if W_wg_nm is None else rf"$W_{{wg}}$ = {W_wg_nm} nm, "
    qpm = "" if qpm_sh_nm is None else rf", QPM at $\lambda_{{SH}}$ = {qpm_sh_nm:g} nm"
    return plot_transfer(dev_t, curves_t, "lam_FH_nm", setup_wavelength_axes, (LAM_FH_NM[0], LAM_FH_NM[-1]),
                         r"SH transfer function $\mathrm{sinc}^2(\Delta k_{QPM} L_{pol}/2)$",
                         rf"$t_{{LN}}$ = {t_LN_nm} nm, {width}airclad, $L_{{pol}}$ = {L_POL_MM:g} mm{qpm}",
                         fwhm_col=None if W_wg_nm is None else "fwhm_SH_nm", fwhm_label="SH", xlim=xlim)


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
# zoom_window (analyze_sims_common.py): the main lobes plus ZOOM_MARGIN_FWHM = 2 FWHMs on each side

if DEV_SETTINGS != (L_POL_MM, STITCH_SEAMS):
    raise RuntimeError("L_POL_MM or STITCH_SEAMS changed since section 4 computed the devices: re-run section 4 first")
for _fig in globals().get("IND_FIGS", {}).values():  # re-running this cell: close the previous run's figures
    plt.close(_fig)
IND_FIGS = {}
IND_DIR = os.path.join(OUT_DIR, f"sh_transfer_per_width_flattestDeltaKpts_Lpol{L_POL_MM:g}mm")  # a tLN<t>nm subfolder per t_LN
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


#%% 6b. Every width poled for lambda_SH = SH_TRANSFER_FUNC_SEL_WAV: SH transfer function zoomed to its peak, per t_LN
# The poling period Lambda = 2 pi / Delta_k(lambda_FH = 2 x SH_TRANSFER_FUNC_SEL_WAV) zeroes Delta_k_QPM there, and
# T = sinc^2(Delta_k_QPM L_pol / 2) (sh_transfer, as in section 4, with that point in place of a flat point).
# Every simulated width, except where TE00 is cut off at the FH or SH. Same figures as section 6.
SEL_FH_NM = 2 * SH_TRANSFER_FUNC_SEL_WAV
SEL_TAG = f"SH-{int(np.floor(SH_TRANSFER_FUNC_SEL_WAV + 0.5))}nm"  # SH wavelength rounded to the nearest nm
sel_rows, SEL_CURVES, sel_skipped = [], [], []  # SEL_CURVES[i]: the transfer function of SEL_DEVICES row i
for t_LN, W in GEOMS.index:
    te00 = load_tracks(t_LN, W, "TE00")
    design = delta_k_TE00(te00, [SEL_FH_NM]).iloc[0]  # lam_FH_nm, delta_k_rad_per_um, period_um at the design point
    if not np.isfinite(design["delta_k_rad_per_um"]):
        sel_skipped.append((t_LN, W))
        continue
    curve, info = sh_transfer(te00, DK[(DK["t_LN_nm"] == t_LN) & (DK["W_wg_nm"] == W)], design, L_POL_UM)
    te_min = min(te_frac_nodes_min(te00, SEL_FH_NM), te_frac_nodes_min(te00, SEL_FH_NM / 2))
    sel_rows.append({"t_LN_nm": t_LN, "W_wg_nm": W, "x_point": "black", **info, "te_frac_min_nodes": float(te_min)})
    SEL_CURVES.append(curve)
if not sel_rows:
    raise ValueError(f"TE00 is cut off at lambda_FH = {SEL_FH_NM:g} nm in every geometry: nothing for section 6b")
SEL_DEVICES = pd.DataFrame(sel_rows)

print(f"poled for lambda_SH = {SH_TRANSFER_FUNC_SEL_WAV:g} nm (lambda_FH = {SEL_FH_NM:g} nm), L_pol = {L_POL_MM:g} mm: "
      f"{len(SEL_DEVICES)} devices" + (f"; skipped (TE00 cut off): {sel_skipped}" if sel_skipped else ""))
print("\npoling period [um]:")
print(SEL_DEVICES.pivot(index="t_LN_nm", columns="W_wg_nm", values="period_um").round(3).to_string())
print("\nFWHM in SH wavelength [nm] (NaN: the main lobe runs off the 400-1000 nm SH range or into the TE00 cutoff):")
print(SEL_DEVICES.pivot(index="t_LN_nm", columns="W_wg_nm", values="fwhm_SH_nm").round(3).to_string())
if (SEL_DEVICES["samples_per_fwhm"] < 20).any():
    print("WARNING: some peaks have < 20 samples across their FWHM: lower TF_PHASE_STEP (analyze_sims_common.py)")
_multi = SEL_DEVICES[SEL_DEVICES["n_lobes_above_half"] > 1]
if len(_multi):
    print(f"NOTE: {len(_multi)} devices also phase-match other wavelengths (n_lobes_above_half > 1; the zoomed figures show "
          f"only the main lobe): {list(_multi[['t_LN_nm', 'W_wg_nm']].itertuples(index=False, name=None))}")
_hybrid = SEL_DEVICES[SEL_DEVICES["te_frac_min_nodes"] < GVM_TE_FRAC_MIN]
if len(_hybrid):
    print(f"NOTE: TE00 is on a TE/TM anticrossing at the FH or SH (te_frac < {GVM_TE_FRAC_MIN:g}) for these devices, so "
          f"their transfer function is uncertain: {list(_hybrid[['t_LN_nm', 'W_wg_nm']].itertuples(index=False, name=None))}")

for _fig in globals().get("SEL_FIGS", {}).values():  # re-running this cell: close the previous run's figures
    plt.close(_fig)
SEL_FIGS = {}
SEL_DIR = os.path.join(OUT_DIR, f"sh_transfer_per_width_{SEL_TAG}_Lpol{L_POL_MM:g}mm")  # a tLN<t>nm subfolder per t_LN
if not (SAVE_FIGS or SHOW_INDIVIDUAL_FIGS):
    print("section 6b: SAVE_FIGS and SHOW_INDIVIDUAL_FIGS are both False, so no per-width figures were made")
else:
    for i, dev in SEL_DEVICES.iterrows():
        t_LN, W = dev["t_LN_nm"], dev["W_wg_nm"]
        dev_w = SEL_DEVICES.loc[[i]]
        fig, ax = plot_sh_transfer(dev_w, [SEL_CURVES[i]], t_LN, W_wg_nm=W, xlim=zoom_window(dev_w),
                                   qpm_sh_nm=SH_TRANSFER_FUNC_SEL_WAV)
        if SAVE_FIGS:
            sub_dir = os.path.join(SEL_DIR, f"tLN{t_LN}nm")
            os.makedirs(sub_dir, exist_ok=True)
            fig.savefig(os.path.join(sub_dir, f"sh_transfer_TE00_SHG_tLN{t_LN}nm_W{W}nm_{SEL_TAG}_Lpol{L_POL_MM:g}mm_"
                                              "airclad.svg"), dpi=DPI, transparent=True)
        if SHOW_INDIVIDUAL_FIGS:
            SEL_FIGS[(t_LN, W)] = fig
        else:
            plt.close(fig)
    if SHOW_INDIVIDUAL_FIGS:
        plt.show()
    if SAVE_FIGS:
        print(f"saved {len(SEL_DEVICES)} per-width SH transfer-function figures to {SEL_DIR}{os.sep}tLN<t_LN>nm")
if SAVE_TABLES:
    os.makedirs(OUT_DIR, exist_ok=True)
    _name = f"sh_transfer_devices_{SEL_TAG}_Lpol{L_POL_MM:g}mm_airclad.csv"
    SEL_DEVICES.to_csv(os.path.join(OUT_DIR, _name), index=False, float_format="%.8g")
    print(f"saved {_name} ({len(SEL_DEVICES)} rows) to {OUT_DIR}")


#%% 7. SFG: Delta_k(lambda_1) = k_3 - k_2 - k_1 (TE00 + TE00 -> TE00) for every geometry, lambda_2 fixed
SFG_STEP_NM = 0.1  # lambda_1 grid step [nm]
if LAMBDA_1_SFG[1] - LAMBDA_1_SFG[0] < 2 * SFG_STEP_NM:
    raise ValueError(f"LAMBDA_1_SFG = {LAMBDA_1_SFG} nm: the range must be at least {2 * SFG_STEP_NM:g} nm wide")
LAM1_SFG_NM = np.linspace(LAMBDA_1_SFG[0], LAMBDA_1_SFG[1],
                          int(round((LAMBDA_1_SFG[1] - LAMBDA_1_SFG[0]) / SFG_STEP_NM)) + 1)
# lam3_sfg(lambda_1, lambda_2): the SFG output wavelength; delta_k_SFG(te00, lambda_1 grid, lambda_2): Delta_k with
# lambda_2 fixed (Hermite n_eff interpolation as delta_k_TE00): analyze_sfg_common.py


def _sfg_settings():
    """The constants sections 7-10 depend on: sections 8-10 refuse to run on data computed with different ones."""
    return LAMBDA_2_SFG, tuple(LAMBDA_1_SFG), LAMBDA_1_QPM_SFG, SFG_STEP_NM, STITCH_SEAMS


def _check_sfg_settings(computed, now, rerun):
    """Raise if a cell would mix results computed with other SFG constants (cells re-run out of order)."""
    if computed != now:
        raise RuntimeError(f"SFG constants changed since the SFG data were computed: re-run {rerun} first")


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
      f"{lam3_sfg(LAMBDA_1_SFG[0], LAMBDA_2_SFG):.1f}-{lam3_sfg(LAMBDA_1_SFG[1], LAMBDA_2_SFG):.1f} nm; QPM design "
      f"lambda_1 = {LAMBDA_1_QPM_SFG:g} nm (lambda_3 = {lam3_sfg(LAMBDA_1_QPM_SFG, LAMBDA_2_SFG):.1f} nm)")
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
def setup_lam1_axes(ax, xlim=None, step=None):
    """
    lambda_1 x-axis (default: LAMBDA_1_SFG, round ticks of 1/2/5 x 10^n nm, or every step nm) with the SFG output
    wavelength lambda_3 twin axis on top for lambda_2 = LAMBDA_2_SFG (setup_sfg_axes, analyze_sfg_common.py).
    """
    return setup_sfg_axes(ax, LAMBDA_1_SFG if xlim is None else xlim, LAMBDA_2_SFG, step)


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
    fig, ax = plot_delta_k(dk_t, design_t, t_LN, x_col="lam1_nm", setup_axes=setup_lam1_axes, title=sfg_title(t_LN))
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
    curve = pd.DataFrame({"lam1_nm": lam, "lam3_nm": lam3_sfg(lam, LAMBDA_2_SFG), "dk_qpm_rad_per_um": dk_qpm,
                          "transfer": transfer})
    info = {"lam0_lam1_nm": lam0, "lam0_lam3_nm": float(lam3_sfg(lam0, LAMBDA_2_SFG)), "delta_k0_rad_per_um": dk0,
            "period_um": design_pt["period_um"], "fwhm_lam1_nm": q["fwhm_nm"],
            "fwhm_lam3_nm": float(lam3_sfg(q["lobe_hi_nm"], LAMBDA_2_SFG) - lam3_sfg(q["lobe_lo_nm"], LAMBDA_2_SFG)),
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
    print("WARNING: some SFG peaks have < 20 samples across their FWHM: lower TF_PHASE_STEP (analyze_sims_common.py)")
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
    return plot_transfer(dev_t, curves_t, "lam1_nm", setup_lam1_axes, LAMBDA_1_SFG,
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
# The maps (sfg2d_maps), their 2D flat points (sfg2d_flat_points: grad Delta_k = 0, with the edge / anticrossing care
# set by the SFG2D_* constants above) and the map plot (plot_sfg2d_map) are in analyze_sfg_common.py


def sfg2d_geometry_dir(t_LN_nm, W_wg_nm):
    """The output subfolder of one geometry's 2D-SFG figures."""
    return os.path.join(SFG2D_DIR, f"tLN{t_LN_nm}nm", f"W{W_wg_nm}nm")


for _fig in globals().get("SFG2D_MAP_FIGS", {}).values():  # re-running this cell: close the previous run's figures
    plt.close(_fig)
SFG2D_MAP_FIGS = {}
flat2d_rows, flat2d_dropped = [], []
for t_LN, W in GEOMS.index:
    te00 = load_tracks(t_LN, W, "TE00")
    maps2d = sfg2d_maps(te00, LAM2D_NM)
    flat2d = sfg2d_flat_points(te00, maps2d, SFG2D_EDGE_MARGIN_NM, SFG2D_TE_FRAC_MIN, SFG2D_NG_GAP_MAX,
                               FLAT2D_MERGE_NM, FLAT2D_GRAD_TOL)
    flat2d_dropped += [(t_LN, W, *p) for p in flat2d.attrs.get("dropped", [])]
    flat2d_rows.append(flat2d.assign(t_LN_nm=t_LN, W_wg_nm=W))
    if SAVE_FIGS or SHOW_INDIVIDUAL_FIGS:
        fig, ax = plot_sfg2d_map(maps2d, flat2d, rf"$t_{{LN}}$ = {t_LN} nm, $W_{{wg}}$ = {W} nm, airclad")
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
# sfg2d_transfer (the shorter wavelength fixed, the longer one tuned over LAM2D_TF_NM) and plot_sfg2d_transfer (zoomed to
# the peak, grey bands where a wave is on a TE/TM anticrossing): analyze_sfg_common.py

if SFG2D_SETTINGS != (SFG2D_STEP_NM, SFG2D_EDGE_MARGIN_NM, SFG2D_TE_FRAC_MIN, SFG2D_NG_GAP_MAX, STITCH_SEAMS):
    raise RuntimeError("2D-SFG constants changed since section 11 found the flat points: re-run section 11 first")
for _fig in globals().get("SFG2D_TF_FIGS", {}).values():  # re-running this cell: close the previous run's figures
    plt.close(_fig)
SFG2D_TF_FIGS = {}
sfg2d_rows, SFG2D_CURVES = [], []
for _, fp in SFG2D_FLAT.iterrows():
    curve, info = sfg2d_transfer(load_tracks(fp["t_LN_nm"], fp["W_wg_nm"], "TE00"), fp, L_POL_UM, LAM2D_TF_NM,
                                 SFG2D_TE_FRAC_MIN, SFG2D_NG_GAP_MAX)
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
        print("WARNING: some 2D-SFG peaks have < 20 samples across their FWHM: lower TF_PHASE_STEP (analyze_sims_common.py)")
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
        stale = glob.glob(os.path.join(glob.escape(SFG2D_DIR), "tLN*nm", "W*nm",
                                       f"sfg2d_transfer_TE00_tLN*nm_W*nm_fixed-*nm_Lpol{L_POL_MM:g}mm_airclad.svg"))
        for f in stale:
            os.remove(f)
        if stale:
            print(f"removed {len(stale)} 2D-SFG transfer plots (L_pol = {L_POL_MM:g} mm) from an earlier run before saving")
    for i, dev in SFG2D_DEVICES.iterrows():
        t_LN, W = dev["t_LN_nm"], dev["W_wg_nm"]
        fig, ax = plot_sfg2d_transfer(SFG2D_DEVICES.loc[[i]], SFG2D_CURVES[i],
                                      rf"$t_{{LN}}$ = {t_LN} nm, $W_{{wg}}$ = {W} nm, airclad", L_POL_MM, width_colors([W]))
        if SAVE_FIGS:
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
