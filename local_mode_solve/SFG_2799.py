"""
Sum-frequency generation (SFG) in one waveguide geometry of the Praevium 2799 sweep (MPBX), chosen by T_LN_NM and
W_WG_NM below:
    1. the sweep's geometry table, indexed by (t_LN, W_wg), and this geometry's solved modes and tracked mode branches
    2. the waveguide dispersion of every tracked mode: n_eff and n_g vs. wavelength
    3. TE00(lambda_1) + TE00(lambda_2) -> TE00(lambda_3) SFG with lambda_1 and lambda_2 both free: the output wavelength
       lambda_3, the phase mismatch Delta_k(lambda_1, lambda_2), its 2D flat points, and the Delta_k map with
       poling-period contours (labelled every PERIOD_LABEL_STEP_UM, unlabelled every PERIOD_FINE_STEP_UM in between)
    4. the tables (SAVE_TABLES)
    5. SFG transfer functions sinc^2(Delta_k_QPM L_pol / 2) of devices poled at the 2D flat points (if there are any)
    6. a fixed device (poling period POLING_PERIOD_SWP_UM) with lambda_2 stepped over LAMBDA_2_SWP and lambda_1 tuned over
       LAMBDA_1_SWP: lambda_3, Delta_k and the transfer function sinc^2(Delta_k_QPM L_pol / 2) vs. lambda_3, one curve
       per lambda_2

Sweep: t_LN = 380-410 nm (2 nm steps), fully etched (etch depth = t_LN), W_wg = 1300-1900 nm (50 nm steps), 70 deg
sidewall (from horizontal), planar SiO2 cladding 1350 nm above the ridge top. LN index: the NanoLN Die 2_1 VASE model
(the Matsuda MgO:LN model with perturbed coefficients; the sweep's README.txt). Each geometry was solved at
lambda = 400-2000 nm in 10 nm steps.

Outputs (SAVE_FIGS / SAVE_TABLES) go to local_mode_solve/sfg_2799_results/tLN<t>nm_W<W>nm/ (git-ignored).

Run it cell by cell (#%%) in VS Code / Spyder, or top to bottom: `python SFG_2799.py`. For another geometry, change
T_LN_NM and W_WG_NM and re-run from the top.

Units: lengths in nm unless a name says _um; wavenumbers and Delta_k in rad/um; poling period in um.
SFG: omega_3 = omega_1 + omega_2 (1/lambda_3 = 1/lambda_1 + 1/lambda_2), Delta_k = k_3 - k_2 - k_1, first-order QPM
poling period Lambda = 2 pi / Delta_k (same convention as analyze_airclad_sims.py). Helpers: analyze_sims_common.py
(sweep loading, mode tracks and their dispersion plots, plot formatting) and analyze_sfg_common.py (SFG phase mismatch,
2D maps and their flat points, transfer functions, SFG plots), shared with analyze_airclad_sims.py.
"""
#%% Imports and constants
import glob
import importlib
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# This script's folder, local_mode_solve/: it holds the shared helper modules and the outputs.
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
from analyze_sims_common import (DPI, FH_REF_LINES_NM, MPBX_SIMS_DIR, build_geometry_table, plot_tracked_modes,
                                 read_modes, read_tracks, sweep_colors, te00_interpolants)
from analyze_sfg_common import (plot_sfg2d_map, plot_sfg2d_transfer, plot_sfg_sweep_transfer, sfg2d_flat_points,
                                sfg2d_maps, sfg2d_transfer, sfg_arrays, sfg_sweep_transfers)
from qpm_tools import SWEEP_NANOLN_20C

# Geometry to analyze [nm]: t_LN = 380-410 nm in 2 nm steps, W_wg = 1300-1900 nm in 50 nm steps
T_LN_NM = 400
W_WG_NM = 1600

SAVE_FIGS = True    # True: write each figure as .svg into the geometry's output folder
SAVE_TABLES = False  # True: write the mode tracks, the 2D Delta_k table, the 2D flat points and devices as .csv there

# Plot formatting (LABEL_FS, TITLE_FS, LEGEND_FS, TICK_FS, FIGSIZE, DPI, MODE_COLORS) and the reference lines
# (FH_REF_LINES_NM) are shared with the other analysis scripts: set them in analyze_sims_common.py

# Each geometry was solved in wavelength chunks on different grids (seams at 600 / 1000 / 1300 / 1700 nm), which
# disagree slightly at the seams. True: offset each chunk so n_eff and n_g are continuous (stitch_chunks).
STITCH_SEAMS = True

# Dispersion plots (section 2)
LAM_PLOT_NM = (400, 2000)  # wavelength range [nm]
HYBRID_MIN = 0.1           # hollow circles where min(te_frac, 1 - te_frac) >= this (a TE/TM mix: anticrossing); None: off

# 2D SFG (sections 3-5): lambda_1 and lambda_2 both free over the solved wavelengths, all three waves TE00
SFG2D_STEP_NM = 2            # grid step of the Delta_k(lambda_1, lambda_2) map [nm]; must divide the solved range
SFG2D_EDGE_MARGIN_NM = 10    # 2D flat points must be this far from every edge (solved range, lambda_3 limit, cutoff)
SFG2D_TE_FRAC_MIN = 0.9      # ... and not on a TE/TM anticrossing: te_frac >= this at all three waves
SFG2D_NG_GAP_MAX = 0.02      # ... and no under-resolved feature: |chord n_g - solver n_g| <= this in each wave's interval
FLAT2D_MERGE_NM = 20         # flat cells closer than this belong to one flat region
FLAT2D_GRAD_TOL = 1e-7       # [rad/um per nm] a refined point counts as stationary only if |grad Delta_k| < this
PERIOD_LABEL_STEP_UM = 0.5   # map contours at the poling periods that are multiples of this [um], labelled
PERIOD_FINE_STEP_UM = 0.1    # thinner, unlabelled map contours at the multiples of this in between [um]; None: none
SFG2D_TABLE_STEP_NM = 10     # (lambda_1, lambda_2) grid step of the saved Delta_k table [nm] (SAVE_TABLES)

# 2D-SFG transfer functions (section 5)
L_POL_MM = 0.4             # poled length of the device [mm] (sections 5 and 6)
L_POL_UM = L_POL_MM * 1e3
SFG2D_TF_STEP_NM = 0.1   # coarse grid of the tuned wavelength [nm] (refined where the transfer function is non-zero)

# SFG sweep of one device (section 6): lambda_2 stepped, lambda_1 tuned, TE00 + TE00 -> TE00
LAMBDA_2_SWP = np.arange(1250, 1350 + 10 / 2, 10)       # lambda_2 values, one curve each [nm]
# LAMBDA_2_SWP = np.arange(1000, 1100 + 5/2.0, 5.0)
LAMBDA_1_SWP = np.arange(1000, 1100 + 0.5 / 2.0, 0.5)   # lambda_1 grid [nm] (refined where the curves are non-zero)
POLING_PERIOD_SWP_UM = 2.860  # poling period of the device [um] (2.849: phase-matches 1050 + 1300 nm at 400 nm / 1.6 um)
ISOSBESTIC_PTS = [584.0, 570.0, 548.0, 525.0]  # isosbestic points to mark on the transfer plots [nm]

#%% Paths (MPBX_SIMS_DIR, in analyze_sims_common.py, depends on the platform: macOS or Windows)
# SWEEP_DIR = os.path.join(MPBX_SIMS_DIR, "tLN380-410_etch380-410_w1300-1900_sw70_clad1350nmSiO2_VASE-unproc_11-22-2026")
SWEEP_DIR = os.path.join(MPBX_SIMS_DIR, SWEEP_NANOLN_20C)
if not os.path.isdir(SWEEP_DIR):
    raise FileNotFoundError(f"Sweep folder not found: {SWEEP_DIR}")

# Outputs go next to this script, in local_mode_solve/sfg_2799_results/ (git-ignored), one subfolder per geometry
OUT_ROOT = os.path.join(HERE, "sfg_2799_results")

print(f"sweep:   {SWEEP_DIR}\noutputs: {OUT_ROOT}")


#%% 1. Geometry table (one row per (t_LN, W_wg)), and this geometry's solved modes and tracked mode branches
# One row per (t_LN, W_wg): etch_depth_nm, sidewall_deg, t_clad_nm and the result-file paths (build_geometry_table)
GEOMS = build_geometry_table(SWEEP_DIR)
T_LN_ALL = GEOMS.index.unique("t_LN_nm").to_numpy()
W_WG_ALL = GEOMS.index.unique("W_wg_nm").to_numpy()
print(f"{len(GEOMS)} geometries: t_LN = {T_LN_ALL.min()}-{T_LN_ALL.max()} nm ({len(T_LN_ALL)} values), "
      f"W_wg = {W_WG_ALL.min()}-{W_WG_ALL.max()} nm ({len(W_WG_ALL)} values)")
if (T_LN_NM, W_WG_NM) not in GEOMS.index:
    raise KeyError(f"No geometry t_LN = {T_LN_NM} nm, W_wg = {W_WG_NM} nm in the sweep: t_LN = {T_LN_ALL.tolist()} nm, "
                   f"W_wg = {W_WG_ALL.tolist()} nm")
GEOM = GEOMS.loc[(T_LN_NM, W_WG_NM)]
T_CLAD_NM = int(GEOM["t_clad_nm"])

# Labels: figure titles, and the file names (GEOM_TAG, CLAD_TAG)
GEOM_LABEL = (rf"$t_{{LN}}$ = {T_LN_NM} nm, $W_{{wg}}$ = {W_WG_NM} nm, "
              + ("airclad" if T_CLAD_NM == 0 else rf"{T_CLAD_NM} nm SiO$_2$ clad"))
GEOM_TAG = f"tLN{T_LN_NM}nm_W{W_WG_NM}nm"
CLAD_TAG = "airclad" if T_CLAD_NM == 0 else f"clad{T_CLAD_NM}nm"
OUT_DIR = os.path.join(OUT_ROOT, GEOM_TAG)

# Every solved mode (one row per (lambda, mode), ranked by descending n_eff), and every tracked branch (TE00, TM00, TE10,
# ...): a branch has a row only where that mode is guided, so it ends at its cutoff (read_tracks)
MODES = read_modes(GEOM["fpath_modes"])
TRACKS = read_tracks(GEOM["fpath_tracks"], target=None, stitch=STITCH_SEAMS)
TE00 = TRACKS[TRACKS["target"] == "TE00"].reset_index(drop=True)
LAM_SOLVED_NM = (int(MODES["lam_nm"].min()), int(MODES["lam_nm"].max()))
LOADED = (T_LN_NM, W_WG_NM, STITCH_SEAMS)  # what MODES / TRACKS / TE00 were loaded with (checked by later sections)


def check_loaded():
    """Raise if a cell would use data loaded for another geometry or stitch setting (cells re-run out of order)."""
    if LOADED != (T_LN_NM, W_WG_NM, STITCH_SEAMS):
        raise RuntimeError("T_LN_NM, W_WG_NM or STITCH_SEAMS changed since section 1 loaded the data: re-run section 1")


print(f"\nthis geometry: t_LN = {T_LN_NM} nm, W_wg = {W_WG_NM} nm, etch depth = {GEOM['etch_depth_nm']} nm, "
      f"sidewall = {GEOM['sidewall_deg']:g} deg, cladding = {T_CLAD_NM} nm SiO2 (0 = air)")
print(f"{len(MODES)} solved modes at {MODES['lam_nm'].nunique()} wavelengths, {LAM_SOLVED_NM[0]}-{LAM_SOLVED_NM[1]} nm")
summary = TRACKS.groupby("target").agg(lam_min_nm=("lam_nm", "min"), lam_max_nm=("lam_nm", "max"),
                                       n_lam=("lam_nm", "size"), te_frac_median=("te_frac", "median"))
if STITCH_SEAMS:
    summary = summary.join(TRACKS.groupby("target")[["neff_offset", "ng_offset"]].agg(lambda s: s.abs().max())
                           .rename(columns=lambda c: f"max_abs_{c}"))
print("tracked mode branches (lam_max_nm < 2000: cut off there):")
print(summary.to_string(float_format=lambda v: f"{v:.2g}"))
_hybrid = TE00[TE00["te_frac"] < SFG2D_TE_FRAC_MIN]
if len(_hybrid):
    print(f"TE00 is a TE/TM mix (te_frac < {SFG2D_TE_FRAC_MIN:g}, an anticrossing) at "
          + ", ".join(f"{l} nm ({f:.2f})" for l, f in zip(_hybrid["lam_nm"], _hybrid["te_frac"]))
          + ": the TE00 interpolation is unreliable next to these wavelengths")

# Example query, e.g. the TM00 dispersion: TRACKS[TRACKS["target"] == "TM00"].plot(x="lam_nm", y="neff")


#%% 2. Waveguide dispersion of every tracked mode: n_eff and n_g vs. wavelength
check_loaded()
for _fig in globals().get("DISP_FIGS", {}).values():  # re-running this cell: close the previous run's figures
    plt.close(_fig)
DISP_FIGS = {}
_title = f"{GEOM_LABEL}: tracked modes" + (" (chunk seams stitched)" if STITCH_SEAMS else "")
for y_col, ylabel in (("neff", r"Effective index $n_{eff}$"), ("ng", r"Group index $n_g$")):
    fig, ax = plot_tracked_modes(TRACKS, y_col, ylabel, _title, xlim=LAM_PLOT_NM, hybrid_min=HYBRID_MIN)
    DISP_FIGS[y_col] = fig
    if SAVE_FIGS:
        os.makedirs(OUT_DIR, exist_ok=True)
        fig.savefig(os.path.join(OUT_DIR, f"dispersion_{y_col}_{GEOM_TAG}_{CLAD_TAG}.svg"), dpi=DPI, transparent=True)
plt.show()
if SAVE_FIGS:
    print(f"saved the n_eff and n_g dispersion figures to {OUT_DIR}")


#%% 3. SFG TE00 + TE00 -> TE00 over (lambda_1, lambda_2): lambda_3, Delta_k = k_3 - k_2 - k_1, 2D flat points, map
check_loaded()
_n_steps = (LAM_SOLVED_NM[1] - LAM_SOLVED_NM[0]) / SFG2D_STEP_NM if SFG2D_STEP_NM > 0 else np.nan
if not (np.isfinite(_n_steps) and abs(_n_steps - round(_n_steps)) < 1e-9):
    raise ValueError(f"SFG2D_STEP_NM = {SFG2D_STEP_NM} nm must be positive and divide the solved "
                     f"{LAM_SOLVED_NM[1] - LAM_SOLVED_NM[0]} nm range (e.g. 1, 2, 4, 5)")
LAM2D_NM = np.arange(LAM_SOLVED_NM[0], LAM_SOLVED_NM[1] + SFG2D_STEP_NM / 2, SFG2D_STEP_NM)  # both map axes [nm]


def sfg2d_settings():
    """The constants the map and its flat points depend on: section 5 refuses to run on ones computed with others."""
    return LOADED, SFG2D_STEP_NM, SFG2D_EDGE_MARGIN_NM, SFG2D_TE_FRAC_MIN, SFG2D_NG_GAP_MAX, FLAT2D_MERGE_NM, FLAT2D_GRAD_TOL


# The map: dict of 2D arrays (rows = lambda_2, columns = lambda_1) with lam3_nm (SFG output wavelength),
# delta_k_rad_per_um, period_um, neff_1/2/3, ng_1/2/3, te_frac_1/2/3 and the slopes (sfg_arrays); NaN where lambda_3 is
# below the shortest solved wavelength or TE00 is cut off at one of the three waves
MAPS = sfg2d_maps(TE00, LAM2D_NM)
FLAT2D = sfg2d_flat_points(TE00, MAPS, SFG2D_EDGE_MARGIN_NM, SFG2D_TE_FRAC_MIN, SFG2D_NG_GAP_MAX, FLAT2D_MERGE_NM,
                           FLAT2D_GRAD_TOL)
SFG2D_SETTINGS = sfg2d_settings()

_valid = np.isfinite(MAPS["delta_k_rad_per_um"])
print(f"2D SFG map: lambda_1, lambda_2 = {LAM2D_NM[0]:g}-{LAM2D_NM[-1]:g} nm in {SFG2D_STEP_NM:g} nm steps, "
      f"{_valid.mean():.0%} of it valid (lambda_3 >= {LAM_SOLVED_NM[0]} nm, TE00 guided at all three waves)")
print(f"lambda_3 = {MAPS['lam3_nm'][_valid].min():.1f}-{MAPS['lam3_nm'][_valid].max():.1f} nm, "
      f"Delta_k = {MAPS['delta_k_rad_per_um'][_valid].min():.3f}-{MAPS['delta_k_rad_per_um'][_valid].max():.3f} rad/um, "
      f"Lambda = {MAPS['period_um'][_valid].min():.3f}-{MAPS['period_um'][_valid].max():.3f} um")

# SFG (and SHG, lambda_1 = lambda_2) of the reference wavelengths FH_REF_LINES_NM
_ref = np.sort(FH_REF_LINES_NM)
_i, _j = np.triu_indices(len(_ref))
_s = sfg_arrays(te00_interpolants(TE00), _ref[_i], _ref[_j])
print("\nSFG of the reference wavelengths (lambda_1 = lambda_2: SHG):")
print(pd.DataFrame({"lam1_nm": _s["lam1_nm"], "lam2_nm": _s["lam2_nm"], "lam3_nm": _s["lam3_nm"],
                    "delta_k_rad_per_um": _s["delta_k_rad_per_um"], "period_um": _s["period_um"],
                    "te_frac_min": np.fmin(np.fmin(_s["te_frac_1"], _s["te_frac_2"]), _s["te_frac_3"])})
      .round({"lam1_nm": 1, "lam2_nm": 1, "lam3_nm": 1, "delta_k_rad_per_um": 4, "period_um": 3, "te_frac_min": 3})
      .to_string(index=False))

if len(FLAT2D):
    print(f"\n{len(FLAT2D)} 2D flat point(s) (grad Delta_k = 0: n_g1 = n_g2 = n_g3), lambda_1 <= lambda_2:")
    print(FLAT2D[["lam1_nm", "lam2_nm", "lam3_nm", "period_um", "te_frac_min", "region_extent_nm", "best"]]
          .round({"lam1_nm": 1, "lam2_nm": 1, "lam3_nm": 1, "period_um": 3, "te_frac_min": 2, "region_extent_nm": 0})
          .to_string(index=False))
    print("(region_extent_nm: size of the connected flat region the point represents; large = an extended flat valley)")
else:
    print("\nno 2D flat point (grad Delta_k = 0) away from the edges and TE/TM anticrossings")
if FLAT2D.attrs.get("dropped"):
    print("NOTE: sign changes without a common zero of grad Delta_k (not flat points), dropped at (lambda_1, lambda_2):",
          FLAT2D.attrs["dropped"])

for _fig in globals().get("MAP_FIGS", {}).values():  # re-running this cell: close the previous run's figures
    plt.close(_fig)
fig, ax = plot_sfg2d_map(MAPS, FLAT2D, GEOM_LABEL, label_step_um=PERIOD_LABEL_STEP_UM, fine_step_um=PERIOD_FINE_STEP_UM)
MAP_FIGS = {"delta_k": fig}
if SAVE_FIGS:
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(os.path.join(OUT_DIR, f"sfg2d_delta_k_TE00_{GEOM_TAG}_{CLAD_TAG}.svg"), dpi=DPI, transparent=True)
    print(f"saved the 2D-SFG Delta_k map to {OUT_DIR}")
plt.show()


#%% 4. Save the tables: mode tracks, Delta_k(lambda_1, lambda_2) on a SFG2D_TABLE_STEP_NM grid, 2D flat points
check_loaded()
if SAVE_TABLES:
    if SFG2D_SETTINGS != sfg2d_settings():  # FLAT2D would be another geometry's or setting's flat points
        raise RuntimeError("2D-SFG constants changed since section 3 found the flat points: re-run section 3 first")
    os.makedirs(OUT_DIR, exist_ok=True)
    tracks_name = f"tracks_{GEOM_TAG}_{CLAD_TAG}.csv"
    TRACKS.to_csv(os.path.join(OUT_DIR, tracks_name), index=False, float_format="%.8g")
    # Every (lambda_1, lambda_2) pair on the table grid (both orders; Delta_k is symmetric), evaluated directly
    _lam = np.arange(LAM_SOLVED_NM[0], LAM_SOLVED_NM[1] + SFG2D_TABLE_STEP_NM / 2, SFG2D_TABLE_STEP_NM)
    _s = sfg_arrays(te00_interpolants(TE00), *np.meshgrid(_lam, _lam))
    sfg2d_table = pd.DataFrame({k: v.ravel() for k, v in _s.items()}).dropna(subset=["delta_k_rad_per_um"])
    table_name = f"sfg2d_delta_k_TE00_{GEOM_TAG}_step{SFG2D_TABLE_STEP_NM:g}nm_{CLAD_TAG}.csv"
    sfg2d_table.to_csv(os.path.join(OUT_DIR, table_name), index=False, float_format="%.8g")
    flat_name = f"sfg2d_flat_points_TE00_{GEOM_TAG}_{CLAD_TAG}.csv"
    FLAT2D.to_csv(os.path.join(OUT_DIR, flat_name), index=False, float_format="%.8g")
    print(f"saved {tracks_name} ({len(TRACKS)} rows), {table_name} ({len(sfg2d_table)} rows) and {flat_name} "
          f"({len(FLAT2D)} rows) to {OUT_DIR}")


#%% 5. 2D-SFG transfer functions at the 2D flat points: the shorter wavelength fixed, the longer one tuned
check_loaded()
if SFG2D_SETTINGS != sfg2d_settings():
    raise RuntimeError("2D-SFG constants changed since section 3 found the flat points: re-run section 3 first")
LAM2D_TF_NM = np.linspace(LAM_SOLVED_NM[0], LAM_SOLVED_NM[1],
                          int(round((LAM_SOLVED_NM[1] - LAM_SOLVED_NM[0]) / SFG2D_TF_STEP_NM)) + 1)

for _fig in globals().get("TF2D_FIGS", {}).values():  # re-running this cell: close the previous run's figures
    plt.close(_fig)
TF2D_FIGS = {}
dev_rows, TF2D_CURVES = [], []  # TF2D_CURVES[i]: the transfer function of DEVICES2D row i
for _, fp in FLAT2D.iterrows():
    curve, info = sfg2d_transfer(TE00, fp, L_POL_UM, LAM2D_TF_NM, SFG2D_TE_FRAC_MIN, SFG2D_NG_GAP_MAX)
    dev_rows.append({"t_LN_nm": T_LN_NM, "W_wg_nm": W_WG_NM, "x_point": "black" if fp["best"] else "red", **info})
    TF2D_CURVES.append(curve)
DEVICES2D = pd.DataFrame(dev_rows)

if SAVE_FIGS:  # this geometry's transfer plots from earlier runs: their fixed wavelengths may differ now (stale)
    _stale = glob.glob(os.path.join(glob.escape(OUT_DIR),
                                    f"sfg2d_transfer_TE00_{GEOM_TAG}_fixed-*nm_Lpol{L_POL_MM:g}mm_{CLAD_TAG}.svg"))
    for _f in _stale:
        os.remove(_f)
    if _stale:
        print(f"removed {len(_stale)} 2D-SFG transfer plots (L_pol = {L_POL_MM:g} mm) from an earlier run")
if len(DEVICES2D):
    print(f"2D SFG, L_pol = {L_POL_MM:g} mm: {len(DEVICES2D)} device(s), one per 2D flat point (shorter wavelength fixed)")
    print(DEVICES2D[["x_point", "lam_fixed_nm", "lam0_long_nm", "lam0_lam3_nm", "period_um", "fwhm_long_nm",
                     "fwhm_lam3_nm", "samples_per_fwhm", "n_lobes_above_half", "main_lobe_reliable"]]
          .round({"lam_fixed_nm": 1, "lam0_long_nm": 1, "lam0_lam3_nm": 1, "period_um": 3, "fwhm_long_nm": 3,
                  "fwhm_lam3_nm": 3, "samples_per_fwhm": 0}).to_string(index=False))
    if (DEVICES2D["samples_per_fwhm"] < 20).any():
        print("WARNING: some peaks have < 20 samples across their FWHM: lower TF_PHASE_STEP (analyze_sims_common.py)")
    _colors = sweep_colors(W_WG_ALL, [W_WG_NM], plt.cm.viridis)  # viridis over this sweep's widths (as airclad does)
    for i, dev in DEVICES2D.iterrows():
        fig, ax = plot_sfg2d_transfer(DEVICES2D.loc[[i]], TF2D_CURVES[i], GEOM_LABEL, L_POL_MM, _colors)
        TF2D_FIGS[i] = fig
        if SAVE_FIGS:
            os.makedirs(OUT_DIR, exist_ok=True)
            fig.savefig(os.path.join(OUT_DIR, f"sfg2d_transfer_TE00_{GEOM_TAG}_fixed-{dev['lam_fixed_nm']:.1f}nm_"
                                              f"Lpol{L_POL_MM:g}mm_{CLAD_TAG}.svg"), dpi=DPI, transparent=True)
    plt.show()
    if SAVE_FIGS:
        print(f"saved {len(DEVICES2D)} 2D-SFG transfer-function figure(s) to {OUT_DIR}")
else:
    print("no 2D flat point (section 3), so no 2D-SFG transfer functions")
if SAVE_TABLES:  # also when empty, so a table from an earlier run with flat points is not left behind
    os.makedirs(OUT_DIR, exist_ok=True)
    dev_name = f"sfg2d_transfer_devices_TE00_{GEOM_TAG}_Lpol{L_POL_MM:g}mm_{CLAD_TAG}.csv"
    DEVICES2D.to_csv(os.path.join(OUT_DIR, dev_name), index=False, float_format="%.8g")
    print(f"saved {dev_name} ({len(DEVICES2D)} rows) to {OUT_DIR}")


#%% 6. One device, lambda_2 stepped and lambda_1 tuned: lambda_3, Delta_k and the SFG transfer function vs. lambda_3
check_loaded()
# lambda_3 (omega_3 = omega_1 + omega_2) and Delta_k = k_3 - k_2 - k_1 on the LAMBDA_1_SWP x LAMBDA_2_SWP grid: the
# sfg_arrays dict of 2D arrays, rows = lambda_2, columns = lambda_1 (lam3_nm, delta_k_rad_per_um, period_um = the period
# that would phase-match each point, neff_1/2/3, ng_1/2/3, te_frac_1/2/3 and the slopes)
SWP = sfg_arrays(te00_interpolants(TE00), LAMBDA_1_SWP[None, :], LAMBDA_2_SWP[:, None])
_valid = np.isfinite(SWP["delta_k_rad_per_um"])
if not _valid.any():
    raise ValueError(f"TE00 is not guided at all three SFG wavelengths anywhere in LAMBDA_1_SWP x LAMBDA_2_SWP (solved "
                     f"{LAM_SOLVED_NM[0]}-{LAM_SOLVED_NM[1]} nm): nothing to plot")
if not _valid.all():
    print(f"WARNING: {(~_valid).sum()} of {_valid.size} (lambda_1, lambda_2) points are outside the solved TE00 branch "
          "(NaN, left out)")
_p = SWP["period_um"][_valid]
print(f"SFG sweep: lambda_1 = {LAMBDA_1_SWP[0]:g}-{LAMBDA_1_SWP[-1]:g} nm, lambda_2 = {LAMBDA_2_SWP[0]:g}-"
      f"{LAMBDA_2_SWP[-1]:g} nm -> lambda_3 = {SWP['lam3_nm'][_valid].min():.1f}-{SWP['lam3_nm'][_valid].max():.1f} nm; "
      f"Delta_k = {SWP['delta_k_rad_per_um'][_valid].min():.4f}-{SWP['delta_k_rad_per_um'][_valid].max():.4f} rad/um, "
      f"phase-matched by Lambda = {_p.min():.4f}-{_p.max():.4f} um")
print(f"device: Lambda = {POLING_PERIOD_SWP_UM:g} um, L_pol = {L_POL_MM:g} mm"
      + ("" if _p.min() <= POLING_PERIOD_SWP_UM <= _p.max() else
         ": outside that range, so it phase-matches no point of the sweep (all curves stay well below 1)"))

# One transfer function per lambda_2, evaluated on LAMBDA_1_SWP plus a fine grid wherever it is non-negligible
# (sfg_sweep_transfers, analyze_sfg_common.py); SWP_CURVES[i]: the curve of SWP_DEVICES row i
SWP_DEVICES, SWP_CURVES, _skipped = sfg_sweep_transfers(TE00, LAMBDA_1_SWP, LAMBDA_2_SWP, POLING_PERIOD_SWP_UM, L_POL_UM,
                                                        SFG2D_TE_FRAC_MIN, SFG2D_NG_GAP_MAX)
for lam2 in _skipped:
    print(f"skipped lambda_2 = {lam2:g} nm: TE00 not guided at all three waves for any lambda_1")
print("\nper lambda_2 (lam1_pm_nm / lam3_pm_nm: where T = 1; NaN: not phase-matched in the lambda_1 range):")
print(SWP_DEVICES[["lam2_nm", "lam1_pm_nm", "lam3_pm_nm", "transfer_max", "fwhm_lam1_nm", "fwhm_lam3_nm",
                   "samples_per_fwhm", "n_phase_matched", "main_lobe_reliable"]]
      .round({"lam1_pm_nm": 2, "lam3_pm_nm": 2, "transfer_max": 3, "fwhm_lam1_nm": 3, "fwhm_lam3_nm": 3,
              "samples_per_fwhm": 0}).to_string(index=False))
if (SWP_DEVICES["samples_per_fwhm"] < 20).any():
    print("WARNING: some peaks have < 20 samples across their FWHM: lower TF_PHASE_STEP (analyze_sims_common.py)")
if (SWP_DEVICES["n_phase_matched"] > 1).any():
    print("NOTE: n_phase_matched > 1: Delta_k is not monotonic in lambda_1 there, so the device phase-matches more than "
          "one lambda_1 (the FWHM is the first one's)")
if not SWP_DEVICES["main_lobe_reliable"].all():
    print(f"NOTE: for lambda_2 = {SWP_DEVICES.loc[~SWP_DEVICES['main_lobe_reliable'], 'lam2_nm'].tolist()} nm, the main "
          "peak crosses a TE/TM anticrossing (one of the three waves): its position and width are uncertain")
if not SWP_DEVICES["reliable"].all():
    print("grey in the plot: lambda_3 where one of the three waves is on a TE/TM anticrossing (te_frac < "
          f"{SFG2D_TE_FRAC_MIN:g} or an under-resolved n_g feature): the curves are uncertain there")

for _fig in globals().get("SWP_FIGS", {}).values():  # re-running this cell: close the previous run's figures
    plt.close(_fig)
# x: the sweep's whole lambda_3 range; grey bands where a wave is on a TE/TM anticrossing; dashed: ISOSBESTIC_PTS
fig, ax = plot_sfg_sweep_transfer(
    SWP_DEVICES, SWP_CURVES, (SWP["lam3_nm"][_valid].min(), SWP["lam3_nm"][_valid].max()),
    rf"{GEOM_LABEL}, SFG: $\Lambda$ = {POLING_PERIOD_SWP_UM:g} µm, $L_{{pol}}$ = {L_POL_MM:g} mm" + "\n"
    + rf"$\lambda_1$ = {LAMBDA_1_SWP[0]:g}-{LAMBDA_1_SWP[-1]:g} nm tuned, one curve per $\lambda_2$",
    lam2_all=LAMBDA_2_SWP, ref_lines_nm=ISOSBESTIC_PTS)
SWP_FIGS = {"transfer": fig}
_swp_tag = (f"{GEOM_TAG}_lam1-{LAMBDA_1_SWP[0]:g}-{LAMBDA_1_SWP[-1]:g}nm_lam2-{LAMBDA_2_SWP[0]:g}-{LAMBDA_2_SWP[-1]:g}nm_"
            f"period{POLING_PERIOD_SWP_UM:g}um_Lpol{L_POL_MM:g}mm_{CLAD_TAG}")
if SAVE_FIGS:
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(os.path.join(OUT_DIR, f"sfg_sweep_transfer_TE00_{_swp_tag}.svg"), dpi=DPI, transparent=True)
    print(f"saved the SFG sweep figure to {OUT_DIR}")
plt.show()

if SAVE_TABLES:
    os.makedirs(OUT_DIR, exist_ok=True)
    # Every (lambda_1, lambda_2) point of the sweep grid as you defined it, with the device's Delta_k_QPM and T there
    swp_table = pd.DataFrame({k: v.ravel() for k, v in SWP.items()})
    swp_table["dk_qpm_rad_per_um"] = swp_table["delta_k_rad_per_um"] - 2 * np.pi / POLING_PERIOD_SWP_UM
    swp_table["transfer"] = np.sinc(swp_table["dk_qpm_rad_per_um"] * L_POL_UM / 2 / np.pi) ** 2  # np.sinc: sin(pi x)/(pi x)
    swp_name, swp_dev_name = f"sfg_sweep_TE00_{_swp_tag}.csv", f"sfg_sweep_devices_TE00_{_swp_tag}.csv"
    swp_table.to_csv(os.path.join(OUT_DIR, swp_name), index=False, float_format="%.8g")
    SWP_DEVICES.to_csv(os.path.join(OUT_DIR, swp_dev_name), index=False, float_format="%.8g")
    print(f"saved {swp_name} ({len(swp_table)} rows) and {swp_dev_name} ({len(SWP_DEVICES)} rows) to {OUT_DIR}")
