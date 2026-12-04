"""
Sum-frequency generation (SFG) design over the air-clad TFLN ridge sweep (MPBX): for every (t_LN, W_wg), the poling
period that phase-matches the widest range of SFG output wavelengths when both lasers are tuned, and the transfer
functions of a device with that period. TE00(lambda_1) + TE00(lambda_2) -> TE00(lambda_3), lambda_1 tuned over
LAMBDA_1_SWP and lambda_2 over LAMBDA_2_SWP (their tuning ranges: the 'rectangle' below).
    1. the sweep's geometry table, indexed by (t_LN, W_wg), and every geometry's tracked mode branches
    2. the waveguide dispersion of every tracked mode, per geometry: n_eff and n_g vs. wavelength
    3. the best poling period per geometry: the one whose phase-matching contour Delta_k(lambda_1, lambda_2) = 2 pi /
       Lambda spans the widest lambda_3_max - lambda_3_min inside the rectangle (lambda_1 and lambda_2 continuous,
       points on TE/TM anticrossings left out), found by a coarse sweep of Lambda and a fine sweep around its best;
       per geometry, a plot of that lambda_3 range vs. Lambda (both sweeps, the best marked)
    4. the 2D Delta_k(lambda_1, lambda_2) map of each geometry, with poling-period contours (labelled every
       PERIOD_LABEL_STEP_UM, unlabelled every PERIOD_FINE_STEP_UM), the two tuning ranges shaded and the best period's
       contour in cyan (bold inside the rectangle)
    5. the transfer functions sinc^2(Delta_k_QPM L_pol / 2) vs. lambda_3 of a device with the best period, one curve
       per lambda_2 (as SFG_2799.py section 6)
    6. a summary across geometries: the best period and its lambda_3 range vs. W_wg, one curve per t_LN; the tables

Sweep: t_LN = 200-700 nm (100 nm steps), fully etched (etch depth = t_LN), W_wg = 300-2000 nm (100 nm steps), 70 deg
sidewall (from horizontal), no cladding (air). Each geometry was solved at lambda = 400-2000 nm in 20 nm steps.

Outputs (SAVE_FIGS / SAVE_TABLES) go to local_mode_solve/sfg_airclad_results/ (git-ignored): one subfolder tLN<t>nm per
LN thickness holding every figure of its geometries, and the summary figure and tables at the top. Every file name
carries W_wg; the period-dependent figures (period sweep, map, transfer functions) also carry the best poling period
(period<x.xxx>um, or noPM if there is none), and figures from earlier runs with another period are removed. There are
~5 figures per geometry, so they are only saved unless SHOW_FIGS is True.

Run it cell by cell (#%%) in VS Code / Spyder, or top to bottom: `python SFG_airclad.py`.

Units: lengths in nm unless a name says _um; wavenumbers and Delta_k in rad/um; poling period in um.
SFG: omega_3 = omega_1 + omega_2 (1/lambda_3 = 1/lambda_1 + 1/lambda_2), Delta_k = k_3 - k_2 - k_1, first-order QPM
poling period Lambda = 2 pi / Delta_k. Helpers: analyze_sims_common.py (sweep loading, mode tracks, dispersion plots,
plot formatting) and analyze_sfg_common.py (SFG phase mismatch, 2D maps, flat points, transfer functions, the period
search), shared with analyze_airclad_sims.py and SFG_2799.py.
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
from analyze_sims_common import (DPI, FIGSIZE, LABEL_FS, LEGEND_FS, MPBX_SIMS_DIR, TICK_FS, TITLE_FS,
                                 build_geometry_table, plot_tracked_modes, read_tracks, sweep_colors, te00_interpolants)
from analyze_sfg_common import (FLAT2D_COLUMNS, best_poling_period, lam3_sfg, overlay_tuning_ranges, plot_sfg2d_map,
                                plot_sfg_sweep_transfer, sfg2d_flat_points, sfg2d_maps, sfg2d_reliable, sfg_arrays,
                                sfg_sweep_transfers)

SAVE_FIGS = True    # True: write each figure as .svg (per-geometry figures into OUT_DIR/tLN<t>nm/)
SAVE_TABLES = False  # True: write the best-period, period-sweep and transfer-device tables as .csv into OUT_DIR
SHOW_FIGS = False   # True: also display the per-geometry figures (~5 per geometry, ~500 in all; the open 2D maps alone
                    # take a few GB of memory); False: only save them

# Plot formatting (LABEL_FS, TITLE_FS, LEGEND_FS, TICK_FS, FIGSIZE, DPI, MODE_COLORS) is shared with the other analysis
# scripts: set it in analyze_sims_common.py
plt.rcParams["figure.max_open_warning"] = 0  # with SHOW_FIGS, hundreds of open figures are deliberate

# Each geometry was solved in wavelength chunks on different grids (seams at 600 / 1000 / 1300 / 1700 nm), which
# disagree slightly at the seams. True: offset each chunk so n_eff and n_g are continuous (stitch_chunks).
STITCH_SEAMS = True

# Dispersion plots (section 2)
LAM_PLOT_NM = (400, 2000)  # wavelength range [nm]
HYBRID_MIN = 0.1           # hollow circles where min(te_frac, 1 - te_frac) >= this (a TE/TM mix: anticrossing); None: off

# 2D SFG maps (section 4): lambda_1 and lambda_2 both free over the solved wavelengths, all three waves TE00
SFG2D_STEP_NM = 2            # grid step of the Delta_k(lambda_1, lambda_2) map [nm]; must divide the solved range
SFG2D_EDGE_MARGIN_NM = 10    # 2D flat points must be this far from every edge (solved range, lambda_3 limit, cutoff)
SFG2D_TE_FRAC_MIN = 0.9      # reliable: te_frac >= this at all three waves (no TE/TM anticrossing; also sections 3, 5)
SFG2D_NG_GAP_MAX = 0.02      # ... and |chord n_g - solver n_g| <= this in each wave's solver interval (also sections 3, 5)
FLAT2D_MERGE_NM = 20         # flat cells closer than this belong to one flat region
FLAT2D_GRAD_TOL = 1e-7       # [rad/um per nm] a refined point counts as stationary only if |grad Delta_k| < this
PERIOD_LABEL_STEP_UM = 0.5   # map contours at the poling periods that are multiples of this [um], labelled
PERIOD_FINE_STEP_UM = 0.1    # thinner, unlabelled map contours at the multiples of this in between [um]; None: none

# The lasers (sections 3-5): lambda_2 stepped (one transfer curve each), lambda_1 tuned. Their ranges (first to last
# value) set the rectangle in which the best poling period is searched
LAMBDA_2_SWP = np.arange(1250, 1350 + 10 / 2, 10)       # lambda_2 values, one curve each [nm]
LAMBDA_1_SWP = np.arange(1000, 1100 + 0.5 / 2.0, 0.5)   # lambda_1 grid [nm] (refined where the curves are non-zero)
L_POL_MM = 4                                            # poled length of the device [mm]
L_POL_UM = L_POL_MM * 1e3
ISOSBESTIC_PTS = [584.0, 570.0, 548.0, 525.0]           # dashed lines on the transfer plots at these lambda_3 [nm]

# Best poling period (section 3): maximize lambda_3_max - lambda_3_min along its phase-matching contour in the rectangle
PP_SWEEP_COARSE_UM = np.arange(1.2, 4.5 + 0.01 / 2, 0.01)  # coarse sweep of the poling period [um]
PP_SWEEP_FINE_STEP_UM = 0.001  # fine sweep step [um], over +- one coarse step around the best coarse period
PP_GRID_STEP_NM = 0.5          # (lambda_1, lambda_2) grid step in the rectangle on which the contour is traced [nm]
PP_RELIABLE_ONLY = True        # True: contour points where a wave is on a TE/TM anticrossing do not count

#%% Paths (MPBX_SIMS_DIR, in analyze_sims_common.py, depends on the platform: macOS or Windows)
SWEEP_DIR = os.path.join(MPBX_SIMS_DIR, "tLN200-700_etch200-700_w300-2000_sw70_airclad_11-24-02-29")
if not os.path.isdir(SWEEP_DIR):
    raise FileNotFoundError(f"Sweep folder not found: {SWEEP_DIR}")

# Outputs go next to this script, in local_mode_solve/sfg_airclad_results/ (git-ignored), one subfolder per t_LN
OUT_DIR = os.path.join(HERE, "sfg_airclad_results")

print(f"sweep:   {SWEEP_DIR}\noutputs: {OUT_DIR}")


#%% 1. Geometry table (one row per (t_LN, W_wg)) and every geometry's tracked mode branches
GEOMS = build_geometry_table(SWEEP_DIR)
assert (GEOMS["t_clad_nm"] == 0).all(), "expected the air-clad sweep (t_clad = 0)"
T_LN_ALL = GEOMS.index.unique("t_LN_nm").to_numpy()
W_WG_ALL = GEOMS.index.unique("W_wg_nm").to_numpy()
print(f"{len(GEOMS)} geometries: t_LN = {T_LN_ALL.tolist()} nm, W_wg = {W_WG_ALL.min()}-{W_WG_ALL.max()} nm "
      f"({len(W_WG_ALL)} widths)")

# Every tracked branch (TE00, TM00, TE10, ...) of every geometry: a branch has a row only where that mode is guided
TRACKS = {(t, W): read_tracks(GEOMS.loc[(t, W), "fpath_tracks"], target=None, stitch=STITCH_SEAMS)
          for t, W in GEOMS.index}
LAM_SOLVED_NM = (min(tr["lam_nm"].min() for tr in TRACKS.values()), max(tr["lam_nm"].max() for tr in TRACKS.values()))
LOADED = STITCH_SEAMS  # what TRACKS was loaded with (checked by later sections)
print(f"solved wavelengths: {LAM_SOLVED_NM[0]}-{LAM_SOLVED_NM[1]} nm")


def check_loaded():
    """Raise if a cell would use tracks loaded with another STITCH_SEAMS (cells re-run out of order)."""
    if LOADED != STITCH_SEAMS:
        raise RuntimeError("STITCH_SEAMS changed since section 1 loaded the tracks: re-run section 1")


def te00_of(t_LN_nm, W_wg_nm):
    """The TE00 track of one geometry (read_tracks columns), sorted by wavelength."""
    tr = TRACKS[(t_LN_nm, W_wg_nm)]
    return tr[tr["target"] == "TE00"].reset_index(drop=True)


def geom_label(t_LN_nm, W_wg_nm):
    """The geometry part of a figure title."""
    return rf"$t_{{LN}}$ = {t_LN_nm} nm, $W_{{wg}}$ = {W_wg_nm} nm, airclad"


def tln_dir(t_LN_nm):
    """The output subfolder of one LN thickness."""
    return os.path.join(OUT_DIR, f"tLN{t_LN_nm}nm")


def finish_fig(fig, t_LN_nm, fname, store=None, key=None):
    """Save a per-geometry figure into its t_LN subfolder (SAVE_FIGS); keep it open in store[key] (SHOW_FIGS) or close it."""
    if SAVE_FIGS:
        os.makedirs(tln_dir(t_LN_nm), exist_ok=True)
        fig.savefig(os.path.join(tln_dir(t_LN_nm), fname), dpi=DPI, transparent=True)
    if SHOW_FIGS and store is not None:
        store[key] = fig
    else:
        plt.close(fig)


def remove_stale(t_LN_nm, pattern):
    """Delete this t_LN subfolder's files matching pattern (figures whose names carry a period from an earlier run)."""
    for f in glob.glob(os.path.join(glob.escape(tln_dir(t_LN_nm)), pattern)):
        os.remove(f)


def make_figs():
    """Whether to make the per-geometry figures (read when a section runs, so a changed SAVE_FIGS / SHOW_FIGS counts)."""
    return SAVE_FIGS or SHOW_FIGS


if not make_figs():
    print("SAVE_FIGS and SHOW_FIGS are both False: the per-geometry figures are not made")


#%% 2. Waveguide dispersion of every tracked mode, per geometry: n_eff and n_g vs. wavelength
check_loaded()
for _fig in globals().get("DISP_FIGS", {}).values():  # re-running this cell: close the previous run's figures
    plt.close(_fig)
DISP_FIGS = {}
if make_figs():
    for t, W in GEOMS.index:
        title = f"{geom_label(t, W)}: tracked modes" + (" (chunk seams stitched)" if STITCH_SEAMS else "")
        for y_col, ylabel in (("neff", r"Effective index $n_{eff}$"), ("ng", r"Group index $n_g$")):
            fig, ax = plot_tracked_modes(TRACKS[(t, W)], y_col, ylabel, title, xlim=LAM_PLOT_NM, hybrid_min=HYBRID_MIN)
            finish_fig(fig, t, f"dispersion_{y_col}_tLN{t}nm_W{W}nm_airclad.svg", DISP_FIGS, (t, W, y_col))
    if SHOW_FIGS:
        plt.show()
    if SAVE_FIGS:
        print(f"saved {2 * len(GEOMS)} dispersion figures (n_eff, n_g) to {OUT_DIR}{os.sep}tLN<t_LN>nm")


#%% 3. Best poling period per geometry: the widest phase-matched lambda_3 range inside the lasers' tuning rectangle
check_loaded()
LAM1_RANGE_NM = (float(LAMBDA_1_SWP[0]), float(LAMBDA_1_SWP[-1]))
LAM2_RANGE_NM = (float(LAMBDA_2_SWP[0]), float(LAMBDA_2_SWP[-1]))
# The rectangle on a PP_GRID_STEP_NM grid (both ends included), rows = lambda_2, columns = lambda_1
_l1 = np.linspace(*LAM1_RANGE_NM, int(round((LAM1_RANGE_NM[1] - LAM1_RANGE_NM[0]) / PP_GRID_STEP_NM)) + 1)
_l2 = np.linspace(*LAM2_RANGE_NM, int(round((LAM2_RANGE_NM[1] - LAM2_RANGE_NM[0]) / PP_GRID_STEP_NM)) + 1)
RECT_L1, RECT_L2 = np.meshgrid(_l1, _l2)
LAM3_RANGE_NM = (float(lam3_sfg(LAM1_RANGE_NM[0], LAM2_RANGE_NM[0])), float(lam3_sfg(LAM1_RANGE_NM[1], LAM2_RANGE_NM[1])))
print(f"rectangle: lambda_1 = {LAM1_RANGE_NM[0]:g}-{LAM1_RANGE_NM[1]:g} nm, lambda_2 = {LAM2_RANGE_NM[0]:g}-"
      f"{LAM2_RANGE_NM[1]:g} nm -> lambda_3 = {LAM3_RANGE_NM[0]:.1f}-{LAM3_RANGE_NM[1]:.1f} nm (at most "
      f"{LAM3_RANGE_NM[1] - LAM3_RANGE_NM[0]:.1f} nm, along its diagonal); Lambda swept over "
      f"{PP_SWEEP_COARSE_UM[0]:g}-{PP_SWEEP_COARSE_UM[-1]:g} um")


def pp_settings():
    """
    The constants the best periods depend on, read from the constants cell (not from this section's LAM*_RANGE_NM, so
    an edit of LAMBDA_1_SWP / LAMBDA_2_SWP is noticed): sections 4-6 refuse to run on periods computed with others.
    """
    return (STITCH_SEAMS, (float(LAMBDA_1_SWP[0]), float(LAMBDA_1_SWP[-1])),
            (float(LAMBDA_2_SWP[0]), float(LAMBDA_2_SWP[-1])), tuple(np.round(PP_SWEEP_COARSE_UM, 9)),
            PP_SWEEP_FINE_STEP_UM, PP_GRID_STEP_NM, PP_RELIABLE_ONLY, SFG2D_TE_FRAC_MIN, SFG2D_NG_GAP_MAX)


def check_pp_settings():
    """Raise if the laser ranges or the period-search constants changed since section 3 found the best periods."""
    if PP_SETTINGS != pp_settings():
        raise RuntimeError("the laser ranges or the period-search constants changed since section 3: re-run section 3")


best_rows, PP_SWEEPS = [], {}
for t, W in GEOMS.index:
    te00 = te00_of(t, W)
    s = sfg_arrays(te00_interpolants(te00), RECT_L1, RECT_L2)
    valid = np.isfinite(s["delta_k_rad_per_um"])
    reliable = sfg2d_reliable(te00, RECT_L1, RECT_L2, s["lam3_nm"], SFG2D_TE_FRAC_MIN, SFG2D_NG_GAP_MAX) & valid
    row = {"t_LN_nm": t, "W_wg_nm": W, "valid_frac": valid.mean(), "reliable_frac": reliable.mean()}
    if not valid.any():
        best_rows.append({**row, "status": "TE00 not guided in the rectangle", "period_um": np.nan, "lam3_range_nm": 0.0})
        continue
    best, sweep = best_poling_period(s["delta_k_rad_per_um"], s["lam3_nm"], reliable if PP_RELIABLE_ONLY else valid,
                                     PP_SWEEP_COARSE_UM, PP_SWEEP_FINE_STEP_UM)
    PP_SWEEPS[(t, W)] = sweep
    if np.isfinite(best["period_um"]):
        status = "ok"
    elif PP_RELIABLE_ONLY and not reliable.any():
        status = "every point of the rectangle on a TE/TM anticrossing"
    else:
        status = "no phase matching in the period sweep"
    best_rows.append({**row, "status": status, **best})
BEST = pd.DataFrame(best_rows).set_index(["t_LN_nm", "W_wg_nm"])
PP_SETTINGS = pp_settings()

_ok = BEST[BEST["status"] == "ok"]
print(f"\n{len(_ok)} of {len(BEST)} geometries phase-match inside the rectangle within the period sweep")
for status, g in BEST[BEST["status"] != "ok"].groupby("status"):
    bands = "" if g["band_lo_um"].isna().all() else (
        " (their phase-matching periods: " + ", ".join(f"{t}/{W}: {lo:.3f}-{hi:.3f} um" for (t, W), lo, hi in
                                                    zip(g.index, g["band_lo_um"], g["band_hi_um"]) if np.isfinite(lo)) + ")")
    print(f"{status}: {len(g)} geometries {list(g.index)}{bands}")
print("\nbest poling period [um] (NaN: none):")
print(BEST["period_um"].unstack("W_wg_nm").round(3).to_string())
print("\nlambda_3 range of the best period [nm] (lambda_3_max - lambda_3_min along its contour in the rectangle):")
print(BEST["lam3_range_nm"].unstack("W_wg_nm").round(2).to_string())
if PP_RELIABLE_ONLY and (BEST["reliable_frac"] < BEST["valid_frac"]).any():
    print("(points on TE/TM anticrossings were left out of the search; reliable_frac in the tables: the reliable share "
          "of the rectangle)")


def plot_pp_sweep(sweep, best, t_LN_nm, W_wg_nm):
    """lambda_3 range vs. poling period of one geometry's search (coarse points, fine line, best marked with an X)."""
    fig, ax = plt.subplots(figsize=FIGSIZE, tight_layout=True)
    coarse, fine = sweep[sweep["stage"] == "coarse"], sweep[sweep["stage"] == "fine"]
    ax.plot(coarse["period_um"], coarse["lam3_range_nm"], "o-", color="tab:blue", ms=4, lw=1, label="coarse sweep")
    if len(fine):
        ax.plot(fine["period_um"], fine["lam3_range_nm"], "-", color="tab:orange", lw=2, label="fine sweep")
    if np.isfinite(best["period_um"]):
        ax.plot(best["period_um"], best["lam3_range_nm"], "x", color="k", ms=12, mew=3, zorder=4,
                label=rf"best: $\Lambda$ = {best['period_um']:.3f} µm")
    hit = sweep[sweep["n_crossings"] > 0]["period_um"]  # zoom to the periods that phase-match somewhere
    lo = np.nanmin([hit.min(), best["band_lo_um"]]) if len(hit) else best["band_lo_um"]
    hi = np.nanmax([hit.max(), best["band_hi_um"]]) if len(hit) else best["band_hi_um"]
    pad = max(0.2 * (hi - lo), 0.01)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(r"Poling period $\Lambda$ (µm)", fontsize=LABEL_FS)
    ax.set_ylabel(r"$\lambda_{3,max} - \lambda_{3,min}$ on the contour (nm)", fontsize=LABEL_FS)
    ax.tick_params(labelsize=TICK_FS)
    ax.grid(True, which="major", axis="both", color="k", alpha=0.5)
    found = (rf"best $\Lambda$ = {best['period_um']:.3f} µm: $\lambda_3$ = {best['lam3_min_nm']:.2f}-"
             rf"{best['lam3_max_nm']:.2f} nm ({best['lam3_range_nm']:.2f} nm)") if np.isfinite(best["period_um"]) \
        else "no period of the sweep phase-matches inside the rectangle"
    ax.set_title(rf"{geom_label(t_LN_nm, W_wg_nm)}, tuning: $\lambda_1$ = {LAM1_RANGE_NM[0]:g}-{LAM1_RANGE_NM[1]:g} nm, "
                 rf"$\lambda_2$ = {LAM2_RANGE_NM[0]:g}-{LAM2_RANGE_NM[1]:g} nm" + "\n" + found, fontsize=TITLE_FS, pad=12)
    ax.legend(fontsize=LEGEND_FS, loc="center left", bbox_to_anchor=(1.01, 0.5))
    return fig, ax


for _fig in globals().get("PP_FIGS", {}).values():  # re-running this cell: close the previous run's figures
    plt.close(_fig)
PP_FIGS = {}
if make_figs():
    for (t, W), best in BEST.iterrows():
        if SAVE_FIGS:  # this geometry's figure from an earlier run (its period may differ, or it may have none now)
            remove_stale(t, f"pp_sweep_tLN{t}nm_W{W}nm_*_airclad.svg")
        if (t, W) not in PP_SWEEPS or not np.isfinite(best["band_lo_um"]):  # no reliable point: nothing to show
            continue
        sweep = PP_SWEEPS[(t, W)]
        fig, ax = plot_pp_sweep(sweep, best, t, W)
        tag = f"period{best['period_um']:.3f}um" if np.isfinite(best["period_um"]) else "noPM"
        finish_fig(fig, t, f"pp_sweep_tLN{t}nm_W{W}nm_{tag}_airclad.svg", PP_FIGS, (t, W))
    if SHOW_FIGS:
        plt.show()
    if SAVE_FIGS:
        print(f"saved the period-sweep figures to {OUT_DIR}{os.sep}tLN<t_LN>nm")


#%% 4. 2D-SFG maps: poling-period contours, the lasers' tuning ranges and the best period's contour
check_loaded()
check_pp_settings()
_n_steps = (LAM_SOLVED_NM[1] - LAM_SOLVED_NM[0]) / SFG2D_STEP_NM if SFG2D_STEP_NM > 0 else np.nan
if not (np.isfinite(_n_steps) and abs(_n_steps - round(_n_steps)) < 1e-9):
    raise ValueError(f"SFG2D_STEP_NM = {SFG2D_STEP_NM} nm must be positive and divide the solved "
                     f"{LAM_SOLVED_NM[1] - LAM_SOLVED_NM[0]} nm range (e.g. 1, 2, 4, 5)")
LAM2D_NM = np.arange(LAM_SOLVED_NM[0], LAM_SOLVED_NM[1] + SFG2D_STEP_NM / 2, SFG2D_STEP_NM)  # both map axes [nm]

for _fig in globals().get("MAP_FIGS", {}).values():  # re-running this cell: close the previous run's figures
    plt.close(_fig)
MAP_FIGS = {}
flat_rows = []
for t, W in GEOMS.index:
    te00 = te00_of(t, W)
    maps = sfg2d_maps(te00, LAM2D_NM)  # ~80 MB: made, plotted and dropped one geometry at a time
    flat = sfg2d_flat_points(te00, maps, SFG2D_EDGE_MARGIN_NM, SFG2D_TE_FRAC_MIN, SFG2D_NG_GAP_MAX, FLAT2D_MERGE_NM,
                             FLAT2D_GRAD_TOL)
    if len(flat):
        flat_rows.append(flat.assign(t_LN_nm=t, W_wg_nm=W))
    if make_figs():
        best = BEST.loc[(t, W)]
        fig, ax = plot_sfg2d_map(maps, flat, geom_label(t, W), label_step_um=PERIOD_LABEL_STEP_UM,
                                 fine_step_um=PERIOD_FINE_STEP_UM)
        pm = np.isfinite(best["period_um"])
        overlay_tuning_ranges(ax, maps, LAM1_RANGE_NM, LAM2_RANGE_NM, best["period_um"] if pm else None,
                              rf"best $\Lambda$ = {best['period_um']:.3f} µm: $\lambda_3$ = {best['lam3_min_nm']:.1f}-"
                              rf"{best['lam3_max_nm']:.1f} nm" if pm else None)
        if SAVE_FIGS:
            remove_stale(t, f"sfg2d_delta_k_TE00_tLN{t}nm_W{W}nm_*_airclad.svg")
        tag = f"period{best['period_um']:.3f}um" if pm else "noPM"
        finish_fig(fig, t, f"sfg2d_delta_k_TE00_tLN{t}nm_W{W}nm_{tag}_airclad.svg", MAP_FIGS, (t, W))
    del maps
FLAT2D_ALL = (pd.concat(flat_rows, ignore_index=True) if flat_rows
              else pd.DataFrame(columns=FLAT2D_COLUMNS + ["t_LN_nm", "W_wg_nm"]))


def flat_stamp():
    """The constants FLAT2D_ALL depends on (section 6 refuses to save it if they changed since section 4)."""
    return (STITCH_SEAMS, SFG2D_STEP_NM, SFG2D_EDGE_MARGIN_NM, SFG2D_TE_FRAC_MIN, SFG2D_NG_GAP_MAX, FLAT2D_MERGE_NM,
            FLAT2D_GRAD_TOL)


FLAT_STAMP = flat_stamp()
if SHOW_FIGS:
    plt.show()
print(f"2D flat points (grad Delta_k = 0) in {len(flat_rows)} of {len(GEOMS)} geometries")
if SAVE_FIGS:
    print(f"saved {len(GEOMS)} 2D-SFG maps to {OUT_DIR}{os.sep}tLN<t_LN>nm")


#%% 5. Transfer functions of a device with the best poling period: lambda_2 stepped, lambda_1 tuned, vs. lambda_3
check_loaded()
check_pp_settings()
for _fig in globals().get("TF_FIGS", {}).values():  # re-running this cell: close the previous run's figures
    plt.close(_fig)
TF_FIGS = {}
dev_tables, TF_CURVES = [], {}  # TF_CURVES[(t_LN, W_wg)][i]: the curve of that geometry's device row i
for (t, W), best in BEST.iterrows():
    if SAVE_FIGS:  # this L_pol's transfer plots from earlier runs (their periods may differ now)
        remove_stale(t, f"sfg_sweep_transfer_TE00_tLN{t}nm_W{W}nm_period*um_Lpol{L_POL_MM:g}mm_airclad.svg")
    if best["status"] != "ok":
        continue
    devices, curves, skipped = sfg_sweep_transfers(te00_of(t, W), LAMBDA_1_SWP, LAMBDA_2_SWP, best["period_um"],
                                                   L_POL_UM, SFG2D_TE_FRAC_MIN, SFG2D_NG_GAP_MAX)
    if skipped:
        print(f"{t}/{W}: skipped lambda_2 = {[float(l) for l in skipped]} nm (TE00 not guided at all three waves for "
              "any lambda_1)")
    if devices.empty:
        continue
    dev_tables.append(devices.assign(t_LN_nm=t, W_wg_nm=W))
    TF_CURVES[(t, W)] = curves
    if make_figs():
        fig, ax = plot_sfg_sweep_transfer(
            devices, curves, LAM3_RANGE_NM,
            rf"{geom_label(t, W)}, SFG: best $\Lambda$ = {best['period_um']:.3f} µm, $L_{{pol}}$ = {L_POL_MM:g} mm" + "\n"
            + rf"$\lambda_1$ = {LAM1_RANGE_NM[0]:g}-{LAM1_RANGE_NM[1]:g} nm tuned, one curve per $\lambda_2$",
            lam2_all=LAMBDA_2_SWP, ref_lines_nm=ISOSBESTIC_PTS)
        finish_fig(fig, t, f"sfg_sweep_transfer_TE00_tLN{t}nm_W{W}nm_period{best['period_um']:.3f}um_"
                           f"Lpol{L_POL_MM:g}mm_airclad.svg", TF_FIGS, (t, W))
TF_DEVICES = (pd.concat(dev_tables, ignore_index=True)[["t_LN_nm", "W_wg_nm"] + list(dev_tables[0].columns[:-2])]
              if dev_tables else pd.DataFrame())


def tf_stamp():
    """What TF_DEVICES depends on (section 6 refuses to save it if any changed since section 5)."""
    return (PP_SETTINGS, L_POL_MM, tuple(LAMBDA_1_SWP), tuple(LAMBDA_2_SWP))


TF_STAMP = tf_stamp()
if SHOW_FIGS:
    plt.show()
if len(TF_DEVICES):
    _pm = TF_DEVICES[TF_DEVICES["n_phase_matched"] > 0]
    print(f"L_pol = {L_POL_MM:g} mm: {len(TF_DEVICES)} transfer curves in {len(dev_tables)} geometries, "
          f"{len(_pm)} of them phase-matched inside the lambda_1 range; FWHM in lambda_3: "
          f"{_pm['fwhm_lam3_nm'].min():.3f}-{_pm['fwhm_lam3_nm'].max():.3f} nm")
    if (_pm["samples_per_fwhm"] < 20).any():
        print("WARNING: some peaks have < 20 samples across their FWHM: lower TF_PHASE_STEP (analyze_sims_common.py)")
    _unrel = _pm[~_pm["main_lobe_reliable"]]
    if len(_unrel):
        print("NOTE: the main peak crosses a TE/TM anticrossing (position and width uncertain) for (t_LN, W_wg, lambda_2):",
              list(_unrel[["t_LN_nm", "W_wg_nm", "lam2_nm"]].itertuples(index=False, name=None)))
if SAVE_FIGS:
    print(f"saved {len(dev_tables)} transfer-function figures to {OUT_DIR}{os.sep}tLN<t_LN>nm")


#%% 6. Summary across geometries: the best poling period and its lambda_3 range vs. W_wg, one curve per t_LN; tables
check_pp_settings()
for _fig in globals().get("SUMMARY_FIGS", {}).values():  # re-running this cell: close the previous run's figures
    plt.close(_fig)
fig, (ax_r, ax_p) = plt.subplots(2, 1, figsize=(FIGSIZE[0], 1.3 * FIGSIZE[1]), sharex=True, tight_layout=True)
_colors = sweep_colors(T_LN_ALL, T_LN_ALL, plt.cm.plasma, hi=0.85)  # plasma over t_LN (viridis is used for widths)
for t, g in BEST.groupby(level="t_LN_nm"):
    g = g.droplevel("t_LN_nm")
    ok = g["status"] == "ok"
    ax_r.plot(g.index, g["lam3_range_nm"].where(ok), "o-", color=_colors[t], lw=2, ms=5, label=f"{t}")
    ax_p.plot(g.index, g["period_um"], "o-", color=_colors[t], lw=2, ms=5, label=f"{t}")
ax_r.set_ylabel(r"$\lambda_{3,max} - \lambda_{3,min}$ (nm)", fontsize=LABEL_FS)
ax_r.set_ylim(bottom=0)
ax_p.set_ylabel(r"Best poling period $\Lambda$ (µm)", fontsize=LABEL_FS)
ax_p.set_xlabel(r"$W_{wg}$ (nm)", fontsize=LABEL_FS)
ax_p.set_xticks(W_WG_ALL)
for ax in (ax_r, ax_p):
    ax.tick_params(labelsize=TICK_FS)
    ax.grid(True, which="major", axis="both", color="k", alpha=0.5)
ax_r.set_title(rf"airclad SFG, $\lambda_1$ = {LAM1_RANGE_NM[0]:g}-{LAM1_RANGE_NM[1]:g} nm and $\lambda_2$ = "
               rf"{LAM2_RANGE_NM[0]:g}-{LAM2_RANGE_NM[1]:g} nm tuned: best poling period (widest phase-matched "
               rf"$\lambda_3$ range)" + "\n" + rf"$\Lambda$ swept over {PP_SWEEP_COARSE_UM[0]:g}-"
               rf"{PP_SWEEP_COARSE_UM[-1]:g} µm" + ("; points on TE/TM anticrossings left out" if PP_RELIABLE_ONLY
                                                   else "") + "; gaps: no phase matching", fontsize=TITLE_FS, pad=12)
ax_r.legend(title=r"$t_{LN}$ (nm)", fontsize=LEGEND_FS, title_fontsize=LEGEND_FS, loc="center left",
            bbox_to_anchor=(1.01, 0.5))
SUMMARY_FIGS = {"best_period": fig}
if SAVE_FIGS:
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(os.path.join(OUT_DIR, "summary_best_period_lam3_range_airclad.svg"), dpi=DPI, transparent=True)
    print(f"saved the summary figure to {OUT_DIR}")
plt.show()

if SAVE_TABLES:
    if TF_STAMP != tf_stamp():
        raise RuntimeError("L_POL_MM, the laser grids or the best periods changed since section 5: re-run section 5")
    if FLAT_STAMP != flat_stamp():
        raise RuntimeError("the 2D-map / flat-point constants changed since section 4: re-run section 4")
    os.makedirs(OUT_DIR, exist_ok=True)
    BEST.to_csv(os.path.join(OUT_DIR, "best_period_airclad.csv"), float_format="%.8g")
    pd.concat([s.assign(t_LN_nm=t, W_wg_nm=W) for (t, W), s in PP_SWEEPS.items()], ignore_index=True).to_csv(
        os.path.join(OUT_DIR, "period_sweeps_airclad.csv"), index=False, float_format="%.8g")
    TF_DEVICES.to_csv(os.path.join(OUT_DIR, f"sfg_sweep_devices_TE00_Lpol{L_POL_MM:g}mm_airclad.csv"), index=False,
                      float_format="%.8g")
    # always written (headers only if there is none), so a table from an earlier run is not left behind
    FLAT2D_ALL.to_csv(os.path.join(OUT_DIR, "sfg2d_flat_points_TE00_airclad.csv"), index=False, float_format="%.8g")
    print(f"saved best_period_airclad.csv, period_sweeps_airclad.csv, sfg_sweep_devices_TE00_Lpol{L_POL_MM:g}mm_"
          f"airclad.csv and sfg2d_flat_points_TE00_airclad.csv ({len(FLAT2D_ALL)} flat points) to {OUT_DIR}")
