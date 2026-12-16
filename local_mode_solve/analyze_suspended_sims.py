"""
TE00 -> TE00 SHG phase mismatch Delta_k(lambda) of the suspended TFLN rib sweeps (MPBX: air above, beside and below
the LN, no SiO2 substrate), its flat points, and the SH transfer functions sinc^2(Delta_k_QPM L_pol / 2) of devices
poled at those flat points, plus the 2D SFG maps and transfer functions: the analysis of analyze_petch_sims.py (the
partially etched ribs on SiO2), with the same structure and outputs, for suspended ribs. Both the waveguide width W_wg
and the etch depth are swept at each LN thickness t_LN.

Sweeps (one folder per t_LN): t_LN = 400, 500, 600 nm x-cut LN film suspended in air, the ridge etched etch_depth =
50 nm to t_LN deep (50 nm steps: 50-400, 50-500 and 50-600 nm, i.e. etch fractions etch_depth / t_LN of 0.08-1), so the
etch range depends on t_LN; beside the ridge an LN slab (membrane) t_LN - etch_depth thick remains, and etch_depth = t_LN
is a free-standing ridge with no slab. W_wg = 300-2000 nm (100 nm steps, ridge top width), 70 deg sidewall (from
horizontal), no cladding (geometry_gen/tfln_rib.py, RibGeometrySuspended). Each geometry was solved at
lambda = 400-2000 nm in 20 nm steps.

What sets these sweeps apart from the partially etched ribs on SiO2:
  - With air on both sides, a ridge mode counts as guided where its n_eff is above 1 (not n_SiO2) and, for a partial
    etch, above the TE0 and TM0 mode indices of the symmetric air | LN slab | air membrane beside the ridge
    (RibGeometrySuspended.cutoff_index). No TE00 branch is cut off at long wavelengths below 2000 nm.
  - As on SiO2, the slab TM0 sees n_o > n_e in the x-cut film, so in shallow etches the TE00 ridge mode leaks into the
    slab TM0 below a wavelength: its branch starts above 400 nm (e.g. ~1120-1160 nm for t_LN = 600 nm, etch 50 nm),
    and Delta_k (both the FH and the SH guided) starts above lambda_FH = 800 nm or does not exist at all (t_LN = 600 nm,
    etch 50 nm at every width, and etch 100 nm at the narrow ones).
  - At some wavelengths of some deep etches the solver's TE00 track picked a mode with its field at the window edge
    instead of the ridge mode: a laterally extended slab mode (n_eff ~0.1-0.7 below the ridge mode) or, in the
    free-standing ridges, a mode of the air window (n_eff just above 1). REPICK_TE00 puts the ridge mode back
    (read_tracks(..., repick=True), analyze_sims_common.py) and stitches only across the chunk seams measured on the
    ridge mode.

Figures (OUT_DIR = local_mode_solve/suspended_sim_results/), one subfolder tLN<t>nm per t_LN, and in it for each W_wg:
    delta_k_TE00_SHG_tLN<t>nm_W<W>nm_suspended.svg                Delta_k vs. lambda_FH, one curve per etch depth
    sh_transfer_TE00_SHG_tLN<t>nm_W<W>nm_Lpol<L>mm_suspended.svg       SH transfer functions, 800-2000 nm
    sh_transfer_TE00_SHG_tLN<t>nm_W<W>nm_Lpol<L>mm_suspended_zoom.svg  the same, zoomed to the peaks
and, once per t_LN (section 3b):
    gvm_TE00_SHG_FH<lambda>nm_tLN<t>nm_suspended.svg    SHG group-velocity mismatch map, W_wg x etch depth
2D SFG (sections 7-8), in OUT_DIR/sfg_2d/, one subfolder tLN<t>nm per t_LN, and in it for each (W_wg, etch depth) with a
Delta_k anywhere (the others are listed, not plotted):
    sfg2d_delta_k_TE00_tLN<t>nm_W<W>nm_etch<E>nm_suspended.svg     SFG Delta_k(lambda_1, lambda_2) map, 2D flat points
    sfg2d_transfer_TE00_tLN<t>nm_W<W>nm_etch<E>nm_fixed-<lam>nm_Lpol<L>mm_suspended.svg
        SFG transfer function of the device poled at each reliable 2D flat point (shorter wavelength fixed at <lam> nm,
        the longer one tuned)

Run it cell by cell (#%%) in VS Code / Spyder, or top to bottom: `python analyze_suspended_sims.py`.

Units: lengths in nm unless a name says _um; wavenumbers and Delta_k in rad/um; poling period in um.
Convention (same as qpm_tools.py): Delta_k = k_SH - 2 k_FH, first-order QPM poling period Lambda = 2 pi / Delta_k.
SFG (sections 7-8): 1/lambda_3 = 1/lambda_1 + 1/lambda_2, Delta_k = k_3 - k_2 - k_1, all three waves TE00.
Helpers shared with analyze_airclad_sims.py (sweep loading, Delta_k, flat points, QPM transfer functions, plot
formatting) live in analyze_sims_common.py, and the SFG ones in analyze_sfg_common.py.
"""
#%% Imports and constants
import glob
import importlib
import os
import sys
import time
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# This script's folder, local_mode_solve/: it holds the helpers shared with analyze_airclad_sims.py and the outputs.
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
from matplotlib.patches import Rectangle
from analyze_sims_common import (DPI, FIGSIZE, LABEL_FS, LAM_FH_NM, MPBX_SIMS_DIR, SEAM_DNEFF_MAX, TICK_FS, TITLE_FS,
                                 build_geometry_table, delta_k_TE00, flat_points, fmt_3sig, gvm_shg, plot_delta_k_curves,
                                 plot_transfer_curves, read_modes, read_seams, read_tracks, run_jobs,
                                 seams_for_repicked, setup_wavelength_axes, sh_transfer, sweep_colors,
                                 te_frac_nodes_min, zoom_window)
from analyze_sfg_common import FLAT2D_COLUMNS, sfg2d_device_job, sfg2d_geometry_job

SAVE_FIGS = True    # True: write each figure as .svg into OUT_DIR/tLN<t>nm/ (2D SFG: OUT_DIR/sfg_2d/tLN<t>nm/)
SAVE_TABLES = False  # True: write the geometry, re-pick, Delta_k, flat-point, GVM, SH-transfer and 2D-SFG tables as .csv
                     # into OUT_DIR
SHOW_FIGS = False   # True: also display every per-(t_LN, W_wg) figure (3 per (t_LN, W_wg), 162 in all); False: only save
                    # them (the 3 GVM maps of section 3b are always displayed; the 2D-SFG figures: SHOW_SFG2D_FIGS)

# Plot formatting (LABEL_FS, TITLE_FS, LEGEND_FS, TICK_FS, FIGSIZE, DPI), the FH reference lines (FH_REF_LINES_NM) and
# the SHG FH grid (LAM_FH_NM) are shared with analyze_airclad_sims.py: set them in analyze_sims_common.py
plt.rcParams["figure.max_open_warning"] = 0  # with SHOW_FIGS, one open figure per (t_LN, W_wg) per plot set is deliberate

# Each geometry was solved in wavelength chunks on different grids (seams at 600 / 1000 / 1300 / 1700 nm), which
# disagree slightly at the seams. True: offset each chunk so n_eff and n_g are continuous (stitch_chunks).
STITCH_SEAMS = True
# True: where the solver's TE00 track picked a mode with its field at the window edge (a laterally extended slab mode,
# or in a free-standing ridge an air-window mode at n_eff ~1) and a guided TE00-labelled mode with at least 10x less
# field there was solved at the same wavelength, use that one (the ridge mode); seams measured on a re-picked point, or
# comparing two different modes, are not stitched (repick_tracks and seams_for_repicked, analyze_sims_common.py).
# False: the solver's track as is (some deep etches then jump by ~0.1-0.8 in n_eff over a few wavelengths, and a bad
# seam can shift a whole chunk).
REPICK_TE00 = True
NEFF_JUMP_WARN = 0.02  # section 1 warns about TE00 points whose n_eff is this far off the curve through their neighbours

# Flat points (section 2b): the black X is picked as in analyze_airclad_sims.py, the zero of dDelta_k/dlambda_SH with the
# smallest curvature. On SiO2, narrow widths have their TE00 cutoff below 2000 nm, and the FH group index dropping toward
# it can make a zero a few nm before the cutoff win by a small margin, although its main lobe runs into the cutoff (FWHM
# n/a); suspended in air, no TE00 is cut off below 2000 nm, so this acts only if a curve ends early.
# A number [nm]: zeros that close to the (long-wavelength) cutoff are not picked as the black X when the curve has
# another zero (they stay red X's). None: the airclad rule; section 2b lists the black X's within 20 nm of the long- or
# short-wavelength end of their curve.
BLACK_X_CUTOFF_MARGIN_NM = None
TE_FRAC_MIN = 0.9  # section 4 flags devices poled in a solver interval with te_frac below this (TE/TM anticrossing)

# Etch-depth colors: inferno over every simulated etch depth (of all t_LN; shallow: dark, deep: bright), so an etch depth
# has the same color in every figure; stopped short of inferno's pale-yellow end, which barely shows on white
ETCH_CMAP_RANGE = (0.0, 0.85)

# SH transfer-function plots (sections 4-5)
L_POL_MM = 4  # poled length of the device [mm]
L_POL_UM = L_POL_MM * 1e3
# Widths [nm] to plot for each t_LN [nm]: one figure per width, with one device per etch depth, poled for that
# geometry's black X (best flat point); red_x=True also adds a dashed device poled for each of its red X's.
TF_WIDTHS = {
    400: {"widths": range(300, 2000 + 1, 100), "red_x": False},
    500: {"widths": range(300, 2000 + 1, 100), "red_x": False},
    600: {"widths": range(300, 2000 + 1, 100), "red_x": False},
}
ISOSBESTIC_PTS = [584.0, 570.0, 548.0, 525.0]  # isosbestic points to mark on the transfer plots [nm]

# SHG group-velocity mismatch maps (section 3b): TE00 fundamental (FH) at this wavelength, TE00 second harmonic (SH) at
# half of it; GVM = 1/v_g2 - 1/v_g1 = (n_g,SH - n_g,FH) / c (2: SH, 1: FH). One W_wg x etch-depth map per t_LN (rows:
# the etch depths simulated at that t_LN), all on one color scale; cells with te_frac < TE_FRAC_MIN at the FH or SH
# (TE/TM anticrossing: n_g uncertain) are hatched
GVM_MISMATCH_WAV = 577*2.0  # FH wavelength [nm]
if not LAM_FH_NM[0] <= GVM_MISMATCH_WAV <= LAM_FH_NM[-1]:
    raise ValueError(f"GVM_MISMATCH_WAV = {GVM_MISMATCH_WAV} nm: the FH and its SH must be solved, so it must lie in "
                     f"{LAM_FH_NM[0]:g}-{LAM_FH_NM[-1]:g} nm")

# 2D SFG (sections 7-8): TE00(lambda_1) + TE00(lambda_2) -> TE00(lambda_3), omega_3 = omega_1 + omega_2, both input
# wavelengths free over the solved 400-2000 nm. Per geometry: the Delta_k(lambda_1, lambda_2) map, its 2D flat points
# (grad Delta_k = 0: all three waves group-velocity matched), and at each reliable flat point the SFG transfer function
# of a device poled there (L_POL_MM), the shorter wavelength fixed and the longer one tuned. As analyze_airclad_sims.py
# sections 11-12; flat points failing any of the three checks below get no transfer function
SFG2D_STEP_NM = 2            # grid step of the Delta_k(lambda_1, lambda_2) maps [nm]
SFG2D_EDGE_MARGIN_NM = 10    # 2D flat points must be this far from every edge (400 / 2000 nm, lambda_3 = 400 nm, cutoff)
SFG2D_TE_FRAC_MIN = 0.9      # ... and not on a TE/TM anticrossing: te_frac >= this at all three waves
SFG2D_NG_GAP_MAX = 0.02      # ... and no under-resolved feature: |chord n_g - solver n_g| <= this in each wave's interval
# Poling-period contours of the maps: labelled at the colorbar's round periods (None, as analyze_airclad_sims.py) or at
# the multiples of this period [um]; plus thinner unlabelled ones at the multiples of SFG2D_PERIOD_FINE_STEP_UM [um]
# (None: none). E.g. 0.5 and 0.1, as in SFG_2799.py
SFG2D_PERIOD_LABEL_STEP_UM = None
SFG2D_PERIOD_FINE_STEP_UM = None
SHOW_SFG2D_FIGS = False     # True: also display every 2D-SFG map and transfer function (one map per geometry with a
                             # Delta_k, up to 540, plus one transfer function per flat point); False: only save them
# Sections 7-8 compute and save the geometries (and then the devices) in this many worker processes in parallel (at most
# one per CPU; each needs ~0.3 GB). 1: one after another in this process, as is done with SHOW_SFG2D_FIGS = True.
SFG2D_N_WORKERS = 10
LAM_SOLVED_NM = (400, 2000)  # every geometry of these sweeps was solved at 400-2000 nm
_n_steps = (LAM_SOLVED_NM[1] - LAM_SOLVED_NM[0]) / SFG2D_STEP_NM if SFG2D_STEP_NM > 0 else np.nan
if not (np.isfinite(_n_steps) and abs(_n_steps - round(_n_steps)) < 1e-9):
    raise ValueError(f"SFG2D_STEP_NM = {SFG2D_STEP_NM} nm must be positive and divide the solved "
                     f"{LAM_SOLVED_NM[1] - LAM_SOLVED_NM[0]} nm range (e.g. 1, 2, 4, 5)")

#%% Paths (MPBX_SIMS_DIR, in analyze_sims_common.py, depends on the platform)
SWEEP_DIRS = [os.path.join(MPBX_SIMS_DIR, d) for d in (
    "tLN400_etch50-400_w300-2000_sw70_suspended_VASE-unproc_12-12-2026",
    "tLN500_etch50-500_w300-2000_sw70_suspended_VASE-unproc_12-13-2026",
    "tLN600_etch50-600_w300-2000_sw70_suspended_VASE-unproc_12-14-2026",
)]
for _d in SWEEP_DIRS:
    if not os.path.isdir(_d):
        raise FileNotFoundError(f"Sweep folder not found: {_d}")

# Outputs go next to this script, in local_mode_solve/suspended_sim_results/ (git-ignored)
OUT_DIR = os.path.join(HERE, "suspended_sim_results")

print("sweeps:  " + "\n         ".join(SWEEP_DIRS) + f"\noutputs: {OUT_DIR}")


#%% 1. Geometry table: one row per (t_LN, W_wg, etch depth), with the paths of that geometry's result files
GEOM_KEYS = ["t_LN_nm", "W_wg_nm", "etch_depth_nm"]  # the index of GEOMS, and the leading columns of DK, FLAT, DEVICES


def load_seams(t_LN_nm, W_wg_nm, etch_depth_nm):
    """Chunk seams of one geometry (read_seams). Columns: lam_um, target, chunk_lo, chunk_hi, dneff, dng."""
    return read_seams(GEOMS.loc[(t_LN_nm, W_wg_nm, etch_depth_nm), "fpath_tracks"])


def load_tracks(t_LN_nm, W_wg_nm, etch_depth_nm, target="TE00", stitch=None, repick=None):
    """
    Tracked mode branch `target` (TE00, TM00, TE10, ...; None = all) of one geometry, sorted by wavelength (read_tracks).
    A row exists only where that mode is guided, so the branch starts and ends at its cutoffs.
    stitch (default STITCH_SEAMS): make n_eff and n_g continuous across the solver's chunk seams (stitch_chunks).
    repick (default REPICK_TE00): replace the solver's picks of window-edge (slab or air-window) modes by the ridge mode
    (repick_tracks; TE00 only, other targets come as solved).
    Columns: target, lam_um, lam_nm, chunk, mode, neff, ng, te_frac, edge_frac, flags (+ neff_offset, ng_offset;
    + solver_mode, repicked).
    """
    return read_tracks(GEOMS.loc[(t_LN_nm, W_wg_nm, etch_depth_nm), "fpath_tracks"], target,
                       STITCH_SEAMS if stitch is None else stitch, REPICK_TE00 if repick is None else repick)


def load_modes(t_LN_nm, W_wg_nm, etch_depth_nm):
    """Every solved mode of one geometry: one row per (lambda, mode), modes ranked by descending n_eff."""
    return read_modes(GEOMS.loc[(t_LN_nm, W_wg_nm, etch_depth_nm), "fpath_modes"])


def geom_rows(df, t_LN_nm, W_wg_nm, etch_depth_nm=None):
    """The rows of a table with GEOM_KEYS columns (DK, FLAT, DEVICES) of one (t_LN, W_wg), or of one geometry."""
    sel = (df["t_LN_nm"] == t_LN_nm) & (df["W_wg_nm"] == W_wg_nm)
    if etch_depth_nm is not None:
        sel &= df["etch_depth_nm"] == etch_depth_nm
    return df[sel]


def print_tables(values, what):
    """
    Print values (a Series indexed by GEOM_KEYS) as one W_wg x etch-depth table per t_LN (its own etch range). Every
    simulated geometry gets a cell (NaN where values has none), so an etch depth with no value at any width still shows.
    """
    print(f"\n{what}:")
    for t_LN, v in values.reindex(GEOMS.index).groupby(level="t_LN_nm"):
        print(f"t_LN = {t_LN} nm (rows: W_wg [nm], columns: etch depth [nm])")
        print(v.droplevel("t_LN_nm").unstack("etch_depth_nm").sort_index(axis=1).to_string())


def neff_jump(te00):
    """
    How far each interior point of a track lies off the curve through its two neighbours: |n_eff - the cubic Hermite
    midpoint of the neighbours (their n_eff and solver slopes (n_eff - n_g) / lambda)|. ~1e-3 on a smooth branch; a
    point of another mode (a wrong pick) stands out by ~0.1. Returns (lam_nm, jump) of the interior points.
    """
    lam, n, ng = te00["lam_nm"].to_numpy(float), te00["neff"].to_numpy(), te00["ng"].to_numpy()
    if len(n) < 3:
        return np.array([]), np.array([])
    s, h = (n - ng) / lam, lam[2:] - lam[:-2]
    mid = (n[:-2] + n[2:]) / 2 + h * (s[:-2] - s[2:]) / 8  # cubic Hermite at the interval midpoint
    jump = np.abs(n[1:-1] - mid)
    jump[np.abs((lam[2:] + lam[:-2]) / 2 - lam[1:-1]) > 1e-9] = np.nan  # neighbours not symmetric (a gap): skip
    return lam[1:-1], jump


# One row per (t_LN, W_wg, etch depth): sidewall_deg, t_clad_nm and the result-file paths
GEOMS = build_geometry_table(SWEEP_DIRS, index=GEOM_KEYS)

# The suspended sweeps by construction: 0 < etch depth <= t_LN (= t_LN: a free-standing ridge, no slab), 70 deg
# sidewall, suspended (air above and below, no cladding), otherwise a plain rib
_t, _E = GEOMS.index.get_level_values("t_LN_nm"), GEOMS.index.get_level_values("etch_depth_nm")
assert ((_E > 0) & (_E <= _t)).all()
assert (GEOMS["sidewall_deg"] == 70).all() and (GEOMS["t_clad_nm"] == 0).all()
assert "suspended" in GEOMS and GEOMS["suspended"].all()
for _col, _plain in (("t_undercut_nm", 0), ("conformal_clad", False), ("t_gap_nm", 0)):
    assert _col not in GEOMS or (GEOMS[_col] == _plain).all()

if REPICK_TE00:  # the TE00 points the solver took from a window-edge mode, and the seams left unstitched
    _rep, _drop = [], []
    for _g in GEOMS.index:
        _tr = load_tracks(*_g, "TE00", stitch=False)
        _rep += [dict(zip(GEOM_KEYS, _g), **r) for r in _tr.loc[_tr["repicked"], ["lam_nm", "solver_mode", "mode"]]
                 .to_dict("records")]
        _raw = load_seams(*_g)
        _s = seams_for_repicked(_raw, _tr)  # a copy: _raw keeps the solver's dn_eff
        _sel = _s["dropped"] & (_s["target"] == "TE00")
        _drop += [(*_g, int(round(1000 * l)), round(float(d), 4))
                  for l, d in zip(_raw.loc[_sel, "lam_um"], _raw.loc[_sel, "dneff"])]
    REPICKED = pd.DataFrame(_rep, columns=GEOM_KEYS + ["lam_nm", "solver_mode", "mode"])
    print(f"TE00 re-picked: {len(REPICKED)} solver points in {REPICKED.groupby(GEOM_KEYS).ngroups} geometries were a "
          f"mode with its field at the window edge (slab or air-window mode), replaced by the ridge mode solved at the "
          f"same wavelength:")
    if len(REPICKED):
        print(REPICKED.groupby(GEOM_KEYS)["lam_nm"].agg(lambda l: ", ".join(map(str, l)))
              .rename("lambda [nm]").to_frame().to_string())
    if _drop:
        print(f"{len(_drop)} TE00 chunk seams not stitched (measured on a re-picked point, or |dn_eff| > "
              f"{SEAM_DNEFF_MAX:g}: two different modes), (t_LN, W_wg, etch, lambda [nm], solver dn_eff): {_drop}")
else:
    REPICKED = pd.DataFrame(columns=GEOM_KEYS + ["lam_nm", "solver_mode", "mode"])

if STITCH_SEAMS:
    _offs = pd.concat([load_tracks(t, W, E, "TE00")[["chunk", "neff_offset", "ng_offset"]] for t, W, E in GEOMS.index])
    print(f"TE00 chunk seams stitched: |n_eff offset| up to {_offs['neff_offset'].abs().max():.1e}, "
          f"|n_g offset| up to {_offs['ng_offset'].abs().max():.1e}; "
          f"{_offs['neff_offset'].isna().sum()} points in chunks with no seam to align to (left as solved)")

# A wrong pick that the re-pick did not catch would show as a point off the curve through its neighbours; a wavelength
# missing inside the branch (TE00 not found there, e.g. at a TE/TM anticrossing the ridge mode can be labelled
# otherwise) makes Delta_k NaN wherever the FH or the SH falls between its two solved neighbours
_jumps, _gaps = [], []
for _g in GEOMS.index:
    _te00 = load_tracks(*_g, "TE00")
    _lam, _j = neff_jump(_te00)
    _jumps += [(*_g, int(l), round(float(j), 3)) for l, j in zip(_lam, _j) if j > NEFF_JUMP_WARN]
    _ls = _te00["lam_nm"].to_numpy()
    _gaps += [(*_g, int(a), int(b)) for a, b in zip(_ls[:-1], _ls[1:]) if b - a > 1.5 * np.median(np.diff(_ls))]
if _jumps:
    print(f"WARNING: {len(_jumps)} TE00 points lie more than {NEFF_JUMP_WARN:g} off the n_eff curve through their "
          f"neighbours (another mode picked?), (t_LN, W_wg, etch, lambda [nm], |dn_eff|): {_jumps[:20]}")
else:
    print(f"TE00 tracks smooth: no point lies more than {NEFF_JUMP_WARN:g} off the n_eff curve through its neighbours")
if _gaps:
    print(f"NOTE: {len(_gaps)} gaps inside a TE00 branch (TE00 not found between two solved wavelengths, so Delta_k is "
          f"NaN where the FH or SH falls in between), (t_LN, W_wg, etch, last solved, next solved [nm]): {_gaps}")

T_LN_NM, W_WG_NM, ETCH_NM = (np.sort(GEOMS.index.unique(k).to_numpy()) for k in GEOM_KEYS)
# The etch range depends on t_LN (etch depth <= t_LN; = t_LN: free-standing ridge): the etch depths simulated at each t_LN
ETCHES_BY_TLN = {t: np.sort(GEOMS.xs(t, level="t_LN_nm").index.unique("etch_depth_nm").to_numpy()) for t in T_LN_NM}
print(f"{len(GEOMS)} geometries: t_LN = {T_LN_NM.tolist()} nm, W_wg = {W_WG_NM.min()}-{W_WG_NM.max()} nm "
      f"({len(W_WG_NM)} widths), etch depth = "
      + ", ".join(f"{e.min()}-{e.max()} nm ({len(e)})" for e in ETCHES_BY_TLN.values()) + " (suspended)")
_missing = sorted(set(pd.MultiIndex.from_tuples([(t, W, E) for t in T_LN_NM for W in W_WG_NM for E in ETCHES_BY_TLN[t]]))
                  - set(GEOMS.index))
if _missing:
    print(f"NOTE: not a full W_wg x etch-depth grid at every t_LN, {len(_missing)} (t_LN, W_wg, etch depth) not "
          f"simulated, e.g. {_missing[:5]}")
print(GEOMS.drop(columns=["fpath_tracks", "fpath_modes"]).head())

# Example query, e.g. the TE00 dispersion of t_LN = 500 nm, W_wg = 1200 nm, etch depth = 200 nm:
# te00 = load_tracks(500, 1200, 200, "TE00"); te00.plot(x="lam_nm", y="neff")


#%% 2. Delta_k(lambda) = k_SH - 2 k_FH (TE00 -> TE00) for every geometry
# FH grid: LAM_FH_NM (800-2000 nm, 1 nm steps; lambda_SH = lambda_FH / 2 spans 400-1000 nm), in analyze_sims_common.py
# Delta_k of one geometry: delta_k_TE00 (Hermite n_eff interpolation honouring the solver's n_g), ibid.
TABLE_STEP_NM = 10  # FH step of the saved Delta_k table [nm]

# One row per (t_LN, W_wg, etch depth, lambda_FH); NaN rows (TE00 not guided at the FH or SH) are kept so the plotted
# lines break
DK = pd.concat([delta_k_TE00(load_tracks(t, W, E, "TE00"), LAM_FH_NM).assign(t_LN_nm=t, W_wg_nm=W, etch_depth_nm=E)
                for t, W, E in GEOMS.index], ignore_index=True)
DK = DK[GEOM_KEYS + [c for c in DK.columns if c not in GEOM_KEYS]]

valid = DK.dropna(subset=["delta_k_rad_per_um"])
if (valid["delta_k_rad_per_um"] <= 0).any():
    print("WARNING: Delta_k <= 0 somewhere: the poling-period axis is undefined there")
print(f"Delta_k range: {valid['delta_k_rad_per_um'].min():.3f} - {valid['delta_k_rad_per_um'].max():.3f} rad/um "
      f"(Lambda = {valid['period_um'].min():.3f} - {valid['period_um'].max():.3f} um)")
# Geometries whose TE00 is never guided at both the FH and the SH (shallow etches: the SH is below the TE00 leakage
# cutoff even at lambda_FH = 2000 nm): no Delta_k curve, flat point, device or 2D-SFG map (also no SFG: lambda_3 is at
# most 1000 nm)
NO_DK_GEOMS = sorted(set(GEOMS.index) - set(valid.groupby(GEOM_KEYS).groups))
if NO_DK_GEOMS:
    print(f"NOTE: {len(NO_DK_GEOMS)} geometries have no guided TE00 at both FH and SH anywhere in 800-2000 nm (no "
          f"Delta_k; the SH is below the TE00 slab-leakage cutoff), (t_LN, W_wg, etch depth): {NO_DK_GEOMS}")
print_tables(valid.groupby(GEOM_KEYS)["lam_FH_nm"].min().astype(int),
             "Shortest FH wavelength with a guided TE00 at both FH and SH [nm] (800 = no short-wavelength cutoff; "
             "above: lambda_FH / 2 is below the TE00 slab-leakage cutoff; NaN: none)")
print_tables(valid.groupby(GEOM_KEYS)["lam_FH_nm"].max().astype(int),
             "Longest FH wavelength with a guided TE00 at both FH and SH [nm] (TE00 cutoff; 2000 = not cut off)")
print_tables(DK[DK["lam_FH_nm"] == 1550].set_index(GEOM_KEYS)["period_um"].round(3),
             "Poling period at lambda_FH = 1550 nm [um] (NaN: TE00 not guided at the FH or SH)")


#%% 2b. Flat points: where Delta_k is (near-)constant vs. wavelength
# flat_points (analyze_sims_common.py): every zero of dDelta_k/dlambda_SH (group-velocity matching) is a flat point
# (red X); the best (black X) is the zero with the smallest curvature, i.e. the widest SHG bandwidth. A curve with no
# zero (Delta_k monotonic) has one flat point: its smallest |dDelta_k/dlambda_SH|. BLACK_X_CUTOFF_MARGIN_NM: see the top.
# (geometries with no Delta_k, NO_DK_GEOMS, have no flat point: their empty frames are left out, so best stays bool)
FLAT = pd.concat([f for f in (flat_points(d, BLACK_X_CUTOFF_MARGIN_NM) for _, d in DK.groupby(GEOM_KEYS)) if len(f)],
                 ignore_index=True)
FLAT["best"] = FLAT["best"].astype(bool)
FLAT_SETTINGS = (STITCH_SEAMS, REPICK_TE00, BLACK_X_CUTOFF_MARGIN_NM)  # what FLAT was computed with (checked in section 4)

n_zero = FLAT[FLAT["kind"] == "zero"].groupby(GEOM_KEYS).size()
print(f"{len(FLAT)} flat points: {len(n_zero)} curves have zeros of dDelta_k/dlambda_SH "
      f"({n_zero.value_counts().sort_index().to_dict()} curves with 1/2/3... zeros), "
      f"{(FLAT['kind'] == 'min_slope').sum()} are monotonic (min |slope| only)")
print_tables(FLAT[FLAT["best"]].set_index(GEOM_KEYS)["lam_FH_nm"].astype(int),
             "FH wavelength of the best flat point (black X) [nm]")

# Black X's just inside either end of their curve: the long-wavelength TE00 cutoff (FH) or the short-wavelength
# slab-leakage cutoff (reached by the SH): their main lobe likely runs into it (FWHM n/a)
_near_nm = 20 if BLACK_X_CUTOFF_MARGIN_NM is None else BLACK_X_CUTOFF_MARGIN_NM
_ends = valid.groupby(GEOM_KEYS)["lam_FH_nm"].agg(first_FH_nm="min", cutoff_FH_nm="max")
_flat = FLAT.join(_ends, on=GEOM_KEYS)
for _side, _sel, _dist, _end_col in (
        ("long", _flat["cutoff_FH_nm"] < LAM_FH_NM[-1], _flat["cutoff_FH_nm"] - _flat["lam_FH_nm"], "cutoff_FH_nm"),
        ("short", _flat["first_FH_nm"] > LAM_FH_NM[0], _flat["lam_FH_nm"] - _flat["first_FH_nm"], "first_FH_nm")):
    _near = _flat[_sel & _flat["best"] & (_dist <= _near_nm)]
    if not len(_near):
        continue
    _alt = _flat[_sel & ~_flat["best"] & (_dist > _near_nm)]
    _near = _near.assign(other_zero_FH_nm=[", ".join(str(int(v)) for v in geom_rows(_alt, *g)["lam_FH_nm"]) or "-"
                                           for g in _near[GEOM_KEYS].itertuples(index=False)])
    if _side == "long":
        print(f"\nNOTE: {len(_near)} black X's lie within {_near_nm:g} nm of the TE00 cutoff (end of the curve), so their "
              f"main lobe likely runs into it (FWHM n/a); other zeros of the same curve further from the cutoff are "
              f"listed. " + ("Set BLACK_X_CUTOFF_MARGIN_NM (e.g. 20) to pick those instead, or red_x=True in TF_WIDTHS "
                             "to plot both." if BLACK_X_CUTOFF_MARGIN_NM is None else "These curves have no other zero."))
    else:
        print(f"\nNOTE: {len(_near)} black X's lie within {_near_nm:g} nm of the start of their curve (the SH at the TE00 "
              f"slab-leakage cutoff), so their main lobe likely runs into it (FWHM n/a); other zeros of the same curve "
              f"further from it are listed (red_x=True in TF_WIDTHS plots both; BLACK_X_CUTOFF_MARGIN_NM acts only at "
              f"the long-wavelength end).")
    print(_near[GEOM_KEYS + ["lam_FH_nm", _end_col, "other_zero_FH_nm"]]
          .rename(columns={"lam_FH_nm": "black_X_FH_nm"}).to_string(index=False))


#%% 3. Plot Delta_k vs. lambda_FH: one figure per (t_LN, W_wg), one curve per etch depth, in a subfolder per t_LN
def etch_colors(etches):
    """{etch depth: color}: inferno over every simulated etch depth, so an etch depth has the same color everywhere."""
    return sweep_colors(ETCH_NM, etches, plt.cm.inferno, *ETCH_CMAP_RANGE)


ETCH_LEGEND_TITLE = "etch depth (nm)"


def geom_title(t_LN_nm, W_wg_nm):
    """Figure title of one (t_LN, W_wg)."""
    return rf"$t_{{LN}}$ = {t_LN_nm} nm, $W_{{wg}}$ = {W_wg_nm} nm, suspended (air above and below)"


def tLN_dir(t_LN_nm):
    """Output subfolder of one t_LN (created if missing)."""
    sub_dir = os.path.join(OUT_DIR, f"tLN{t_LN_nm}nm")
    os.makedirs(sub_dir, exist_ok=True)
    return sub_dir


def plot_delta_k(t_LN_nm, W_wg_nm):
    """
    Delta_k(lambda_FH) of one (t_LN, W_wg), one curve per etch depth, with SH wavelength (top) and poling period (right)
    axes. Flat points are marked with an X: red for every one, black for each curve's best (outlined in white, as some
    inferno curves are black or red). Etch depths with no valid Delta_k (TE00 not guided at the FH and SH) are left out.
    """
    dk_tw = geom_rows(DK, t_LN_nm, W_wg_nm)
    return plot_delta_k_curves(dk_tw, geom_rows(FLAT, t_LN_nm, W_wg_nm), "etch_depth_nm",
                               etch_colors(dk_tw["etch_depth_nm"].unique()), ETCH_LEGEND_TITLE,
                               geom_title(t_LN_nm, W_wg_nm), marker_halo=True)


for _fig in globals().get("FIGS", {}).values():  # re-running this cell: close the previous run's figures
    plt.close(_fig)
FIGS = {}
if not (SAVE_FIGS or SHOW_FIGS):
    print("section 3: SAVE_FIGS and SHOW_FIGS are both False, so no Delta_k figures were made")
else:
    for (t_LN, W), dk_tw in DK.groupby(["t_LN_nm", "W_wg_nm"]):
        if dk_tw["delta_k_rad_per_um"].isna().all():
            continue
        fig, ax = plot_delta_k(t_LN, W)
        if SAVE_FIGS:
            fig.savefig(os.path.join(tLN_dir(t_LN), f"delta_k_TE00_SHG_tLN{t_LN}nm_W{W}nm_suspended.svg"),
                        dpi=DPI, transparent=True)
        if SHOW_FIGS:
            FIGS[(t_LN, W)] = fig
        else:
            plt.close(fig)
    if SHOW_FIGS:
        plt.show()
    if SAVE_FIGS:
        print(f"saved {DK.groupby(['t_LN_nm', 'W_wg_nm'])['delta_k_rad_per_um'].count().gt(0).sum()} Delta_k figures "
              f"to {OUT_DIR}{os.sep}tLN<t_LN>nm")


#%% 3b. SHG group-velocity mismatch at lambda_FH = GVM_MISMATCH_WAV: one W_wg x etch-depth map per t_LN
# GVM = 1/v_g,SH - 1/v_g,FH = (n_g,SH - n_g,FH) / c (gvm_shg, analyze_sims_common.py), TE00 FH at GVM_MISMATCH_WAV and
# TE00 SH at half of it. n_g is the solver's group index, interpolated as in delta_k_TE00, so GVM = 0 exactly at a flat
# point (section 2b) at this FH wavelength.
# One row per (t_LN, W_wg, etch depth): lam_FH_nm, lam_SH_nm, ng_FH, ng_SH, dng, gvm_fs_per_mm, te_frac_min
GVM = pd.DataFrame([{**dict(zip(GEOM_KEYS, g)), **gvm_shg(load_tracks(*g, "TE00"), GVM_MISMATCH_WAV)}
                    for g in GEOMS.index])
GVM_CLIM = (np.nanmin(GVM["gvm_fs_per_mm"]), np.nanmax(GVM["gvm_fs_per_mm"]))  # one color scale for every t_LN
print_tables(GVM.set_index(GEOM_KEYS)["gvm_fs_per_mm"].round(0),
             f"GVM = 1/v_g,SH - 1/v_g,FH [fs/mm], TE00 FH at {GVM_MISMATCH_WAV:g} nm, TE00 SH at "
             f"{GVM_MISMATCH_WAV / 2:g} nm (NaN: TE00 not guided at the FH or SH)")
print(f"color scale of the maps (all t_LN): {GVM_CLIM[0]:.0f}-{GVM_CLIM[1]:.0f} fs/mm")
_hyb = GVM[GVM["te_frac_min"] < TE_FRAC_MIN]
if len(_hyb):
    print(f"{len(_hyb)} of {len(GVM)} geometries have a TE/TM anticrossing at the FH or SH (te_frac < {TE_FRAC_MIN:g}: "
          "n_g uncertain), hatched in the maps")


def plot_gvm_map(gvm_t, t_LN_nm, clim):
    """
    GVM map of one t_LN (gvm_t: its GVM rows): one cell per (W_wg, etch depth), rows the etch depths simulated at this
    t_LN, colored by GVM on the inferno scale clim = (low, high) [fs/mm] and labelled with its value. Hatched: TE/TM
    anticrossing at the FH or SH (te_frac < TE_FRAC_MIN: n_g uncertain); grey: TE00 not guided at the FH or SH (slab
    leakage or cutoff), or not simulated.
    """
    etches = ETCHES_BY_TLN[t_LN_nm]
    fig, ax = plt.subplots(figsize=FIGSIZE, tight_layout=True)
    grid = lambda col: (gvm_t.pivot(index="etch_depth_nm", columns="W_wg_nm", values=col)
                        .reindex(index=etches, columns=W_WG_NM).to_numpy(dtype=float))
    gvm, te_min = grid("gvm_fs_per_mm"), grid("te_frac_min")
    cmap, norm = plt.get_cmap("inferno").with_extremes(bad="0.85"), plt.Normalize(*clim)
    mesh = ax.pcolormesh(W_WG_NM, etches, np.ma.masked_invalid(gvm), cmap=cmap, norm=norm, shading="nearest")
    dW, dE = np.diff(W_WG_NM).min(), np.diff(etches).min()  # cell size
    hatched = False
    for i, E in enumerate(etches):
        for j, W in enumerate(W_WG_NM):
            if not np.isfinite(gvm[i, j]):
                continue
            r, g, b, _ = cmap(norm(gvm[i, j]))
            ax.text(W, E, f"{gvm[i, j]:.0f}", ha="center", va="center", fontsize=TICK_FS - 3, zorder=4,
                    color="k" if 0.299 * r + 0.587 * g + 0.114 * b > 0.5 else "w")  # dark text on bright cells
            if te_min[i, j] < TE_FRAC_MIN:
                ax.add_patch(Rectangle((W - dW / 2, E - dE / 2), dW, dE, fill=False, hatch="///", hatchcolor="0.55",
                                       lw=0, zorder=3))
                hatched = True
    ax.set_xticks(W_WG_NM)
    ax.set_yticks(etches)
    ax.set_xlabel(r"$W_{wg}$ (nm)", fontsize=LABEL_FS)
    ax.set_ylabel(rf"etch depth (nm), slab = {t_LN_nm} nm $-$ etch depth", fontsize=LABEL_FS)
    ax.tick_params(labelsize=TICK_FS)
    ax.set_title(rf"$t_{{LN}}$ = {t_LN_nm} nm, suspended: TE00 SHG group-velocity mismatch at "
                 rf"$\lambda_{{FH}}$ = {GVM_MISMATCH_WAV:g} nm ($\lambda_{{SH}}$ = {GVM_MISMATCH_WAV / 2:g} nm)"
                 + "\ngrey: TE00 not guided at the FH or SH"
                 + (f"; hatched: TE/TM anticrossing at the FH or SH (te_frac < {TE_FRAC_MIN:g}: $n_g$ uncertain)"
                    if hatched else ""), fontsize=TITLE_FS)
    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label(r"GVM $= 1/v_{g,SH} - 1/v_{g,FH}$ (fs/mm)", fontsize=LABEL_FS)
    cbar.ax.tick_params(labelsize=TICK_FS)
    return fig, ax


for _fig in globals().get("GVM_FIGS", {}).values():  # re-running this cell: close the previous run's figures
    plt.close(_fig)
GVM_FIGS = {}
for t_LN, gvm_t in GVM.groupby("t_LN_nm"):
    fig, ax = plot_gvm_map(gvm_t, t_LN, GVM_CLIM)
    GVM_FIGS[t_LN] = fig
    if SAVE_FIGS:
        fig.savefig(os.path.join(tLN_dir(t_LN), f"gvm_TE00_SHG_FH{GVM_MISMATCH_WAV:g}nm_tLN{t_LN}nm_suspended.svg"),
                    dpi=DPI, transparent=True)
plt.show()
if SAVE_FIGS:
    print(f"saved {len(GVM_FIGS)} GVM maps to {OUT_DIR}{os.sep}tLN<t_LN>nm")
if SAVE_TABLES:
    os.makedirs(OUT_DIR, exist_ok=True)
    _name = f"gvm_TE00_SHG_FH{GVM_MISMATCH_WAV:g}nm_suspended.csv"
    GVM.to_csv(os.path.join(OUT_DIR, _name), index=False, float_format="%.8g")
    print(f"saved {_name} ({len(GVM)} rows) to {OUT_DIR}")


#%% 4. SH transfer function sinc^2(Delta_k_QPM L_pol / 2) of devices poled at the flat points
# One device per (t_LN, W_wg, etch depth, flat point) to plot; TF_CURVES[i] is the transfer function of DEVICES row i
if FLAT_SETTINGS != (STITCH_SEAMS, REPICK_TE00, BLACK_X_CUTOFF_MARGIN_NM):
    raise RuntimeError("STITCH_SEAMS, REPICK_TE00 or BLACK_X_CUTOFF_MARGIN_NM changed since FLAT was computed: "
                       "re-run sections 2-2b")
dev_rows, TF_CURVES = [], []
for t_LN, cfg in TF_WIDTHS.items():
    for W in cfg["widths"]:
        etches = GEOMS.xs((t_LN, W), level=["t_LN_nm", "W_wg_nm"]).index if (t_LN, W) in GEOMS.index else []
        if not len(etches):
            raise KeyError(f"TF_WIDTHS: no simulated geometry t_LN = {t_LN} nm, W_wg = {W} nm")
        for E in etches:
            pts = geom_rows(FLAT, t_LN, W, E)
            pts = pts[pts["best"] | cfg["red_x"]]
            if pts.empty:  # no Delta_k (NO_DK_GEOMS)
                continue
            te00 = load_tracks(t_LN, W, E, "TE00")
            dk_geom = geom_rows(DK, t_LN, W, E)
            for _, p in pts.sort_values("best", ascending=False).iterrows():  # black X first
                curve, info = sh_transfer(te00, dk_geom, p, L_POL_UM)
                # te_frac_min_nodes: lowest TE00 polarization purity of the solver nodes bracketing lambda_0 (FH) and
                # lambda_0 / 2 (SH); below TE_FRAC_MIN a wave sits on a TE/TM anticrossing that the 20 nm solver grid
                # does not resolve, so Delta_k there (and the curve shape) depends on the interpolation, and sinc^2 is
                # optimistic (it ignores the reduced mode overlap)
                te_min = min(te_frac_nodes_min(te00, p["lam_FH_nm"]), te_frac_nodes_min(te00, p["lam_SH_nm"]))
                dev_rows.append({"t_LN_nm": t_LN, "W_wg_nm": W, "etch_depth_nm": E,
                                 "x_point": "black" if p["best"] else "red", "kind": p["kind"], **info,
                                 "te_frac_min_nodes": float(te_min)})
                TF_CURVES.append(curve)
if not dev_rows:
    raise ValueError("TF_WIDTHS selects no geometries with a Delta_k: nothing for section 4 to compute")
DEVICES = pd.DataFrame(dev_rows)
DEV_SETTINGS = (L_POL_MM, STITCH_SEAMS, REPICK_TE00)  # what DEVICES / TF_CURVES were computed with (checked in section 5)

_black = DEVICES[DEVICES["x_point"] == "black"].set_index(GEOM_KEYS)
print(f"L_pol = {L_POL_MM:g} mm: {len(DEVICES)} devices ({(DEVICES['x_point'] == 'red').sum()} at red X's)")
print_tables(_black["fwhm_FH_nm"].round(1), "FWHM (FH) of the device poled at the black X [nm] (NaN: runs off the data, "
             "or no Delta_k)")
print_tables(_black["period_um"].round(3), "Poling period of the device poled at the black X [um]")
_multi = DEVICES[DEVICES["n_lobes_above_half"] > 1]
if len(_multi):
    print(f"NOTE: {len(_multi)} devices also phase-match other wavelengths (n_lobes_above_half > 1), e.g. "
          f"{[tuple(r) for r in _multi[GEOM_KEYS].head(5).itertuples(index=False)]}")
if (DEVICES["samples_per_fwhm"] < 20).any():
    print("WARNING: some peaks have < 20 samples across their FWHM: lower TF_PHASE_STEP (analyze_sims_common.py)")
if DEVICES["fwhm_FH_nm"].isna().any():
    print("NOTE: NaN FWHM = the main lobe runs off the 800-2000 nm range or into a TE00 cutoff (either end)")
_hybrid = DEVICES[DEVICES["te_frac_min_nodes"] < TE_FRAC_MIN]
if len(_hybrid):
    print(f"NOTE: {len(_hybrid)} devices are poled on a TE/TM anticrossing (te_frac < {TE_FRAC_MIN:g} at a solver node "
          f"bracketing the FH or SH wavelength), so their transfer function is uncertain and optimistic (* in the "
          f"legends):")
    print(_hybrid.groupby(["t_LN_nm", "W_wg_nm", "x_point"])
          .agg(etch_depth_nm=("etch_depth_nm", lambda c: ", ".join(map(str, c))),
               lam0_FH_nm=("lam0_FH_nm", lambda v: f"{v.min():g}-{v.max():g}"),
               te_frac_min=("te_frac_min_nodes", "min")).round(3).to_string())


#%% 5. Plot the SH transfer functions: one figure per (t_LN, W_wg), one device per etch depth, full range and zoomed
def plot_sh_transfer(t_LN_nm, W_wg_nm, zoom=False):
    """
    SH transfer functions of the devices of one (t_LN, W_wg) (its DEVICES rows and TF_CURVES), one per etch depth, with
    the SH wavelength twin axis. Solid: poled for the black X; dashed: poled for a red X. Legend: etch depth, poling
    period and FWHM (in FH wavelength); * marks a device poled on a TE/TM anticrossing (te_frac_min_nodes <
    TE_FRAC_MIN), explained in a second title line. zoom: zoom to the main lobes (zoom_window), widened to round FH
    ticks (the SH ticks are half of them, so both axes stay aligned); else the full 800-2000 nm. A device with no
    half-max edge at all (its Delta_k curve is a single FH point: TE00 starts at exactly half of 2000 nm) does not set
    the zoom; it would widen it to the full range.
    """
    dev_tw = geom_rows(DEVICES, t_LN_nm, W_wg_nm)
    has_edge = dev_tw[["lobe_lo_FH_nm", "lobe_hi_FH_nm"]].notna().any(axis=1)
    fwhm = lambda d: fmt_3sig(d["fwhm_FH_nm"]) + (" nm" if np.isfinite(d["fwhm_FH_nm"]) else "")
    star = lambda d: "*" if d["te_frac_min_nodes"] < TE_FRAC_MIN else ""
    title = geom_title(t_LN_nm, W_wg_nm) + rf", $L_{{pol}}$ = {L_POL_MM:g} mm"
    if (dev_tw["te_frac_min_nodes"] < TE_FRAC_MIN).any():
        title += f"\n* poled on a TE/TM anticrossing (te_frac < {TE_FRAC_MIN:g}): transfer function uncertain"
    return plot_transfer_curves(
        dev_tw, [TF_CURVES[i] for i in dev_tw.index], "lam_FH_nm", setup_wavelength_axes, (LAM_FH_NM[0], LAM_FH_NM[-1]),
        r"SH transfer function $\mathrm{sinc}^2(\Delta k_{QPM} L_{pol}/2)$", title,
        "etch_depth_nm", etch_colors(dev_tw["etch_depth_nm"].unique()), ETCH_LEGEND_TITLE,
        label=lambda d: rf"{d['etch_depth_nm']}{star(d)}, $\Lambda$ = {d['period_um']:.3f} µm, FWHM (FH) = {fwhm(d)}",
        xlim=zoom_window(dev_tw[has_edge] if has_edge.any() else dev_tw) if zoom else None)


if DEV_SETTINGS != (L_POL_MM, STITCH_SEAMS, REPICK_TE00):
    raise RuntimeError("L_POL_MM, STITCH_SEAMS or REPICK_TE00 changed since section 4 computed the devices: re-run "
                       "section 4 first")
for _fig in globals().get("TF_FIGS", {}).values():  # re-running this cell: close the previous run's figures
    plt.close(_fig)
TF_FIGS = {}
if not (SAVE_FIGS or SHOW_FIGS):
    print("section 5: SAVE_FIGS and SHOW_FIGS are both False, so no transfer-function figures were made")
else:
    for (t_LN, W), _ in DEVICES.groupby(["t_LN_nm", "W_wg_nm"]):
        for zoom in (False, True):
            fig, ax = plot_sh_transfer(t_LN, W, zoom=zoom)
            if SAVE_FIGS:
                name = f"sh_transfer_TE00_SHG_tLN{t_LN}nm_W{W}nm_Lpol{L_POL_MM:g}mm_suspended"
                fig.savefig(os.path.join(tLN_dir(t_LN), name + ("_zoom" if zoom else "") + ".svg"),
                            dpi=DPI, transparent=True)
            if SHOW_FIGS:
                TF_FIGS[(t_LN, W, zoom)] = fig
            else:
                plt.close(fig)
    if SHOW_FIGS:
        plt.show()
    if SAVE_FIGS:
        n_tw = DEVICES.groupby(["t_LN_nm", "W_wg_nm"]).ngroups
        print(f"saved {n_tw} full-range and {n_tw} zoomed SH transfer-function figures (L_pol = {L_POL_MM:g} mm) "
              f"to {OUT_DIR}{os.sep}tLN<t_LN>nm")


#%% 6. Save the SHG tables
if SAVE_TABLES:
    os.makedirs(OUT_DIR, exist_ok=True)
    GEOMS.to_csv(os.path.join(OUT_DIR, "geometries.csv"))
    REPICKED.to_csv(os.path.join(OUT_DIR, "te00_repicked_points.csv"), index=False)
    table = DK[(DK["lam_FH_nm"] % TABLE_STEP_NM == 0)].dropna(subset=["delta_k_rad_per_um"])
    table.to_csv(os.path.join(OUT_DIR, "delta_k_TE00_SHG_suspended.csv"), index=False, float_format="%.8g")
    FLAT.to_csv(os.path.join(OUT_DIR, "flat_points_TE00_SHG_suspended.csv"), index=False, float_format="%.8g")
    dev_name = f"sh_transfer_devices_Lpol{L_POL_MM:g}mm_suspended.csv"
    DEVICES.to_csv(os.path.join(OUT_DIR, dev_name), index=False, float_format="%.8g")
    print(f"saved geometries.csv, te00_repicked_points.csv ({len(REPICKED)} rows), delta_k_TE00_SHG_suspended.csv "
          f"({len(table)} rows), flat_points_TE00_SHG_suspended.csv ({len(FLAT)} rows) and {dev_name} "
          f"({len(DEVICES)} rows) to {OUT_DIR}")


#%% 7. 2D SFG: Delta_k(lambda_1, lambda_2) with both wavelengths free (400-2000 nm): one map per geometry, 2D flat points
LAM2D_NM = np.arange(LAM_SOLVED_NM[0], LAM_SOLVED_NM[1] + SFG2D_STEP_NM / 2, SFG2D_STEP_NM)  # both map axes [nm]
SFG2D_DIR = os.path.join(OUT_DIR, "sfg_2d")  # one tLN<t>nm subfolder per t_LN; W_wg and etch depth in the file names
FLAT2D_MERGE_NM = 20  # flat cells closer than this belong to one flat region (broad valleys come out fragmented)
FLAT2D_GRAD_TOL = 1e-7  # [rad/um per nm] a refined point counts as stationary only if |grad Delta_k| < this
# The maps (sfg2d_maps), their 2D flat points (sfg2d_flat_points: grad Delta_k = 0, with the edge / anticrossing /
# under-resolution checks set by the SFG2D_* constants at the top) and the map plot (plot_sfg2d_map: inferno, poling-
# period contours and colorbar axis, lambda_1 = lambda_2 diagonal, flat points as X's) are in analyze_sfg_common.py, as
# for analyze_airclad_sims.py section 11. sfg2d_geometry_job (ibid.) does all three for one geometry; run_jobs
# (analyze_sims_common.py) runs one per geometry in SFG2D_N_WORKERS worker processes.
# Geometries with no SHG Delta_k (NO_DK_GEOMS, section 2) have no SFG Delta_k either (lambda_3 <= 1000 nm lies below
# their TE00 slab-leakage cutoff everywhere on the map): they get no map
SFG2D_GEOMS = [g for g in GEOMS.index if g not in set(NO_DK_GEOMS)]


def sfg2d_dir(t_LN_nm):
    """Output subfolder of one t_LN's 2D-SFG figures (created if missing)."""
    sub_dir = os.path.join(SFG2D_DIR, f"tLN{t_LN_nm}nm")
    os.makedirs(sub_dir, exist_ok=True)
    return sub_dir


def sfg2d_label(t_LN_nm, W_wg_nm, etch_depth_nm):
    """The geometry part of the 2D-SFG figure titles."""
    return (rf"$t_{{LN}}$ = {t_LN_nm} nm, $W_{{wg}}$ = {W_wg_nm} nm, etch depth {etch_depth_nm} nm "
            rf"(slab {t_LN_nm - etch_depth_nm} nm), suspended")


def sfg2d_workers():
    """Worker processes for sections 7-8: SFG2D_N_WORKERS (at most one per CPU), or none (1) to show the figures."""
    return 1 if SHOW_SFG2D_FIGS else min(SFG2D_N_WORKERS, os.cpu_count() or 1)


def workers_note(n_workers, seconds):
    """'computed in <s> s (<n> worker processes)' for the section summaries."""
    return f"computed in {seconds:.0f} s (" + (f"{n_workers} worker processes)" if n_workers > 1 else "in this process)")


for _fig in globals().get("SFG2D_MAP_FIGS", {}).values():  # re-running this cell: close the previous run's figures
    plt.close(_fig)
SFG2D_MAP_FIGS = {}
if NO_DK_GEOMS:
    print(f"2D SFG: {len(NO_DK_GEOMS)} geometries without a Delta_k anywhere get no map (TE00 never guided at all "
          f"three waves; section 2 lists them)")
_map_job = partial(sfg2d_geometry_job, lam_grid_nm=LAM2D_NM, stitch=STITCH_SEAMS, edge_margin_nm=SFG2D_EDGE_MARGIN_NM,
                   te_frac_min=SFG2D_TE_FRAC_MIN, ng_gap_max=SFG2D_NG_GAP_MAX, merge_nm=FLAT2D_MERGE_NM,
                   grad_tol=FLAT2D_GRAD_TOL, label_step_um=SFG2D_PERIOD_LABEL_STEP_UM,
                   fine_step_um=SFG2D_PERIOD_FINE_STEP_UM, dpi=DPI, keep_fig=SHOW_SFG2D_FIGS, repick=REPICK_TE00)
_map_jobs = [(GEOMS.loc[(t_LN, W, E), "fpath_tracks"], sfg2d_label(t_LN, W, E),  # (tracks file, title, figure path)
              os.path.join(sfg2d_dir(t_LN), f"sfg2d_delta_k_TE00_tLN{t_LN}nm_W{W}nm_etch{E}nm_suspended.svg")
              if SAVE_FIGS else None) for t_LN, W, E in SFG2D_GEOMS]
_t0, _n_workers = time.time(), sfg2d_workers()
flat2d_rows, flat2d_dropped = [], []
for (t_LN, W, E), (flat2d, _dropped, fig) in zip(SFG2D_GEOMS, run_jobs(_map_job, _map_jobs, _n_workers)):
    flat2d_dropped += [(t_LN, W, E, *p) for p in _dropped]
    flat2d_rows.append(flat2d.assign(t_LN_nm=t_LN, W_wg_nm=W, etch_depth_nm=E))
    if fig is not None:  # SHOW_SFG2D_FIGS
        SFG2D_MAP_FIGS[(t_LN, W, E)] = fig
print(f"2D-SFG maps and flat points of {len(SFG2D_GEOMS)} geometries {workers_note(_n_workers, time.time() - _t0)}")
_cols = GEOM_KEYS + FLAT2D_COLUMNS
SFG2D_FLAT = pd.concat([f for f in flat2d_rows if len(f)] or [pd.DataFrame(columns=_cols)], ignore_index=True)[_cols]
SFG2D_SETTINGS = (SFG2D_STEP_NM, SFG2D_EDGE_MARGIN_NM, SFG2D_TE_FRAC_MIN, SFG2D_NG_GAP_MAX, STITCH_SEAMS,
                  REPICK_TE00)  # what SFG2D_FLAT was computed with (checked in section 8)
if SHOW_SFG2D_FIGS:
    plt.show()

_off_diag = np.abs(SFG2D_FLAT["lam1_nm"] - SFG2D_FLAT["lam2_nm"]) > 1
print(f"2D SFG: {len(SFG2D_FLAT)} reliable flat points (grad Delta_k = 0) in {SFG2D_FLAT.groupby(GEOM_KEYS).ngroups} "
      f"of {len(SFG2D_GEOMS)} mapped geometries, {_off_diag.sum()} of them off the lambda_1 = lambda_2 (SHG) diagonal")
if len(SFG2D_FLAT):
    print_tables(SFG2D_FLAT.groupby(GEOM_KEYS).size()
                 .reindex(pd.MultiIndex.from_tuples(SFG2D_GEOMS, names=GEOM_KEYS), fill_value=0),
                 "Number of reliable 2D flat points (each gets a transfer function in section 8; NaN: no map)")
    _best = SFG2D_FLAT[SFG2D_FLAT["best"].astype(bool)].set_index(GEOM_KEYS)
    print_tables(_best.apply(lambda r: f"{r['lam1_nm']:.0f}/{r['lam2_nm']:.0f}", axis=1),
                 "lambda_1/lambda_2 of the best 2D flat point (black X) [nm] (NaN: no reliable flat point)")
    if _off_diag.any():
        print("\n2D flat points off the lambda_1 = lambda_2 diagonal (non-degenerate SFG, lambda_1 < lambda_2):")
        print(SFG2D_FLAT[_off_diag][GEOM_KEYS + ["lam1_nm", "lam2_nm", "lam3_nm", "period_um", "te_frac_min",
                                                 "region_extent_nm", "best"]]
              .round({"lam1_nm": 1, "lam2_nm": 1, "lam3_nm": 1, "period_um": 3, "te_frac_min": 2, "region_extent_nm": 0})
              .to_string(index=False))
        print("(region_extent_nm: size of the connected flat region the point represents; large = an extended flat "
              "valley)")
    print("(diagonal points use the group index of the interpolated n_eff; section 2b's SHG flat points use a separate "
          "spline of the solver n_g, so where Delta_k is very flat the two can differ by ~15 nm)")
if flat2d_dropped:
    print(f"NOTE: {len(flat2d_dropped)} sign changes of grad Delta_k without a common zero (not flat points) dropped, "
          f"(t_LN, W_wg, etch depth, lambda_1, lambda_2) e.g. {flat2d_dropped[:5]}")
if not (SAVE_FIGS or SHOW_SFG2D_FIGS):
    print("section 7: SAVE_FIGS and SHOW_SFG2D_FIGS are both False, so no 2D-SFG maps were made")
if SAVE_FIGS:
    print(f"saved {len(SFG2D_GEOMS)} 2D-SFG Delta_k maps to {SFG2D_DIR}{os.sep}tLN<t_LN>nm")


#%% 8. 2D SFG transfer functions: at each 2D flat point, the shorter wavelength fixed and the longer one tuned
SFG2D_TF_STEP_NM = 0.1  # coarse grid of the tuned wavelength [nm] (refined where the transfer function is non-zero)
LAM2D_TF_NM = np.linspace(LAM_SOLVED_NM[0], LAM_SOLVED_NM[1],
                          int(round((LAM_SOLVED_NM[1] - LAM_SOLVED_NM[0]) / SFG2D_TF_STEP_NM)) + 1)
# sfg2d_transfer (Delta_k_QPM = 0 at the flat point; the shorter wavelength fixed, the longer one tuned over
# LAM2D_TF_NM) and plot_sfg2d_transfer (zoomed to the peak, lambda_3 on top, grey bands where a wave is on a TE/TM
# anticrossing): analyze_sfg_common.py, as for analyze_airclad_sims.py section 12. sfg2d_device_job (ibid.) computes,
# plots and saves one device; run_jobs runs one per device in SFG2D_N_WORKERS worker processes


def sfg2d_tf_name(dev):
    """File name of one 2D-SFG device's transfer-function figure (a SFG2D_DEVICES row, or a dict with its columns)."""
    return (f"sfg2d_transfer_TE00_tLN{dev['t_LN_nm']}nm_W{dev['W_wg_nm']}nm_etch{dev['etch_depth_nm']}nm_fixed-"
            f"{dev['lam_fixed_nm']:.1f}nm_Lpol{L_POL_MM:g}mm_suspended.svg")


if SFG2D_SETTINGS != (SFG2D_STEP_NM, SFG2D_EDGE_MARGIN_NM, SFG2D_TE_FRAC_MIN, SFG2D_NG_GAP_MAX, STITCH_SEAMS,
                      REPICK_TE00):
    raise RuntimeError("2D-SFG constants, STITCH_SEAMS or REPICK_TE00 changed since section 7 found the flat points: "
                       "re-run section 7")
for _fig in globals().get("SFG2D_TF_FIGS", {}).values():  # re-running this cell: close the previous run's figures
    plt.close(_fig)
SFG2D_TF_FIGS = {}
if SAVE_FIGS:  # this L_pol's transfer plots from earlier runs: their fixed wavelengths may differ now (stale)
    stale = glob.glob(os.path.join(glob.escape(SFG2D_DIR), "tLN*nm", f"sfg2d_transfer_TE00_tLN*nm_W*nm_etch*nm_"
                                                                      f"fixed-*nm_Lpol{L_POL_MM:g}mm_suspended.svg"))
    for f in stale:
        os.remove(f)
    if stale:
        print(f"removed {len(stale)} 2D-SFG transfer plots (L_pol = {L_POL_MM:g} mm) from an earlier run before saving")
_tf_job = partial(sfg2d_device_job, L_um=L_POL_UM, lam_tf_nm=LAM2D_TF_NM, stitch=STITCH_SEAMS,
                  te_frac_min=SFG2D_TE_FRAC_MIN, ng_gap_max=SFG2D_NG_GAP_MAX, L_pol_mm=L_POL_MM,
                  curve_col="etch_depth_nm", legend_title=ETCH_LEGEND_TITLE, dpi=DPI, keep_fig=SHOW_SFG2D_FIGS,
                  repick=REPICK_TE00)
_tf_jobs = []  # one per 2D flat point: (tracks file, flat point, device keys, title, color, figure path)
for _, fp in SFG2D_FLAT.iterrows():
    t_LN, W, E = (int(fp[k]) for k in GEOM_KEYS)
    keys = {"t_LN_nm": t_LN, "W_wg_nm": W, "etch_depth_nm": E, "x_point": "black" if fp["best"] else "red"}
    # sfg2d_transfer fixes lambda_1 of the flat point (the shorter wavelength): it names the figure
    path = (os.path.join(sfg2d_dir(t_LN), sfg2d_tf_name({**keys, "lam_fixed_nm": float(fp["lam1_nm"])}))
            if SAVE_FIGS else None)
    _tf_jobs.append((GEOMS.loc[(t_LN, W, E), "fpath_tracks"], fp, keys, sfg2d_label(t_LN, W, E),
                     etch_colors([E])[E], path))
_t0, _n_workers = time.time(), sfg2d_workers()
sfg2d_rows, SFG2D_CURVES = [], []  # SFG2D_CURVES[i]: the transfer function of SFG2D_DEVICES row i
for i, (row, curve, fig) in enumerate(run_jobs(_tf_job, _tf_jobs, _n_workers)):
    sfg2d_rows.append(row)
    SFG2D_CURVES.append(curve)
    if fig is not None:  # SHOW_SFG2D_FIGS
        SFG2D_TF_FIGS[i] = fig
SFG2D_DEVICES = pd.DataFrame(sfg2d_rows)
if SHOW_SFG2D_FIGS:
    plt.show()
print(f"2D-SFG transfer functions of {len(SFG2D_DEVICES)} devices {workers_note(_n_workers, time.time() - _t0)}")
if SAVE_FIGS:
    print(f"saved {len(SFG2D_DEVICES)} 2D-SFG transfer-function figures to {SFG2D_DIR}{os.sep}tLN<t_LN>nm")
elif not SHOW_SFG2D_FIGS:
    print("section 8: SAVE_FIGS and SHOW_SFG2D_FIGS are both False, so no 2D-SFG transfer-function figures were made")

if len(SFG2D_DEVICES):
    print(f"2D SFG, L_pol = {L_POL_MM:g} mm: {len(SFG2D_DEVICES)} devices (one per 2D flat point; shorter wavelength "
          f"fixed, longer one tuned), {(SFG2D_DEVICES['x_point'] == 'red').sum()} of them at red X's")
    _black2d = SFG2D_DEVICES[SFG2D_DEVICES["x_point"] == "black"].set_index(GEOM_KEYS)
    print_tables(_black2d["period_um"].round(3), "Poling period of the device poled at the best 2D flat point [um]")
    print_tables(_black2d["fwhm_long_nm"].round(1), "FWHM (tuned wavelength) of the device poled at the best 2D flat "
                 "point [nm] (NaN: no flat point, or the main lobe runs off the tunable range)")
    if (SFG2D_DEVICES["samples_per_fwhm"] < 20).any():
        print("WARNING: some 2D-SFG peaks have < 20 samples across their FWHM: lower TF_PHASE_STEP (analyze_sims_common.py)")
    if SFG2D_DEVICES["fwhm_long_nm"].isna().any():
        print(f"NOTE: {SFG2D_DEVICES['fwhm_long_nm'].isna().sum()} devices have NaN FWHM: the main lobe runs off the "
              "tunable range (400-2000 nm, lambda_3 >= 400 nm, TE00 cutoffs); their plots give a lower bound")
    _multi2d = SFG2D_DEVICES[SFG2D_DEVICES["n_lobes_above_half"] > 1]
    if len(_multi2d):
        print(f"NOTE: {len(_multi2d)} devices also phase-match other tuned wavelengths (n_lobes_above_half > 1)")
    _unrel = SFG2D_DEVICES[~SFG2D_DEVICES["main_lobe_reliable"]]
    if len(_unrel):
        print(f"NOTE: the main lobe of {len(_unrel)} devices crosses a TE/TM anticrossing (grey bands in their plots), so "
              "its shape and FWHM are uncertain: (t_LN, W_wg, etch depth, fixed lambda)",
              [(t, W, E, round(l, 1)) for t, W, E, l in _unrel[GEOM_KEYS + ["lam_fixed_nm"]].itertuples(index=False)])
else:
    print("2D SFG: no flat points, so no transfer functions")

if SAVE_TABLES:
    os.makedirs(OUT_DIR, exist_ok=True)
    SFG2D_FLAT.to_csv(os.path.join(OUT_DIR, "sfg2d_flat_points_TE00_suspended.csv"), index=False,
                      float_format="%.8g")
    _name = f"sfg2d_transfer_devices_Lpol{L_POL_MM:g}mm_suspended.csv"
    SFG2D_DEVICES.to_csv(os.path.join(OUT_DIR, _name), index=False, float_format="%.8g")
    print(f"saved sfg2d_flat_points_TE00_suspended.csv ({len(SFG2D_FLAT)} rows) and {_name} "
          f"({len(SFG2D_DEVICES)} rows) to {OUT_DIR}")
