"""
TE00 -> TE00 SHG phase mismatch Delta_k(lambda) of the air-clad, undercut TFLN ridge sweeps (MPBX), its flat points,
and the SH transfer functions sinc^2(Delta_k_QPM L_pol / 2) of devices poled at those flat points: the SHG analysis of
analyze_airclad_sims.py (its sections 1-6) for a geometry where both the waveguide width W_wg and the undercut depth
t_undercut are swept at each LN thickness t_LN.

Sweeps (one folder per t_LN): t_LN = 400, 500, 600 nm, fully etched (etch depth = t_LN), W_wg = 300-2000 nm (100 nm
steps), 70 deg sidewall (from horizontal), no cladding (air), and the etch continued t_undercut = 200-2000 nm (200 nm
steps) into the SiO2 below the LN at the same angle, so the ridge sits on a SiO2 pedestal (geometry_gen/tfln_rib.py,
RibGeometryUndercut; t_undercut = 0 would be the plain air-clad ridge of analyze_airclad_sims.py). Each geometry was
solved at lambda = 400-2000 nm in 20 nm steps.

Figures (OUT_DIR = local_mode_solve/undercut_sim_results/), one subfolder tLN<t>nm per t_LN, and in it for each W_wg:
    delta_k_TE00_SHG_tLN<t>nm_W<W>nm_airclad_undercut.svg                Delta_k vs. lambda_FH, one curve per t_undercut
    sh_transfer_TE00_SHG_tLN<t>nm_W<W>nm_Lpol<L>mm_airclad_undercut.svg       SH transfer functions, 800-2000 nm
    sh_transfer_TE00_SHG_tLN<t>nm_W<W>nm_Lpol<L>mm_airclad_undercut_zoom.svg  the same, zoomed to the peaks
and, once per t_LN (section 3b):
    gvm_TE00_SHG_FH<lambda>nm_tLN<t>nm_airclad_undercut.svg    SHG group-velocity mismatch map, W_wg x t_undercut

Run it cell by cell (#%%) in VS Code / Spyder, or top to bottom: `python analyze_undercut_sims.py`.

Units: lengths in nm unless a name says _um; wavenumbers and Delta_k in rad/um; poling period in um.
Convention (same as qpm_tools.py): Delta_k = k_SH - 2 k_FH, first-order QPM poling period Lambda = 2 pi / Delta_k.
Helpers shared with analyze_airclad_sims.py (sweep loading, Delta_k, flat points, QPM transfer functions, plot
formatting) live in analyze_sims_common.py.
"""
#%% Imports and constants
import importlib
import os
import sys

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
importlib.reload(analyze_sims_common)  # re-running this cell picks up edits to the shared module
from matplotlib.patches import Rectangle
from analyze_sims_common import (DPI, FIGSIZE, LABEL_FS, LAM_FH_NM, MPBX_SIMS_DIR, TICK_FS, TITLE_FS,
                                 build_geometry_table, delta_k_TE00, flat_points, fmt_3sig, gvm_shg, plot_delta_k_curves,
                                 plot_transfer_curves, read_modes, read_seams, read_tracks, setup_wavelength_axes,
                                 sh_transfer, sweep_colors, te_frac_nodes_min, zoom_window)

SAVE_FIGS = True    # True: write each figure as .svg into OUT_DIR/tLN<t>nm/
SAVE_TABLES = False  # True: write the geometry, Delta_k, flat-point, GVM and SH-transfer device tables as .csv into OUT_DIR
SHOW_FIGS = False   # True: also display every per-(t_LN, W_wg) figure (3 per (t_LN, W_wg), 162 in all); False: only save
                    # them (the 3 GVM maps of section 3b are always displayed)

# Plot formatting (LABEL_FS, TITLE_FS, LEGEND_FS, TICK_FS, FIGSIZE, DPI), the FH reference lines (FH_REF_LINES_NM) and
# the SHG FH grid (LAM_FH_NM) are shared with analyze_airclad_sims.py: set them in analyze_sims_common.py
plt.rcParams["figure.max_open_warning"] = 0  # with SHOW_FIGS, one open figure per (t_LN, W_wg) per plot set is deliberate

# Each geometry was solved in wavelength chunks on different grids (seams at 600 / 1000 / 1300 / 1700 nm), which
# disagree slightly at the seams. True: offset each chunk so n_eff and n_g are continuous (stitch_chunks).
STITCH_SEAMS = True

# Flat points (section 2b): the black X is picked as in analyze_airclad_sims.py, the zero of dDelta_k/dlambda_SH with the
# smallest curvature. Narrow widths here have their TE00 cutoff below 2000 nm, and the FH group index dropping toward it
# can make a zero a few nm before the cutoff win by a small margin, although its main lobe runs into the cutoff (FWHM
# n/a). A number [nm]: zeros that close to the cutoff are not picked as the black X when the curve has another zero (they
# stay red X's). None: the airclad rule; section 2b lists the black X's within 20 nm of a cutoff.
BLACK_X_CUTOFF_MARGIN_NM = None
TE_FRAC_MIN = 0.9  # section 4 flags devices poled in a solver interval with te_frac below this (TE/TM anticrossing)

# Undercut colors: inferno over every simulated t_undercut (shallow: dark, deep: bright), so an undercut has the same
# color in every figure; stopped short of inferno's pale-yellow end, which barely shows on white
UNDERCUT_CMAP_RANGE = (0.0, 0.85)

# SH transfer-function plots (sections 4-5)
L_POL_MM = 4  # poled length of the device [mm]
L_POL_UM = L_POL_MM * 1e3
# Widths [nm] to plot for each t_LN [nm]: one figure per width, with one device per t_undercut, poled for that
# geometry's black X (best flat point); red_x=True also adds a dashed device poled for each of its red X's.
TF_WIDTHS = {
    400: {"widths": range(300, 2000 + 1, 100), "red_x": False},
    500: {"widths": range(300, 2000 + 1, 100), "red_x": False},
    600: {"widths": range(300, 2000 + 1, 100), "red_x": False},
}
ISOSBESTIC_PTS = [584.0, 570.0, 548.0, 525.0]  # isosbestic points to mark on the transfer plots [nm]

# SHG group-velocity mismatch maps (section 3b): TE00 fundamental (FH) at this wavelength, TE00 second harmonic (SH) at
# half of it; GVM = 1/v_g2 - 1/v_g1 = (n_g,SH - n_g,FH) / c (2: SH, 1: FH). One W_wg x t_undercut map per t_LN, all on
# one color scale; cells with te_frac < TE_FRAC_MIN at the FH or SH (TE/TM anticrossing: n_g uncertain) are hatched
GVM_MISMATCH_WAV = 577*2.0  # FH wavelength [nm]
if not LAM_FH_NM[0] <= GVM_MISMATCH_WAV <= LAM_FH_NM[-1]:
    raise ValueError(f"GVM_MISMATCH_WAV = {GVM_MISMATCH_WAV} nm: the FH and its SH must be solved, so it must lie in "
                     f"{LAM_FH_NM[0]:g}-{LAM_FH_NM[-1]:g} nm")

#%% Paths (MPBX_SIMS_DIR, in analyze_sims_common.py, depends on the platform)
SWEEP_DIRS = [os.path.join(MPBX_SIMS_DIR, d) for d in (
    "tLN400_etch400_w300-2000_sw70_cladair_undercut200-2000nm_11-26-23-58",
    "tLN500_etch500_w300-2000_sw70_cladair_undercut200-2000nm_11-28-01-09",
    "tLN600_etch600_w300-2000_sw70_cladair_undercut200-2000nm_11-29-12-38",
)]
for _d in SWEEP_DIRS:
    if not os.path.isdir(_d):
        raise FileNotFoundError(f"Sweep folder not found: {_d}")

# Outputs go next to this script, in local_mode_solve/undercut_sim_results/ (git-ignored)
OUT_DIR = os.path.join(HERE, "undercut_sim_results")

print("sweeps:  " + "\n         ".join(SWEEP_DIRS) + f"\noutputs: {OUT_DIR}")


#%% 1. Geometry table: one row per (t_LN, W_wg, t_undercut), with the paths of that geometry's result files
GEOM_KEYS = ["t_LN_nm", "W_wg_nm", "t_undercut_nm"]  # the index of GEOMS, and the leading columns of DK, FLAT, DEVICES


def load_seams(t_LN_nm, W_wg_nm, t_undercut_nm):
    """Chunk seams of one geometry (read_seams). Columns: lam_um, target, chunk_lo, chunk_hi, dneff, dng."""
    return read_seams(GEOMS.loc[(t_LN_nm, W_wg_nm, t_undercut_nm), "fpath_tracks"])


def load_tracks(t_LN_nm, W_wg_nm, t_undercut_nm, target="TE00", stitch=None):
    """
    Tracked mode branch `target` (TE00, TM00, TE10, ...; None = all) of one geometry, sorted by wavelength (read_tracks).
    A row exists only where that mode is guided, so the branch ends at its cutoff.
    stitch (default STITCH_SEAMS): make n_eff and n_g continuous across the solver's chunk seams (stitch_chunks).
    Columns: target, lam_um, lam_nm, chunk, mode, neff, ng, te_frac, edge_frac, flags (+ neff_offset, ng_offset).
    """
    return read_tracks(GEOMS.loc[(t_LN_nm, W_wg_nm, t_undercut_nm), "fpath_tracks"], target,
                       STITCH_SEAMS if stitch is None else stitch)


def load_modes(t_LN_nm, W_wg_nm, t_undercut_nm):
    """Every solved mode of one geometry: one row per (lambda, mode), modes ranked by descending n_eff."""
    return read_modes(GEOMS.loc[(t_LN_nm, W_wg_nm, t_undercut_nm), "fpath_modes"])


def geom_rows(df, t_LN_nm, W_wg_nm, t_undercut_nm=None):
    """The rows of a table with GEOM_KEYS columns (DK, FLAT, DEVICES) of one (t_LN, W_wg), or of one geometry."""
    sel = (df["t_LN_nm"] == t_LN_nm) & (df["W_wg_nm"] == W_wg_nm)
    if t_undercut_nm is not None:
        sel &= df["t_undercut_nm"] == t_undercut_nm
    return df[sel]


def print_tables(values, what):
    """Print values (a Series indexed by GEOM_KEYS) as one W_wg x t_undercut table per t_LN."""
    print(f"\n{what}:")
    for t_LN, v in values.groupby(level="t_LN_nm"):
        print(f"t_LN = {t_LN} nm (rows: W_wg [nm], columns: t_undercut [nm])")
        print(v.droplevel("t_LN_nm").unstack("t_undercut_nm").to_string())


# One row per (t_LN, W_wg, t_undercut): etch_depth_nm, sidewall_deg, t_clad_nm and the result-file paths
GEOMS = build_geometry_table(SWEEP_DIRS, index=GEOM_KEYS)

# The undercut sweeps by construction: full etch, 70 deg sidewall, no cladding, an undercut
assert (GEOMS["etch_depth_nm"] == GEOMS.index.get_level_values("t_LN_nm")).all()
assert (GEOMS["sidewall_deg"] == 70).all() and (GEOMS["t_clad_nm"] == 0).all()
assert (GEOMS.index.get_level_values("t_undercut_nm") > 0).all()

if STITCH_SEAMS:
    _offs = pd.concat([load_tracks(t, W, U, "TE00")[["chunk", "neff_offset", "ng_offset"]] for t, W, U in GEOMS.index])
    print(f"TE00 chunk seams stitched: |n_eff offset| up to {_offs['neff_offset'].abs().max():.1e}, "
          f"|n_g offset| up to {_offs['ng_offset'].abs().max():.1e}; "
          f"{_offs['neff_offset'].isna().sum()} points in chunks with no seam to align to (left as solved)")

T_LN_NM, W_WG_NM, UC_NM = (np.sort(GEOMS.index.unique(k).to_numpy()) for k in GEOM_KEYS)
print(f"{len(GEOMS)} geometries: t_LN = {T_LN_NM.tolist()} nm, W_wg = {W_WG_NM.min()}-{W_WG_NM.max()} nm "
      f"({len(W_WG_NM)} widths), t_undercut = {UC_NM.min()}-{UC_NM.max()} nm ({len(UC_NM)} undercuts)")
if len(GEOMS) < len(T_LN_NM) * len(W_WG_NM) * len(UC_NM):
    _missing = sorted(set(pd.MultiIndex.from_product([T_LN_NM, W_WG_NM, UC_NM])) - set(GEOMS.index))
    print(f"NOTE: not a full grid, {len(_missing)} (t_LN, W_wg, t_undercut) not simulated, e.g. {_missing[:5]}")
print(GEOMS.drop(columns=["fpath_tracks", "fpath_modes"]).head())

# Example query, e.g. the TE00 dispersion of t_LN = 500 nm, W_wg = 1200 nm, t_undercut = 1000 nm:
# te00 = load_tracks(500, 1200, 1000, "TE00"); te00.plot(x="lam_nm", y="neff")


#%% 2. Delta_k(lambda) = k_SH - 2 k_FH (TE00 -> TE00) for every geometry
# FH grid: LAM_FH_NM (800-2000 nm, 1 nm steps; lambda_SH = lambda_FH / 2 spans 400-1000 nm), in analyze_sims_common.py
# Delta_k of one geometry: delta_k_TE00 (Hermite n_eff interpolation honouring the solver's n_g), ibid.
TABLE_STEP_NM = 10  # FH step of the saved Delta_k table [nm]

# One row per (t_LN, W_wg, t_undercut, lambda_FH); NaN rows (past the TE00 cutoff) are kept so the plotted lines break
DK = pd.concat([delta_k_TE00(load_tracks(t, W, U, "TE00"), LAM_FH_NM).assign(t_LN_nm=t, W_wg_nm=W, t_undercut_nm=U)
                for t, W, U in GEOMS.index], ignore_index=True)
DK = DK[GEOM_KEYS + [c for c in DK.columns if c not in GEOM_KEYS]]

valid = DK.dropna(subset=["delta_k_rad_per_um"])
if (valid["delta_k_rad_per_um"] <= 0).any():
    print("WARNING: Delta_k <= 0 somewhere: the poling-period axis is undefined there")
print(f"Delta_k range: {valid['delta_k_rad_per_um'].min():.3f} - {valid['delta_k_rad_per_um'].max():.3f} rad/um "
      f"(Lambda = {valid['period_um'].min():.3f} - {valid['period_um'].max():.3f} um)")
_no_dk = sorted(set(GEOMS.index) - set(valid.groupby(GEOM_KEYS).groups))
if _no_dk:
    print(f"NOTE: no guided TE00 at both FH and SH anywhere in 800-2000 nm (no Delta_k) for {_no_dk}")
print_tables(valid.groupby(GEOM_KEYS)["lam_FH_nm"].max().astype(int),
             "Longest FH wavelength with a guided TE00 at both FH and SH [nm] (TE00 cutoff; 2000 = not cut off)")
print_tables(DK[DK["lam_FH_nm"] == 1550].set_index(GEOM_KEYS)["period_um"].round(3),
             "Poling period at lambda_FH = 1550 nm [um] (NaN: TE00 cut off)")


#%% 2b. Flat points: where Delta_k is (near-)constant vs. wavelength
# flat_points (analyze_sims_common.py): every zero of dDelta_k/dlambda_SH (group-velocity matching) is a flat point
# (red X); the best (black X) is the zero with the smallest curvature, i.e. the widest SHG bandwidth. A curve with no
# zero (Delta_k monotonic) has one flat point: its smallest |dDelta_k/dlambda_SH|. BLACK_X_CUTOFF_MARGIN_NM: see the top.
FLAT = pd.concat([flat_points(d, BLACK_X_CUTOFF_MARGIN_NM) for _, d in DK.groupby(GEOM_KEYS)], ignore_index=True)
FLAT_SETTINGS = (STITCH_SEAMS, BLACK_X_CUTOFF_MARGIN_NM)  # what FLAT was computed with (checked in section 4)

n_zero = FLAT[FLAT["kind"] == "zero"].groupby(GEOM_KEYS).size()
print(f"{len(FLAT)} flat points: {len(n_zero)} curves have zeros of dDelta_k/dlambda_SH "
      f"({n_zero.value_counts().sort_index().to_dict()} curves with 1/2/3... zeros), "
      f"{(FLAT['kind'] == 'min_slope').sum()} are monotonic (min |slope| only)")
print_tables(FLAT[FLAT["best"]].set_index(GEOM_KEYS)["lam_FH_nm"].astype(int),
             "FH wavelength of the best flat point (black X) [nm]")

# Black X's just before a TE00 cutoff inside the FH grid: their main lobe likely runs into the cutoff (FWHM n/a)
_near_nm = 20 if BLACK_X_CUTOFF_MARGIN_NM is None else BLACK_X_CUTOFF_MARGIN_NM
_flat = FLAT.join(valid.groupby(GEOM_KEYS)["lam_FH_nm"].max().rename("cutoff_FH_nm"), on=GEOM_KEYS)
_flat = _flat[_flat["cutoff_FH_nm"] < LAM_FH_NM[-1]]
_near = _flat[_flat["best"] & (_flat["cutoff_FH_nm"] - _flat["lam_FH_nm"] <= _near_nm)]
if len(_near):
    _alt = _flat[~_flat["best"] & (_flat["cutoff_FH_nm"] - _flat["lam_FH_nm"] > _near_nm)]
    _near = _near.assign(other_zero_FH_nm=[", ".join(str(int(v)) for v in geom_rows(_alt, *g)["lam_FH_nm"]) or "-"
                                           for g in _near[GEOM_KEYS].itertuples(index=False)])
    print(f"\nNOTE: {len(_near)} black X's lie within {_near_nm:g} nm of the TE00 cutoff, so their main lobe likely runs "
          f"into it (FWHM n/a); other zeros of the same curve further from the cutoff are listed. "
          + ("Set BLACK_X_CUTOFF_MARGIN_NM (e.g. 20) to pick those instead, or red_x=True in TF_WIDTHS to plot both."
             if BLACK_X_CUTOFF_MARGIN_NM is None else "These curves have no other zero."))
    print(_near[GEOM_KEYS + ["lam_FH_nm", "cutoff_FH_nm", "other_zero_FH_nm"]]
          .rename(columns={"lam_FH_nm": "black_X_FH_nm"}).to_string(index=False))


#%% 3. Plot Delta_k vs. lambda_FH: one figure per (t_LN, W_wg), one curve per t_undercut, in a subfolder per t_LN
def undercut_colors(undercuts):
    """{t_undercut: color}: inferno over every simulated undercut, so an undercut has the same color in every figure."""
    return sweep_colors(UC_NM, undercuts, plt.cm.inferno, *UNDERCUT_CMAP_RANGE)


UC_LEGEND_TITLE = r"$t_{undercut}$ (nm)"


def geom_title(t_LN_nm, W_wg_nm):
    """Figure title of one (t_LN, W_wg)."""
    return rf"$t_{{LN}}$ = {t_LN_nm} nm, $W_{{wg}}$ = {W_wg_nm} nm, airclad, undercut"


def tLN_dir(t_LN_nm):
    """Output subfolder of one t_LN (created if missing)."""
    sub_dir = os.path.join(OUT_DIR, f"tLN{t_LN_nm}nm")
    os.makedirs(sub_dir, exist_ok=True)
    return sub_dir


def plot_delta_k(t_LN_nm, W_wg_nm):
    """
    Delta_k(lambda_FH) of one (t_LN, W_wg), one curve per t_undercut, with SH wavelength (top) and poling period (right)
    axes. Flat points are marked with an X: red for every one, black for each curve's best (outlined in white, as some
    inferno curves are black or red). Undercuts with no valid Delta_k (cut off) are left out.
    """
    dk_tw = geom_rows(DK, t_LN_nm, W_wg_nm)
    return plot_delta_k_curves(dk_tw, geom_rows(FLAT, t_LN_nm, W_wg_nm), "t_undercut_nm",
                               undercut_colors(dk_tw["t_undercut_nm"].unique()), UC_LEGEND_TITLE,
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
            fig.savefig(os.path.join(tLN_dir(t_LN), f"delta_k_TE00_SHG_tLN{t_LN}nm_W{W}nm_airclad_undercut.svg"),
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


#%% 3b. SHG group-velocity mismatch at lambda_FH = GVM_MISMATCH_WAV: one W_wg x t_undercut map per t_LN
# GVM = 1/v_g,SH - 1/v_g,FH = (n_g,SH - n_g,FH) / c (gvm_shg, analyze_sims_common.py), TE00 FH at GVM_MISMATCH_WAV and
# TE00 SH at half of it. n_g is the solver's group index, interpolated as in delta_k_TE00, so GVM = 0 exactly at a flat
# point (section 2b) at this FH wavelength.
# One row per (t_LN, W_wg, t_undercut): lam_FH_nm, lam_SH_nm, ng_FH, ng_SH, dng, gvm_fs_per_mm, te_frac_min
GVM = pd.DataFrame([{**dict(zip(GEOM_KEYS, g)), **gvm_shg(load_tracks(*g, "TE00"), GVM_MISMATCH_WAV)}
                    for g in GEOMS.index])
GVM_CLIM = (np.nanmin(GVM["gvm_fs_per_mm"]), np.nanmax(GVM["gvm_fs_per_mm"]))  # one color scale for every t_LN
print_tables(GVM.set_index(GEOM_KEYS)["gvm_fs_per_mm"].round(0),
             f"GVM = 1/v_g,SH - 1/v_g,FH [fs/mm], TE00 FH at {GVM_MISMATCH_WAV:g} nm, TE00 SH at "
             f"{GVM_MISMATCH_WAV / 2:g} nm (NaN: TE00 cut off)")
print(f"color scale of the maps (all t_LN): {GVM_CLIM[0]:.0f}-{GVM_CLIM[1]:.0f} fs/mm")
_hyb = GVM[GVM["te_frac_min"] < TE_FRAC_MIN]
if len(_hyb):
    print(f"{len(_hyb)} of {len(GVM)} geometries have a TE/TM anticrossing at the FH or SH (te_frac < {TE_FRAC_MIN:g}: "
          "n_g uncertain), hatched in the maps")


def plot_gvm_map(gvm_t, t_LN_nm, clim):
    """
    GVM map of one t_LN (gvm_t: its GVM rows): one cell per (W_wg, t_undercut), colored by GVM on the inferno scale
    clim = (low, high) [fs/mm] and labelled with its value. Hatched: TE/TM anticrossing at the FH or SH (te_frac <
    TE_FRAC_MIN: n_g uncertain); grey: TE00 cut off or not simulated.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE, tight_layout=True)
    grid = lambda col: (gvm_t.pivot(index="t_undercut_nm", columns="W_wg_nm", values=col)
                        .reindex(index=UC_NM, columns=W_WG_NM).to_numpy(dtype=float))
    gvm, te_min = grid("gvm_fs_per_mm"), grid("te_frac_min")
    cmap, norm = plt.get_cmap("inferno").with_extremes(bad="0.85"), plt.Normalize(*clim)
    mesh = ax.pcolormesh(W_WG_NM, UC_NM, np.ma.masked_invalid(gvm), cmap=cmap, norm=norm, shading="nearest")
    dW, dU = np.diff(W_WG_NM).min(), np.diff(UC_NM).min()  # cell size
    hatched = False
    for i, U in enumerate(UC_NM):
        for j, W in enumerate(W_WG_NM):
            if not np.isfinite(gvm[i, j]):
                continue
            r, g, b, _ = cmap(norm(gvm[i, j]))
            ax.text(W, U, f"{gvm[i, j]:.0f}", ha="center", va="center", fontsize=TICK_FS - 3, zorder=4,
                    color="k" if 0.299 * r + 0.587 * g + 0.114 * b > 0.5 else "w")  # dark text on bright cells
            if te_min[i, j] < TE_FRAC_MIN:
                ax.add_patch(Rectangle((W - dW / 2, U - dU / 2), dW, dU, fill=False, hatch="///", hatchcolor="0.55",
                                       lw=0, zorder=3))
                hatched = True
    ax.set_xticks(W_WG_NM)
    ax.set_yticks(UC_NM)
    ax.set_xlabel(r"$W_{wg}$ (nm)", fontsize=LABEL_FS)
    ax.set_ylabel(r"$t_{undercut}$ (nm)", fontsize=LABEL_FS)
    ax.tick_params(labelsize=TICK_FS)
    ax.set_title(rf"$t_{{LN}}$ = {t_LN_nm} nm, airclad, undercut: TE00 SHG group-velocity mismatch at $\lambda_{{FH}}$ = "
                 rf"{GVM_MISMATCH_WAV:g} nm ($\lambda_{{SH}}$ = {GVM_MISMATCH_WAV / 2:g} nm)"
                 + (f"\nhatched: TE/TM anticrossing at the FH or SH (te_frac < {TE_FRAC_MIN:g}: $n_g$ uncertain)"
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
        fig.savefig(os.path.join(tLN_dir(t_LN), f"gvm_TE00_SHG_FH{GVM_MISMATCH_WAV:g}nm_tLN{t_LN}nm_airclad_undercut.svg"),
                    dpi=DPI, transparent=True)
plt.show()
if SAVE_FIGS:
    print(f"saved {len(GVM_FIGS)} GVM maps to {OUT_DIR}{os.sep}tLN<t_LN>nm")
if SAVE_TABLES:
    os.makedirs(OUT_DIR, exist_ok=True)
    _name = f"gvm_TE00_SHG_FH{GVM_MISMATCH_WAV:g}nm_airclad_undercut.csv"
    GVM.to_csv(os.path.join(OUT_DIR, _name), index=False, float_format="%.8g")
    print(f"saved {_name} ({len(GVM)} rows) to {OUT_DIR}")


#%% 4. SH transfer function sinc^2(Delta_k_QPM L_pol / 2) of devices poled at the flat points
# One device per (t_LN, W_wg, t_undercut, flat point) to plot; TF_CURVES[i] is the transfer function of DEVICES row i
if FLAT_SETTINGS != (STITCH_SEAMS, BLACK_X_CUTOFF_MARGIN_NM):
    raise RuntimeError("STITCH_SEAMS or BLACK_X_CUTOFF_MARGIN_NM changed since FLAT was computed: re-run sections 2-2b")
dev_rows, TF_CURVES = [], []
for t_LN, cfg in TF_WIDTHS.items():
    for W in cfg["widths"]:
        undercuts = GEOMS.xs((t_LN, W), level=["t_LN_nm", "W_wg_nm"]).index if (t_LN, W) in GEOMS.index else []
        if not len(undercuts):
            raise KeyError(f"TF_WIDTHS: no simulated geometry t_LN = {t_LN} nm, W_wg = {W} nm")
        for U in undercuts:
            pts = geom_rows(FLAT, t_LN, W, U)
            pts = pts[pts["best"] | cfg["red_x"]]
            te00 = load_tracks(t_LN, W, U, "TE00")
            dk_geom = geom_rows(DK, t_LN, W, U)
            for _, p in pts.sort_values("best", ascending=False).iterrows():  # black X first
                curve, info = sh_transfer(te00, dk_geom, p, L_POL_UM)
                # te_frac_min_nodes: lowest TE00 polarization purity of the solver nodes bracketing lambda_0 (FH) and
                # lambda_0 / 2 (SH); below TE_FRAC_MIN a wave sits on a TE/TM anticrossing that the 20 nm solver grid
                # does not resolve, so Delta_k there (and the curve shape) depends on the interpolation, and sinc^2 is
                # optimistic (it ignores the reduced mode overlap)
                te_min = min(te_frac_nodes_min(te00, p["lam_FH_nm"]), te_frac_nodes_min(te00, p["lam_SH_nm"]))
                dev_rows.append({"t_LN_nm": t_LN, "W_wg_nm": W, "t_undercut_nm": U,
                                 "x_point": "black" if p["best"] else "red", "kind": p["kind"], **info,
                                 "te_frac_min_nodes": float(te_min)})
                TF_CURVES.append(curve)
if not dev_rows:
    raise ValueError("TF_WIDTHS selects no geometries: nothing for section 4 to compute")
DEVICES = pd.DataFrame(dev_rows)
DEV_SETTINGS = (L_POL_MM, STITCH_SEAMS)  # what DEVICES / TF_CURVES were computed with (checked in section 5)

_black = DEVICES[DEVICES["x_point"] == "black"].set_index(GEOM_KEYS)
print(f"L_pol = {L_POL_MM:g} mm: {len(DEVICES)} devices ({(DEVICES['x_point'] == 'red').sum()} at red X's)")
print_tables(_black["fwhm_FH_nm"].round(1), "FWHM (FH) of the device poled at the black X [nm] (NaN: runs off the data)")
print_tables(_black["period_um"].round(3), "Poling period of the device poled at the black X [um]")
_multi = DEVICES[DEVICES["n_lobes_above_half"] > 1]
if len(_multi):
    print(f"NOTE: {len(_multi)} devices also phase-match other wavelengths (n_lobes_above_half > 1), e.g. "
          f"{[tuple(r) for r in _multi[GEOM_KEYS].head(5).itertuples(index=False)]}")
if (DEVICES["samples_per_fwhm"] < 20).any():
    print("WARNING: some peaks have < 20 samples across their FWHM: lower TF_PHASE_STEP (analyze_sims_common.py)")
if DEVICES["fwhm_FH_nm"].isna().any():
    print("NOTE: NaN FWHM = the main lobe runs off the 800-2000 nm range or into the TE00 cutoff")
_hybrid = DEVICES[DEVICES["te_frac_min_nodes"] < TE_FRAC_MIN]
if len(_hybrid):
    print(f"NOTE: {len(_hybrid)} devices are poled on a TE/TM anticrossing (te_frac < {TE_FRAC_MIN:g} at a solver node "
          f"bracketing the FH or SH wavelength), so their transfer function is uncertain and optimistic (* in the "
          f"legends):")
    print(_hybrid.groupby(["t_LN_nm", "W_wg_nm", "x_point"])
          .agg(t_undercut_nm=("t_undercut_nm", lambda u: ", ".join(map(str, u))),
               lam0_FH_nm=("lam0_FH_nm", lambda v: f"{v.min():g}-{v.max():g}"),
               te_frac_min=("te_frac_min_nodes", "min")).round(3).to_string())


#%% 5. Plot the SH transfer functions: one figure per (t_LN, W_wg), one device per t_undercut, full range and zoomed
def plot_sh_transfer(t_LN_nm, W_wg_nm, zoom=False):
    """
    SH transfer functions of the devices of one (t_LN, W_wg) (its DEVICES rows and TF_CURVES), one per t_undercut,
    with the SH wavelength twin axis. Solid: poled for the black X; dashed: poled for a red X. Legend: undercut,
    poling period and FWHM (in FH wavelength); * marks a device poled on a TE/TM anticrossing (te_frac_min_nodes <
    TE_FRAC_MIN), explained in a second title line. zoom: zoom to the main lobes (zoom_window), widened to round FH
    ticks (the SH ticks are half of them, so both axes stay aligned); else the full 800-2000 nm.
    """
    dev_tw = geom_rows(DEVICES, t_LN_nm, W_wg_nm)
    fwhm = lambda d: fmt_3sig(d["fwhm_FH_nm"]) + (" nm" if np.isfinite(d["fwhm_FH_nm"]) else "")
    star = lambda d: "*" if d["te_frac_min_nodes"] < TE_FRAC_MIN else ""
    title = geom_title(t_LN_nm, W_wg_nm) + rf", $L_{{pol}}$ = {L_POL_MM:g} mm"
    if (dev_tw["te_frac_min_nodes"] < TE_FRAC_MIN).any():
        title += f"\n* poled on a TE/TM anticrossing (te_frac < {TE_FRAC_MIN:g}): transfer function uncertain"
    return plot_transfer_curves(
        dev_tw, [TF_CURVES[i] for i in dev_tw.index], "lam_FH_nm", setup_wavelength_axes, (LAM_FH_NM[0], LAM_FH_NM[-1]),
        r"SH transfer function $\mathrm{sinc}^2(\Delta k_{QPM} L_{pol}/2)$", title,
        "t_undercut_nm", undercut_colors(dev_tw["t_undercut_nm"].unique()), UC_LEGEND_TITLE,
        label=lambda d: rf"{d['t_undercut_nm']}{star(d)}, $\Lambda$ = {d['period_um']:.3f} µm, FWHM (FH) = {fwhm(d)}",
        xlim=zoom_window(dev_tw) if zoom else None)


if DEV_SETTINGS != (L_POL_MM, STITCH_SEAMS):
    raise RuntimeError("L_POL_MM or STITCH_SEAMS changed since section 4 computed the devices: re-run section 4 first")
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
                name = f"sh_transfer_TE00_SHG_tLN{t_LN}nm_W{W}nm_Lpol{L_POL_MM:g}mm_airclad_undercut"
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


#%% 6. Save the tables
if SAVE_TABLES:
    os.makedirs(OUT_DIR, exist_ok=True)
    GEOMS.to_csv(os.path.join(OUT_DIR, "geometries.csv"))
    table = DK[(DK["lam_FH_nm"] % TABLE_STEP_NM == 0)].dropna(subset=["delta_k_rad_per_um"])
    table.to_csv(os.path.join(OUT_DIR, "delta_k_TE00_SHG_airclad_undercut.csv"), index=False, float_format="%.8g")
    FLAT.to_csv(os.path.join(OUT_DIR, "flat_points_TE00_SHG_airclad_undercut.csv"), index=False, float_format="%.8g")
    dev_name = f"sh_transfer_devices_Lpol{L_POL_MM:g}mm_airclad_undercut.csv"
    DEVICES.to_csv(os.path.join(OUT_DIR, dev_name), index=False, float_format="%.8g")
    print(f"saved geometries.csv, delta_k_TE00_SHG_airclad_undercut.csv ({len(table)} rows), "
          f"flat_points_TE00_SHG_airclad_undercut.csv ({len(FLAT)} rows) and {dev_name} ({len(DEVICES)} rows) "
          f"to {OUT_DIR}")
