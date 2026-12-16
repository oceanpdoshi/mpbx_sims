"""
Shared helpers of the MPBX sweep analysis scripts (analyze_airclad_sims.py, analyze_undercut_sims.py,
analyze_conformal_clad.py, SFG_2799.py):
reading a sweep's tracked modes and plotting their dispersion, the TE00 -> TE00 SHG phase mismatch Delta_k(lambda),
its flat points and group-velocity mismatch, first-order QPM transfer functions sinc^2(Delta_k_QPM L / 2), and the plot
formatting the scripts share, and run_jobs (independent jobs, e.g. one per geometry, in parallel worker processes).
The SFG counterparts (Delta_k = k_3 - k_2 - k_1, 2D maps, their flat points and
transfer functions) are in analyze_sfg_common.py.

Units: lengths in nm unless a name says _um; wavenumbers and Delta_k in rad/um; poling period in um.
Convention (same as qpm_tools.py): Delta_k = k_SH - 2 k_FH, first-order QPM poling period Lambda = 2 pi / Delta_k.

To change a constant below (plot formatting, FH grid, transfer-function grid), edit it here: the scripts reload this
module (and analyze_sfg_common.py) in their import cell, so when running them cell by cell, re-run the import cell and
then the cells that use it.
(TF_X_MAX, TF_PHASE_STEP and ZOOM_MARGIN_FWHM are read only by the functions here, so a script can also override one
for itself, e.g. `import analyze_sims_common as asc; asc.TF_PHASE_STEP = 0.02`. The others are also copied into the
scripts by their `from analyze_sims_common import ...`, so overriding them that way would reach only some figures.)
"""
import contextlib
import getpass
import multiprocessing
import os
import platform
import re
import sys

import matplotlib as mpl
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy.interpolate import CubicHermiteSpline, CubicSpline

# Plot formatting (all the analysis scripts, and the SFG plots of analyze_sfg_common.py)
LABEL_FS = 14
TITLE_FS = 14
LEGEND_FS = 12
TICK_FS = 12
FIGSIZE = (13.33, 7.5)  # default PowerPoint slide [in]
DPI = 300
FH_REF_LINES_NM = (1550, 1348, 1060)  # dashed vertical reference lines at these FH wavelengths [nm] (all plots)
# Mode-dispersion plots (plot_tracked_modes): color of TEmn / TMmn by its order m (as dispersion_error_plot_2799.ipynb)
MODE_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")

LAM_FH_NM = np.arange(800, 2000 + 1, 1.0)  # SHG FH grid [nm]; lambda_SH = lambda_FH / 2 spans 400-1000 nm

# QPM transfer functions (qpm_transfer)
TF_X_MAX = 40         # fine grid wherever |Delta_k_QPM L/2| < this [rad] (elsewhere T < 1/40^2 ~ 6e-4: 1 nm grid)
TF_PHASE_STEP = 0.05  # fine-grid step: largest change of the sinc argument per step [rad] (>= ~55 samples per FWHM)
ZOOM_MARGIN_FWHM = 2  # zoom_window: show this many FWHMs beyond the outermost half-max edges (the first few sidelobes)


# ============================================================================ #
# Paths (root prefix and user name depend on the platform)
# ============================================================================ #
SYSTEM = platform.system()
USER = getpass.getuser()
if SYSTEM == "Darwin":  # macOS
    ROOT_PREFIX = f"/Users/{USER}/"
elif SYSTEM == "Windows":
    ROOT_PREFIX = f"C:/Users/{USER}/"
else:
    raise OSError(f"Unsupported operating system: {SYSTEM}")

MPBX_SIMS_DIR = os.path.join(ROOT_PREFIX, "MIT Dropbox", "Sagar Doshi", "MPBX_SIMS")


# ============================================================================ #
# Sweep geometries and their tracked modes
# ============================================================================ #
def build_geometry_table(sweep_dirs, index=("t_LN_nm", "W_wg_nm")):
    """
    Geometries of one or more sweeps (a folder or a list of folders), indexed by `index`, from each sweep's
    run_summary.csv (lengths in um there).

    Columns: t_LN_nm, W_wg_nm, etch_depth_nm, sidewall_deg (from horizontal),
             t_clad_nm (0 = air, inf = fully clad: SiO2 to the top of the window; with any inf the column is float,
             e.g. 1350.0, instead of int),
             t_undercut_nm (when any of the sweeps has undercut ribs: depth of the SiO2 etch below the LN, 0 = regular
             rib),
             conformal_clad (when any of the sweeps has conformal coats: True = SiO2 t_clad thick on every LN face,
             air above; False = planar t_clad). A sweep over coat thicknesses needs t_clad_nm in `index`, e.g.
             index=("t_LN_nm", "W_wg_nm", "t_clad_nm"),
             suspended (when any of the sweeps has suspended ribs: True = air above and below the LN, no substrate;
             False = on the SiO2 substrate). Sweeps that mix both (e.g. a suspended sweep next to a substrate sweep)
             need "suspended" in `index`,
             t_gap_nm, gap_base_nm, gap_top_nm (when any of the sweeps has slot pairs: two ridges t_gap_nm apart
             center to center, 0 = one ridge; gap_base_nm / gap_top_nm = the edge-to-edge gap between the ridge bases
             / tops, t_gap minus the base / top width, negative where the bases overlap, <NA> for one ridge). Index a
             slot sweep by the gap it held fixed (make_geometries.py's SLOT_GAP_REF): e.g.
             index=("t_LN_nm", "W_wg_nm", "gap_base_nm") for "base" (the default), "gap_top_nm" for "top",
             "t_gap_nm" for "center", or "t_gap_nm" when the sweep mixes single ridges and pairs,
             temp_c (when any of the sweeps has a temperature other than 20 °C: every material's temperature [°C],
             a float). A temperature sweep needs "temp_c" in `index`, e.g. index=("t_LN_nm", "W_wg_nm", "temp_c"),
             (A sweep folder without one of these columns holds only the plain kind, and its rows read as such when
             it is mixed with folders that have the column: t_undercut_nm 0, conformal_clad False, suspended False,
             t_gap_nm 0 with gap_base_nm / gap_top_nm <NA>, temp_c 20. t_undercut_nm, conformal_clad, suspended,
             t_gap_nm or temp_c in `index` is added with that plain value when no folder has it.)
             fpath_tracks (<name>_tracks.csv: tracked TE00 ... TM30 branches vs. lambda),
             fpath_modes  (<name>_modes.csv: every solved mode vs. lambda),
    minus the ones moved into the index. All lengths are rounded to 1 nm (the CSVs give um).
    A fully clad sweep can be indexed by t_clad_nm as any other: GEOMS.loc[(400, 1000, np.inf)].
    """
    if isinstance(sweep_dirs, (str, os.PathLike)):
        sweep_dirs = [sweep_dirs]
    def um_to_nm(s):  # whole nm (int); a column with inf (t_clad of a fully clad rib) stays float, inf kept
        nm = np.rint(1000 * s)
        return nm if np.isinf(nm).any() else nm.astype(int)

    parts = []
    for sweep_dir in sweep_dirs:
        summary = pd.read_csv(os.path.join(sweep_dir, "run_summary.csv"))
        incomplete = summary.loc[~summary["complete"].astype(bool), "name"].tolist()
        if incomplete:
            print(f"WARNING: {len(incomplete)} geometries did not finish: {incomplete}")
        cols = {
            "t_LN_nm":       um_to_nm(summary["t_ln"]),
            "W_wg_nm":       um_to_nm(summary["w_top"]),
            "etch_depth_nm": um_to_nm(summary["etch_depth"]),
            "sidewall_deg":  summary["sidewall_deg"],
            "t_clad_nm":     um_to_nm(summary["t_clad"]),
        }
        if "t_undercut" in summary:  # empty / 0 = a regular rib
            cols["t_undercut_nm"] = um_to_nm(summary["t_undercut"].fillna(0))
        if "conformal_clad" in summary:  # empty / 0 = planar cladding
            cols["conformal_clad"] = summary["conformal_clad"].fillna(0).astype(bool)
        if "suspended" in summary:  # empty / 0 = on the SiO2 substrate
            cols["suspended"] = summary["suspended"].fillna(0).astype(bool)
        if "temp_c" in summary:  # empty = 20 °C (run_geometry.TEMP_DEFAULT_C)
            cols["temp_c"] = summary["temp_c"].fillna(20.0).astype(float)
        if "t_gap" in summary:  # empty / 0 = one ridge
            t_gap = summary["t_gap"].fillna(0)
            sw = summary["sidewall_deg"]  # ridge base width as RibGeometry.w_base (vertical walls: w_base = w_top)
            w_base = summary["w_top"] + np.where(sw >= 90, 0.0, 2 * summary["etch_depth"] / np.tan(np.radians(sw)))
            cols["t_gap_nm"] = um_to_nm(t_gap)
            for col, w in (("gap_base_nm", w_base), ("gap_top_nm", summary["w_top"])):
                cols[col] = pd.array(um_to_nm(t_gap - w), dtype="Int64")
                cols[col][(t_gap <= 0).to_numpy()] = pd.NA
        cols["fpath_tracks"] = [os.path.join(sweep_dir, n, f"{n}_tracks.csv") for n in summary["name"]]
        cols["fpath_modes"] = [os.path.join(sweep_dir, n, f"{n}_modes.csv") for n in summary["name"]]
        parts.append(pd.DataFrame(cols))
    geoms = pd.concat(parts, ignore_index=True)
    # A sweep folder without one of these columns holds only the plain kind: a regular rib (t_undercut_nm 0), planar
    # cladding (conformal_clad False), on the substrate (suspended False), one ridge (t_gap_nm 0). Mixed with folders
    # that have the column, concat leaves NaN in its rows, which neither == 0 / == False nor .loc[..., 0] matches:
    # fill in the plain value. A column in `index` that no folder has is added with the plain value.
    # (gap_base_nm / gap_top_nm need nothing: <NA> is already right for one ridge, and concat keeps them Int64.)
    for col, plain in (("t_undercut_nm", 0), ("conformal_clad", False), ("suspended", False), ("t_gap_nm", 0)):
        if col not in geoms:
            if col in index:
                geoms[col] = plain
            continue
        filled = geoms[col].fillna(plain)
        if isinstance(plain, bool):
            geoms[col] = filled.astype(bool)
        else:  # whole nm (int) as um_to_nm, after concat made the column float
            geoms[col] = filled if np.isinf(filled).any() else filled.astype(int)
    if "temp_c" in geoms:  # a float column (°C), so not in the loop above: folders without it are at 20 °C
        geoms["temp_c"] = geoms["temp_c"].fillna(20.0)
    elif "temp_c" in index:
        geoms["temp_c"] = 20.0

    missing_cols = [c for c in index if c not in geoms]
    if missing_cols:
        raise KeyError(f"Index columns {missing_cols} are not in the sweeps' run_summary.csv")
    geoms = geoms.set_index(list(index)).sort_index()
    if not geoms.index.is_unique:
        dup = geoms[geoms.index.duplicated(keep=False)]
        differ = [c for c in dup.columns if not c.startswith("fpath_")
                  and (dup.groupby(level=list(range(len(index))), dropna=False)[c].nunique(dropna=False) > 1).any()]
        key = dup.index[0] if isinstance(dup.index[0], tuple) else (dup.index[0],)
        raise ValueError(f"More than one geometry with the same {tuple(index)}, e.g. {tuple(getattr(v, 'item', lambda: v)() for v in key)}"
                         + (f"; they differ in {', '.join(differ)}: add one of these to `index`" if differ else ""))
    missing = [f for f in pd.concat([geoms["fpath_tracks"], geoms["fpath_modes"]]) if not os.path.isfile(f)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} result files missing, e.g. {missing[0]}")
    return geoms


SEAM_RE = re.compile(r"λ = (?P<lam_um>[\d.]+) µm\s+(?P<target>\w+)\s+(?P<chunk_lo>\S+) - (?P<chunk_hi>[^\s:]+):"
                     r"\s+Δn_eff (?P<dneff>\S+)\s+Δn_g (?P<dng>\S+)")


def read_seams(fpath_tracks):
    """
    Chunk seams of one geometry (given its <name>_tracks.csv), from its <name>_summary.txt: at each chunk boundary the
    solver solved the same wavelength on both chunks' grids and listed, per mode, the lower-chunk minus upper-chunk
    n_eff and n_g. Columns: lam_um, target, chunk_lo, chunk_hi, dneff, dng.
    """
    fpath = fpath_tracks[:-len("_tracks.csv")] + "_summary.txt"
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


# Re-picking tracked modes (read_tracks with repick=True). The solver tracks a target by taking, at each wavelength,
# the guided mode with that label and the purest polarization. In partially etched ribs the slab beside the ridge also
# holds guided, laterally extended modes that the node count can label TE00 too, and one of them can be marginally
# purer than the rib mode: the track then jumps to it (n_eff ~0.2-0.4 lower) for a few wavelengths.
REPICK_TARGETS = ("TE00",)  # only these branches are re-picked: validated on TE00 (the ridge TE00 is the best-confined
                            # TE00-labelled mode). Not on higher-order or TM branches, where at TE/TM anticrossings the
                            # best-confined same-label mode can be the other hybrid branch (a jump of ~0.03 in TM00)
REPICK_EDGE_FRAC = 1e-6  # picks with more |E|^2 than this at the window edge are re-checked: 10x below the solver's own
                         # 'field at window edge' flag (chunked_sweep/sweep_config.py EDGE_FLAG = 1e-5), which missed a
                         # slab-mode pick at 8.7e-6 (suspended t_LN 500 nm, W 1500 nm, etch 350 nm, 860 nm; ridge mode
                         # 2.0e-8); the REPICK_EDGE_RATIO test below still decides whether a pick is replaced
REPICK_EDGE_RATIO = 10   # ... and replaced by a mode with the same label whose edge_frac is at least this many times lower
SEAM_DNEFF_MAX = 1e-2    # a chunk seam with |dn_eff| above this compared two different modes (seams are ~1e-6-1e-3)


def repick_tracks(track, modes):
    """
    Undo the solver's picks of laterally extended (slab-like) modes in a track (read_tracks rows; only the targets in
    REPICK_TARGETS are re-picked, other rows are kept as solved), using every solved mode of the geometry (read_modes).
    Where a pick has edge_frac > REPICK_EDGE_FRAC (field at the window edge) and another guided mode at that wavelength
    has the same label and an edge_frac at least REPICK_EDGE_RATIO times lower, the best-confined such mode (smallest
    edge_frac) replaces it: mode, neff, ng, te_frac, edge_frac and flags are taken from it. A guided ridge mode is the
    better-confined one; a pick with field at the window edge and no such alternative (e.g. a shallow etch, whose rib
    mode itself reaches far into the slab) is kept.
    Adds columns repicked (bool) and solver_mode (the solver's pick).
    """
    track = track.copy()
    track["solver_mode"] = track["mode"]
    track["repicked"] = False
    track["flags"] = track["flags"].astype(object)  # all-empty flags read as float NaN
    cand = modes[modes["guided"].astype(bool)].set_index(["lam_nm", "label"]).sort_index()
    check = (track["edge_frac"].to_numpy() > REPICK_EDGE_FRAC) & track["target"].isin(REPICK_TARGETS).to_numpy()
    for i in np.flatnonzero(check):
        p = track.iloc[i]
        key = (p["lam_nm"], p["target"])
        if key not in cand.index:
            continue
        c = cand.loc[[key]]
        c = c[(c["mode"] != p["mode"]) & (c["chunk"] == p["chunk"])
              & (c["edge_frac"] * REPICK_EDGE_RATIO <= p["edge_frac"])]
        if c.empty:
            continue
        best = c.iloc[int(np.argmin(c["edge_frac"].to_numpy()))]
        note = f"re-picked (solver: mode {p['mode']}, edge {p['edge_frac']:.1e})"
        flags = best["flags"] if isinstance(best["flags"], str) and best["flags"] else ""
        j = track.index[i]
        track.loc[j, ["mode", "neff", "ng", "te_frac", "edge_frac"]] = [best["mode"], best["neff"], best["ng"],
                                                                         best["te_frac"], best["edge_frac"]]
        track.loc[j, "flags"] = f"{note}; {flags}" if flags else note
        track.loc[j, "repicked"] = True
    return track


def seams_for_repicked(seams, track):
    """
    The chunk seams (read_seams) usable with a re-picked track (repick_tracks): a seam of a target is unusable if the
    track's point at the seam wavelength was re-picked (the solver measured the seam on the mode it had picked, and the
    track stores the lower chunk's solve there), or if |dn_eff| > SEAM_DNEFF_MAX (the two chunks' picks were different
    modes). Unusable seams get dneff = dng = 0, so stitch_chunks leaves that seam's step as solved and still aligns the
    chunks above it to each other. Adds column dropped (bool).
    """
    seams = seams.copy()
    rep = set(zip(track.loc[track["repicked"], "target"], track.loc[track["repicked"], "lam_nm"]))
    seam_nm = np.rint(1000 * seams["lam_um"].to_numpy()).astype(int)
    dropped = np.array([(t, l) in rep for t, l in zip(seams["target"], seam_nm)], dtype=bool)
    dropped |= seams["dneff"].abs().to_numpy() > SEAM_DNEFF_MAX
    seams["dropped"] = dropped
    seams.loc[dropped, ["dneff", "dng"]] = 0.0
    return seams


def read_tracks(fpath_tracks, target="TE00", stitch=True, repick=False):
    """
    Tracked mode branch `target` (TE00, TM00, TE10, ...; None = all) of one geometry (its <name>_tracks.csv), sorted by
    wavelength. A row exists only where that mode is guided, so the branch ends at its cutoff.
    stitch: make n_eff and n_g continuous across the solver's chunk seams (stitch_chunks).
    repick: replace the solver's picks of laterally extended (slab) modes by the rib mode from <name>_modes.csv
    (repick_tracks, for partially etched ribs; TE00 only, REPICK_TARGETS), and stitch only across the seams still valid
    (seams_for_repicked).
    Columns: target, lam_um, lam_nm, chunk, mode, neff, ng, te_frac, edge_frac, flags (+ neff_offset, ng_offset;
    + solver_mode, repicked with repick).
    """
    df = pd.read_csv(fpath_tracks)
    if target is not None:
        df = df[df["target"] == target]
    df.insert(2, "lam_nm", np.rint(1000 * df["lam_um"]).astype(int))
    df = df.sort_values(["target", "lam_nm"])
    if repick:
        df = repick_tracks(df, read_modes(fpath_tracks[:-len("_tracks.csv")] + "_modes.csv"))
    if stitch:
        seams = read_seams(fpath_tracks)
        df = stitch_chunks(df, seams_for_repicked(seams, df) if repick else seams)
    return df.sort_values(["target", "lam_nm"]).reset_index(drop=True)


def read_modes(fpath_modes):
    """Every solved mode of one geometry (its <name>_modes.csv): one row per (lambda, mode), ranked by descending n_eff."""
    df = pd.read_csv(fpath_modes)
    df.insert(1, "lam_nm", np.rint(1000 * df["lam_um"]).astype(int))
    return df


def plot_tracked_modes(tracks, y_col, ylabel, title, xlim=(400, 2000), hybrid_min=0.1):
    """
    y_col (e.g. neff or ng) vs. wavelength of every tracked mode branch in tracks (read_tracks with target=None), one
    curve per target: TE solid, TM dashed, colored by the mode order m of TEmn / TMmn (MODE_COLORS[m]). A branch is
    drawn only where that mode is guided (it ends at its cutoff; a wavelength missing inside it breaks the line).
    hybrid_min: hollow circles where min(te_frac, 1 - te_frac) >= this, i.e. the mode is a TE/TM mix (an anticrossing);
    None: no circles. xlim: wavelength range [nm], ticks every 100 nm; dashed lines at FH_REF_LINES_NM. Returns (fig, ax).
    """
    fig, ax = plt.subplots(figsize=FIGSIZE, tight_layout=True)
    lam_all = np.unique(tracks["lam_nm"])
    hybrid_shown = False
    for target in sorted(tracks["target"].unique(), key=lambda t: (t[:2], t[2:])):  # TE00, TE10, ..., TM00, ...
        tr = tracks[tracks["target"] == target].set_index("lam_nm")
        tr = tr.reindex(lam_all[(lam_all >= tr.index.min()) & (lam_all <= tr.index.max())])  # gaps -> NaN
        m = int(target[2]) if len(target) > 2 and target[2].isdigit() else 0
        color = MODE_COLORS[m % len(MODE_COLORS)]
        ax.plot(tr.index, tr[y_col], color=color, ls="-" if target.startswith("TE") else "--", lw=2, label=target)
        if hybrid_min is not None:
            hybrid = np.minimum(tr["te_frac"], 1 - tr["te_frac"]) >= hybrid_min
            if hybrid.any():
                ax.plot(tr.index[hybrid], tr.loc[hybrid, y_col], ls="none", marker="o", ms=7, mfc="none", mec=color,
                        mew=1.5, zorder=3)
                hybrid_shown = True

    for lam in FH_REF_LINES_NM:
        ax.axvline(lam, color="k", ls="--", lw=1, alpha=0.5)
    ax.set_xlim(*xlim)
    ax.set_xticks(100 * np.arange(np.ceil(xlim[0] / 100 - 1e-9), np.floor(xlim[1] / 100 + 1e-9) + 1))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{round(v, 6):.10g}"))
    ax.set_xlabel("Wavelength (nm)", fontsize=LABEL_FS)
    ax.set_ylabel(ylabel, fontsize=LABEL_FS)
    ax.tick_params(labelsize=TICK_FS)
    ax.grid(True, which="major", axis="both", color="k", alpha=0.5)
    ax.set_title(title, fontsize=TITLE_FS)
    handles, labels = ax.get_legend_handles_labels()
    if hybrid_shown:
        handles.append(plt.Line2D([], [], ls="none", marker="o", ms=7, mfc="none", mec="k", mew=1.5))
        labels.append(f"TE/TM hybrid\n({hybrid_min:g} ≤ te_frac ≤ {1 - hybrid_min:g})")
    ax.legend(handles, labels, title="Mode", fontsize=LEGEND_FS, title_fontsize=LEGEND_FS,
              loc="center left", bbox_to_anchor=(1.01, 0.5))
    return fig, ax


# ============================================================================ #
# SHG phase mismatch Delta_k(lambda) = k_SH - 2 k_FH and its flat points
# ============================================================================ #
def within_solved(lam_nm, lam_solved_nm):
    """True where lam_nm lies between two solved wavelengths that are adjacent on the solver grid (no gap)."""
    i = np.clip(np.searchsorted(lam_solved_nm, lam_nm), 1, len(lam_solved_nm) - 1)
    step = np.median(np.diff(lam_solved_nm))
    no_gap = (lam_solved_nm[i] - lam_solved_nm[i - 1]) <= 1.5 * step
    return (lam_nm >= lam_solved_nm[0]) & (lam_nm <= lam_solved_nm[-1]) & no_gap


def te00_interpolants(te00):
    """
    Interpolants of one TE00 track (read_tracks) between its solved wavelengths [nm]: (lam_solved, n_eff, n_g, te_frac).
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

    te00: the TE00 track of one geometry (read_tracks). The solver grid is 20 nm, so lambda_SH = lambda_FH / 2 is
    mostly off-grid: n_eff is interpolated with a cubic Hermite spline that passes through every solved n_eff AND
    matches the solver's slope there, dn_eff/dlambda = (n_eff - n_g) / lambda (n_g includes material dispersion).
    NaN where the FH or SH wavelength is outside the solved TE00 branch (TE00 cut off at long wavelengths).
    te_frac_FH / te_frac_SH: TE00 polarization purity, linearly interpolated; it dips at TE/TM anticrossings.

    The slope comes from the solver's group indices, which is exactly the derivative of the Delta_k above:
        dDelta_k/dlambda_SH = -2 pi (n_g,SH - n_g,FH) / lambda_SH^2   [rad/um per nm of SH wavelength]
    It is zero where the FH and SH group velocities match (the flat points, flat_points). Because the Hermite n_eff
    honours the same n_g, the flat points sit where the Delta_k used for plotting and for the transfer functions is
    flat, also next to under-resolved TE/TM anticrossings (a plain n_eff spline put them up to ~20 nm off there).
    The slope is not taken by differentiating the Delta_k curve, which would pick up small kinks where the solver
    grid changes (chunk seams, e.g. 1300 nm).
    """
    lam_s, neff, ng, te_frac_lin = te00_interpolants(te00)
    lam_FH = np.asarray(lam_FH_nm, dtype=float)
    lam_SH = lam_FH / 2
    ok = within_solved(lam_FH, lam_s) & within_solved(lam_SH, lam_s)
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


def flat_points(dk_geom, cutoff_margin_nm=None):
    """
    Flat points of one geometry's Delta_k curve (its delta_k_TE00 rows on the 1 nm FH grid).

    Every zero of dDelta_k/dlambda_SH (n_g,SH = n_g,FH: group-velocity matching; a local min or max of Delta_k) is a
    flat point. The best one is the zero with the smallest curvature |d^2 Delta_k/dlambda_SH^2|, i.e. the widest
    SHG bandwidth. A curve with no zero (Delta_k monotonic) has one flat point: its smallest |dDelta_k/dlambda_SH|.
    cutoff_margin_nm (default None: off): if the curve ends at a TE00 cutoff inside the FH grid, zeros within this many
    nm of its last valid FH wavelength are not chosen as best when another zero is further away. Near the cutoff the
    FH group index drops steeply, which can make a zero whose main lobe runs into the cutoff (FWHM unknown).
    Returns those rows plus d2Dk_dlamSH2 [rad/um per nm^2], kind ('zero' or 'min_slope') and best (bool).
    """
    d = dk_geom.reset_index(drop=True)
    s = d["dDk_dlamSH_rad_per_um_per_nm"].to_numpy()
    if np.isnan(s).all():
        return d.iloc[:0]
    curv = np.gradient(s, d["lam_SH_nm"].to_numpy())
    k = np.flatnonzero(s[:-1] * s[1:] <= 0)                       # sign change between k and k+1 (NaN: False)
    idx = np.unique(np.where(np.abs(s[k]) <= np.abs(s[k + 1]), k, k + 1))  # grid point closer to the zero
    if idx.size:
        eligible = idx
        if cutoff_margin_nm is not None:
            lam = d["lam_FH_nm"].to_numpy()
            last = lam[np.isfinite(s)].max()
            if last < lam[-1]:  # TE00 cut off inside the FH grid
                far = idx[lam[idx] < last - cutoff_margin_nm]
                eligible = far if far.size else idx
        kind, best = "zero", eligible[np.argmin(np.nan_to_num(np.abs(curv[eligible]), nan=np.inf))]
    else:
        kind, best = "min_slope", np.nanargmin(np.abs(s))
        idx = np.array([best])
    return d.iloc[idx].assign(d2Dk_dlamSH2_rad_per_um_per_nm2=curv[idx], kind=kind, best=idx == best)


C_UM_PER_FS = 0.299792458  # speed of light [um/fs]


def gvm_shg(te00, fh_nm):
    """
    SHG group-velocity mismatch of one TE00 track (read_tracks) at the FH wavelength fh_nm [nm], SH at fh_nm / 2:
        GVM = 1/v_g,SH - 1/v_g,FH = (n_g,SH - n_g,FH) / c   [fs/mm]
    n_g is the solver's group index (material dispersion included), spline-interpolated as in delta_k_TE00, so GVM = 0
    exactly where dDelta_k/dlambda = 0, i.e. at a flat point (flat_points) at this FH wavelength. te_frac_min: the smaller
    te_frac of the solved points bracketing the FH and the SH (te_frac_nodes_min; low: a TE/TM anticrossing makes n_g
    uncertain). NaN where TE00 is cut off at the FH or SH.
    Returns a dict: lam_FH_nm, lam_SH_nm, ng_FH, ng_SH, dng (= n_g,SH - n_g,FH), gvm_fs_per_mm, te_frac_min.
    """
    d = delta_k_TE00(te00, [fh_nm]).iloc[0]
    dng = d["ng_SH"] - d["ng_FH"]
    return {"lam_FH_nm": d["lam_FH_nm"], "lam_SH_nm": d["lam_SH_nm"], "ng_FH": d["ng_FH"], "ng_SH": d["ng_SH"],
            "dng": dng, "gvm_fs_per_mm": dng / C_UM_PER_FS * 1e3,  # [fs/um] -> [fs/mm]
            "te_frac_min": float(min(te_frac_nodes_min(te00, fh_nm), te_frac_nodes_min(te00, fh_nm / 2)))}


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


# ============================================================================ #
# Plotting: wavelength / poling-period axes and Delta_k curves
# ============================================================================ #
def sweep_colors(values_all, values, cmap, lo=0.0, hi=0.92):
    """
    {value: color} for each of `values`: `cmap` sampled evenly from lo to hi over every simulated value (values_all,
    sorted), so a value (e.g. a width) has the same color in every figure.
    """
    values_all = np.asarray(values_all)
    colors = cmap(np.linspace(lo, hi, len(values_all)))
    return {v: colors[np.flatnonzero(values_all == v)[0]] for v in values}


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


def plot_delta_k_curves(dk, flat, curve_col, colors, legend_title, title, x_col="lam_FH_nm", setup_axes=None,
                        marker_halo=False):
    """
    Delta_k vs. wavelength, one curve per value of curve_col (e.g. W_wg_nm), with SH wavelength (top) and poling
    period (right) axes. Flat points (flat, from flat_points) are marked with an X: red for every one, black for each
    curve's best. Values whose Delta_k is all NaN (cut off) are left out.
    colors: {value: color} for every value of curve_col in dk (sweep_colors); legend_title: the legend's title.
    x_col: the x-axis column of dk / flat; setup_axes(ax): its wavelength axes (default setup_wavelength_axes).
    marker_halo: outline the X's in white, so they stand out on curves of the same color (e.g. dark or red colormaps).
    """
    fig, ax = plt.subplots(figsize=FIGSIZE, tight_layout=True)
    for v in np.sort(dk[curve_col].unique()):
        d = dk[dk[curve_col] == v]
        if d["delta_k_rad_per_um"].isna().all():
            continue
        ax.plot(d[x_col], d["delta_k_rad_per_um"], color=colors[v], lw=2, label=f"{v}", rasterized=True)

    # No label, so the markers stay out of the legend; clip_on=False keeps an X at the 2000 nm edge whole
    # (skip empty sets: an empty unclipped line has a (0, 0) bbox that tight_layout would make room for)
    halo = {"path_effects": [patheffects.Stroke(linewidth=4, foreground="w"), patheffects.Normal()]} if marker_halo else {}
    for best, color in ((False, "red"), (True, "black")):
        f = flat[flat["best"] == best]
        if f.empty:
            continue
        ax.plot(f[x_col], f["delta_k_rad_per_um"], ls="none", marker="x", ms=8, mew=2, color=color,
                zorder=3, clip_on=False, rasterized=True, **halo)

    (setup_wavelength_axes if setup_axes is None else setup_axes)(ax)
    ax.set_ylabel(r"$\Delta k(\lambda)$ (rad/µm)", fontsize=LABEL_FS)
    ax.set_title(title, fontsize=TITLE_FS, pad=12)  # pad: clear the top axis label
    if ax.get_ylim()[0] <= 0:  # keep Delta_k > 0 so the poling-period axis stays finite
        ax.set_ylim(bottom=0.5 * np.nanmin(dk["delta_k_rad_per_um"]))

    # Right: poling period that compensates Delta_k (round values, reciprocal spacing)
    ax_pp = ax.secondary_yaxis("right", functions=(dk_to_period, dk_to_period))
    ax_pp.yaxis.set_major_locator(ReciprocalLocator(dk_to_period))
    ax_pp.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax_pp.set_ylabel(r"Poling period $\Lambda = 2\pi/\Delta k$ (µm)", fontsize=LABEL_FS)
    ax_pp.tick_params(labelsize=TICK_FS)

    ax.legend(title=legend_title, fontsize=LEGEND_FS, title_fontsize=LEGEND_FS,
              loc="center left", bbox_to_anchor=(1.1, 0.5))
    return fig, ax


# ============================================================================ #
# QPM transfer functions sinc^2(Delta_k_QPM L / 2)
# ============================================================================ #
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
    phase-matches the flat point flat_pt (a flat_points row at lambda_0), Lambda = 2 pi / Delta_k(lambda_0):
        Delta_k_QPM(lambda) = Delta_k(lambda) - Delta_k(lambda_0)
        T(lambda) = sinc^2(Delta_k_QPM L / 2),   sinc(x) = sin(x) / x,   so T(lambda_0) = 1
    Where Delta_k is not monotonic, it can return to Delta_k(lambda_0) at other wavelengths: the same poling period
    phase-matches there too, so T has more peaks of height 1 (usually narrow, where Delta_k is steep).
    Evaluated on the 1 nm FH grid plus a fine grid (_fine_grid) over every stretch where T can be non-negligible,
    so the step adapts to L and to the dispersion (~0.003 nm for the narrowest t_LN = 200 nm peaks at 4 mm).

    te00: the geometry's TE00 track (read_tracks); dk_geom: its delta_k_TE00 rows (1 nm grid, with the slope).
    Returns (curve, info): curve has lam_FH_nm, lam_SH_nm, dk_qpm_rad_per_um, transfer; info is a dict for a device table.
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


def fmt_3sig(v):
    """3 significant figures without a trailing '.' (0.190, 41.6, 118); 'n/a' for NaN (peak runs off the data)."""
    if not np.isfinite(v):
        return "n/a"
    v = float(f"{v:.3g}")  # round first, so e.g. 99.96 -> 100 (not 100.0)
    return f"{v:.{max(0, 2 - int(np.floor(np.log10(abs(v)))))}f}" if v else "0"


def nice_fh_step(span_nm, max_ticks=8):
    """Smallest FH tick step of 1, 2 or 5 x 10^n nm giving at most max_ticks ticks over span_nm (SH step = half)."""
    for e in range(-4, 4):
        for m in (1, 2, 5):
            if span_nm / (m * 10.0**e) <= max_ticks:
                return m * 10.0**e
    return 100.0


def plot_transfer_curves(dev_t, curves_t, x_col, setup_axes, bounds, ylabel, title, curve_col, colors, legend_title,
                         label=None, fwhm_col=None, fwhm_label="", xlim=None):
    """
    QPM transfer functions of some devices (dev_t: device-table rows, with curve_col, x_point, period_um; curves_t:
    their curves, with x_col and transfer), colored by curve_col (colors: {value: color}, sweep_colors). Solid: poled
    for a black X; dashed: poled for a red X. Legend (titled legend_title): label(dev) per device (default: its
    curve_col value and poling period). setup_axes(ax[, xlim, step]): the wavelength axes; bounds: the full x range
    [nm]. xlim: zoom to this range, widened to round ticks (1/2/5 x 10^n nm steps) inside bounds. fwhm_col: add a
    second title line with each device's FWHM (keyed by Lambda if several), labelled 'FWHM (fwhm_label)'.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE, tight_layout=True)
    for (_, dev), curve in zip(dev_t.iterrows(), curves_t):
        ax.plot(curve[x_col], curve["transfer"], color=colors[dev[curve_col]], lw=2,
                ls="-" if dev["x_point"] == "black" else "--",
                label=rf"{dev[curve_col]}, $\Lambda$ = {dev['period_um']:.3f} µm" if label is None else label(dev),
                rasterized=True)

    if xlim is None:
        setup_axes(ax)
    else:
        step = nice_fh_step(xlim[1] - xlim[0])
        lo = max(np.floor(xlim[0] / step) * step, bounds[0])
        hi = min(np.ceil(xlim[1] / step) * step, bounds[1])
        setup_axes(ax, (lo, hi), step)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(ylabel, fontsize=LABEL_FS)
    if fwhm_col is not None:
        fwhms = [fmt_3sig(d[fwhm_col]) + (" nm" if np.isfinite(d[fwhm_col]) else "")
                 + (rf" ($\Lambda$ = {d['period_um']:.3f} µm)" if len(dev_t) > 1 else "") for _, d in dev_t.iterrows()]
        title += f"\nFWHM ({fwhm_label}) = " + ", ".join(fwhms)
    ax.set_title(title, fontsize=TITLE_FS, pad=12)
    ax.legend(title=legend_title, fontsize=LEGEND_FS, title_fontsize=LEGEND_FS,
              loc="center left", bbox_to_anchor=(1.01, 0.5))
    return fig, ax


def zoom_window(dev_w, suffix="FH", bounds=None):
    """
    Range [nm] spanning the main lobes (the peaks at their X's) of these devices, plus ZOOM_MARGIN_FWHM FWHMs on each
    side, inside bounds (default: the full 800-2000 nm FH range). If a lobe runs off the data on one side (its X at
    the range edge, or its lobe cut off by the TE00 cutoff), its width is estimated from the other side and its missing
    edge put at lambda_0 +- that width / 2; if on both sides, the full bounds are returned.
    Secondary phase-matching peaks elsewhere are not included (they are in the full-range figures).
    suffix: the device-table column suffix of the x-axis wavelength (FH for SHG, lam1 for SFG).
    """
    bounds = (LAM_FH_NM[0], LAM_FH_NM[-1]) if bounds is None else bounds
    lo_e, hi_e = dev_w[f"lobe_lo_{suffix}_nm"], dev_w[f"lobe_hi_{suffix}_nm"]
    if (lo_e.isna() & hi_e.isna()).any():
        return bounds
    lam0 = dev_w[f"lam0_{suffix}_nm"]
    fwhm = dev_w[f"fwhm_{suffix}_nm"].fillna(2 * np.fmax(lam0 - lo_e, hi_e - lam0))  # one-sided estimate
    lo = (lo_e.fillna(lam0 - fwhm / 2) - ZOOM_MARGIN_FWHM * fwhm).min()
    hi = (hi_e.fillna(lam0 + fwhm / 2) + ZOOM_MARGIN_FWHM * fwhm).max()
    return max(lo, bounds[0]), min(hi, bounds[1])


# ============================================================================ #
# Running independent jobs (e.g. one per geometry) in parallel worker processes
# ============================================================================ #
_TF_SETTINGS = ("TF_X_MAX", "TF_PHASE_STEP", "ZOOM_MARGIN_FWHM")  # read only by the functions here: copied to workers


def _changed_rcparams():
    """This process's matplotlib rcParams that differ from matplotlib's defaults (backend settings excluded)."""
    skip = {"backend", "backend_fallback", "interactive"}
    return {k: v for k, v in mpl.rcParams.items() if k not in skip and v != mpl.rcParamsDefault[k]}


def _worker_init(rc, tf_settings):
    """Start of a worker process: draw with Agg (a worker displays nothing), with the parent's rcParams and settings."""
    mpl.use("Agg")
    mpl.rcParams.update(rc)
    globals().update(tf_settings)


@contextlib.contextmanager
def _main_script_hidden():
    """
    While worker processes start: hide the calling script from them. With the spawn start method (Windows, macOS),
    each new process first re-runs the main script (sys.modules['__main__'].__file__, or its module name under
    python -m), unless the script's code is guarded by `if __name__ == '__main__'`, which the #%% cell scripts are not:
    every worker would re-run the whole analysis. The workers only need the shared modules, which they import.
    """
    main = sys.modules["__main__"]
    saved = {k: main.__dict__[k] for k in ("__file__", "__spec__") if k in main.__dict__}
    main.__dict__.pop("__file__", None)
    main.__spec__ = None
    try:
        yield
    finally:
        main.__dict__.pop("__spec__", None)
        main.__dict__.update(saved)


def run_jobs(func, jobs, n_workers):
    """
    [func(job) for job in jobs], in order. n_workers > 1: in a pool of that many worker processes (at most one per
    job and one per CPU), started with the spawn start method on every platform; else in this process.
    func must be importable by the workers, i.e. defined at the top level of a module (analyze_*_common.py, not a
    script), and the jobs and results must be picklable. The workers draw with Agg, using this process's changed
    rcParams and its TF_X_MAX, TF_PHASE_STEP and ZOOM_MARGIN_FWHM; any other change made here at run time (e.g. to a
    module constant) does not reach them: they import the modules afresh from disk.
    """
    jobs = list(jobs)
    n = min(n_workers, len(jobs), os.cpu_count() or 1)
    if n <= 1:
        return [func(job) for job in jobs]
    ctx = multiprocessing.get_context("spawn")
    with _main_script_hidden():  # the whole pool's lifetime, so a worker restarted mid-run is covered too
        with ctx.Pool(n, initializer=_worker_init,
                      initargs=(_changed_rcparams(), {k: globals()[k] for k in _TF_SETTINGS})) as pool:
            return pool.map(func, jobs, chunksize=1)
