"""
Shared sum-frequency-generation (SFG) helpers of the MPBX sweep analysis scripts (analyze_airclad_sims.py,
analyze_undercut_sims.py, analyze_conformal_clad.py, SFG_2799.py, SFG_airclad.py): the TE00(lambda_1) + TE00(lambda_2) -> TE00(lambda_3) phase
mismatch for a fixed lambda_2 or over a 2D (lambda_1, lambda_2) grid, the 2D flat points of that map, first-order QPM
transfer functions at them or for a given poling period (one device with both lasers tuned), the poling period that
phase-matches the widest lambda_3 range inside the lasers' tuning ranges, the SFG plots, and the per-geometry /
per-device 2D-SFG jobs that run_jobs (analyze_sims_common.py) runs in parallel worker processes.

Process: omega_3 = omega_1 + omega_2, i.e. 1/lambda_3 = 1/lambda_1 + 1/lambda_2 (vacuum wavelengths), with
    Delta_k = k_3 - k_2 - k_1 = 2 pi (n_3 / lambda_3 - n_2 / lambda_2 - n_1 / lambda_1)   [rad/um]
and first-order QPM poling period Lambda = 2 pi / Delta_k. With lambda_1 = lambda_2 it reduces to SHG
(delta_k_TE00 in analyze_sims_common.py). Units as in analyze_sims_common.py: lengths in nm unless a name says _um,
wavenumbers and Delta_k in rad/um, poling period in um.

The 2D-map settings below are only the defaults of the functions' keyword arguments: the scripts pass their own.
The plot formatting (FIGSIZE, font sizes, FH_REF_LINES_NM) is read from analyze_sims_common.py when a figure is made.
Scripts reload this module after analyze_sims_common.py (their import cell), so edits to either take effect there.
"""
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch, Rectangle
import pandas as pd
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.ndimage import binary_dilation, binary_erosion, label
from scipy.optimize import brentq

import analyze_sims_common as asc

# 2D-SFG defaults (sfg2d_reliable, sfg2d_flat_points, sfg2d_transfer)
SFG2D_EDGE_MARGIN_NM = 10  # 2D flat points must be this far from every edge (solved range, lambda_3 limit, TE00 cutoff)
SFG2D_TE_FRAC_MIN = 0.9    # ... and not on a TE/TM anticrossing: te_frac >= this at all three waves
SFG2D_NG_GAP_MAX = 0.02    # ... and no under-resolved feature: |chord n_g - solver n_g| <= this in each wave's interval
FLAT2D_MERGE_NM = 20       # flat cells closer than this belong to one flat region (broad valleys come out fragmented)
FLAT2D_GRAD_TOL = 1e-7     # [rad/um per nm] a refined point counts as stationary only if |grad Delta_k| < this
FLAT2D_COLUMNS = ["lam1_nm", "lam2_nm", "lam3_nm", "delta_k_rad_per_um", "period_um", "grad_rad_per_um_per_nm",
                  "d2Dk_dlam2_2_rad_per_um_per_nm2", "te_frac_min", "region_extent_nm", "best"]


# ============================================================================ #
# SFG wavelengths and phase mismatch
# ============================================================================ #
def lam3_sfg(lam1_nm, lam2_nm):
    """SFG output wavelength lambda_3 = 1 / (1/lambda_1 + 1/lambda_2) [nm] (omega_3 = omega_1 + omega_2)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1 / (1 / np.asarray(lam1_nm, dtype=float) + 1 / lam2_nm)


def lam1_sfg(lam3_nm, lam2_nm):
    """Inverse of lam3_sfg: lambda_1 = 1 / (1/lambda_3 - 1/lambda_2) [nm]."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1 / (1 / np.asarray(lam3_nm, dtype=float) - 1 / lam2_nm)


def sfg_arrays(interps, lam1_nm, lam2_nm):
    """
    TE00 + TE00 -> TE00 SFG quantities as a dict of arrays, for lambda_1 and lambda_2 of any broadcastable shapes (e.g. a
    2D (lambda_1, lambda_2) grid). interps: te00_interpolants(te00) (analyze_sims_common.py). Keys: lam1_nm, lam2_nm,
    lam3_nm, neff_1/2/3, ng_1/2/3, te_frac_1/2/3, delta_k_rad_per_um, period_um, and the slopes
        dDelta_k/dlambda_1 = 2 pi (n_g1 - n_g3) / lambda_1^2   [rad/um per nm of lambda_1]   (dDk_dlam1_rad_per_um_per_nm)
        dDelta_k/dlambda_2 = 2 pi (n_g2 - n_g3) / lambda_2^2   [rad/um per nm of lambda_2]   (dDk_dlam2_rad_per_um_per_nm)
    Here n_g = n_eff - lambda dn_eff/dlambda of the interpolated n_eff (equal to the solver's n_g at solved wavelengths), so
    the slopes are the exact derivatives of this Delta_k. NaN where any of the three wavelengths is outside the solved
    TE00 branch.
    """
    lam_s, neff, _, te_frac_lin = interps
    lam1, lam2 = (np.array(a) for a in np.broadcast_arrays(np.asarray(lam1_nm, dtype=float),
                                                           np.asarray(lam2_nm, dtype=float)))
    with np.errstate(divide="ignore", invalid="ignore"):
        lam3 = 1 / (1 / lam1 + 1 / lam2)
    ok = asc.within_solved(lam1, lam_s) & asc.within_solved(lam2, lam_s) & asc.within_solved(lam3, lam_s)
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
    features. (The SFG transfer-function grids and the 2D flat points, sfg2d_flat_points, use these exact slopes; SHG's
    flat_points uses a separate spline of the solver n_g.)
    NaN where any of the three wavelengths is outside the solved TE00 branch (e.g. TE00 cut off at lambda_2).
    With lambda_1 = lambda_2 its Delta_k reduces to delta_k_TE00 (SHG). Columns: the sfg_arrays keys but
    dDk_dlam2_rad_per_um_per_nm.
    """
    sfg = sfg_arrays(asc.te00_interpolants(te00), lam1_nm, float(lam2_nm))
    sfg.pop("dDk_dlam2_rad_per_um_per_nm")
    return pd.DataFrame(sfg)


def setup_sfg_axes(ax, xlim, lam2_nm, step=None, xlabel=None):
    """
    lambda_1 x-axis over xlim = (low, high) [nm] (round ticks of 1/2/5 x 10^n nm, or every step nm) with the SFG output
    wavelength lambda_3 twin axis on top, for the fixed partner wavelength lam2_nm. lambda_3 is not proportional to
    lambda_1, so its ticks are placed exactly above the lambda_1 ticks and labelled with their lambda_3 values (decimals
    to resolve the step); the major grid; and the FH reference lines. xlabel: x-axis label (default lambda_1).
    Returns the lambda_3 axis.
    """
    lo, hi = xlim
    step = asc.nice_fh_step(hi - lo) if step is None else step
    for lam in asc.FH_REF_LINES_NM:
        ax.axvline(lam, color="k", ls="--", lw=1, alpha=0.5)
    ax.set_xlim(lo, hi)
    ticks = step * np.arange(np.ceil(lo / step - 1e-9), np.floor(hi / step + 1e-9) + 1)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{round(v, 6):.10g}"))
    ax.set_xlabel(r"$\lambda_1$ wavelength (nm)" if xlabel is None else xlabel, fontsize=asc.LABEL_FS)
    ax.tick_params(labelsize=asc.TICK_FS)
    ax.grid(True, which="major", axis="both", color="k", alpha=0.5)

    lam2 = float(lam2_nm)  # fixed now, so an open figure keeps its lambda_3 axis
    ax_3 = ax.secondary_xaxis("top", functions=(lambda x: lam3_sfg(x, lam2), lambda x: lam1_sfg(x, lam2)))
    step_3 = step * (lam3_sfg((lo + hi) / 2, lam2) / ((lo + hi) / 2)) ** 2  # ~ lambda_3 spacing of the ticks
    decimals = max(1, int(np.ceil(-np.log10(step_3))) + 1)
    ax_3.set_xticks(lam3_sfg(ticks, lam2))
    ax_3.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.{decimals}f}"))
    ax_3.set_xlabel(r"SFG wavelength $\lambda_3$ (nm)", fontsize=asc.LABEL_FS)
    ax_3.tick_params(labelsize=asc.TICK_FS)
    return ax_3


# ============================================================================ #
# 2D SFG: Delta_k(lambda_1, lambda_2) maps, reliability and 2D flat points
# ============================================================================ #
def ng_gap_nodes(te00, lam_nm):
    """
    How badly the solver interval [lam_i, lam_i+1] around lam_nm is resolved: |n_g of the n_eff chord - the mean solver
    n_g of its two ends|, with chord n_g = mean n_eff - lam_mid (n_i+1 - n_i) / (lam_i+1 - lam_i). Smooth intervals give
    ~1e-3; an under-resolved TE/TM anticrossing inside the interval gives several 1e-2, even when te_frac at both ends
    still looks fine (e.g. airclad t_LN = 500 nm, W = 1800 nm at 920-940 nm: 0.046 with te_frac 0.91).
    """
    lam_s, n, ng = te00["lam_nm"].to_numpy(float), te00["neff"].to_numpy(), te00["ng"].to_numpy()
    i = np.clip(np.searchsorted(lam_s, np.asarray(lam_nm, dtype=float), side="right") - 1, 0, len(lam_s) - 2)
    chord_ng = (n[i] + n[i + 1]) / 2 - (lam_s[i] + lam_s[i + 1]) / 2 * (n[i + 1] - n[i]) / (lam_s[i + 1] - lam_s[i])
    return np.abs(chord_ng - (ng[i] + ng[i + 1]) / 2)


def sfg2d_reliable(te00, lam1_nm, lam2_nm, lam3_nm, te_frac_min=SFG2D_TE_FRAC_MIN, ng_gap_max=SFG2D_NG_GAP_MAX):
    """
    True where the interpolated TE00 data are trustworthy at all three SFG waves: te_frac_nodes_min >= te_frac_min (no
    TE/TM anticrossing at the bracketing solved points) and ng_gap_nodes <= ng_gap_max (no under-resolved feature inside
    the solver interval).
    """
    ok = np.ones(np.broadcast(lam1_nm, lam2_nm, lam3_nm).shape, bool)
    for lam in (lam1_nm, lam2_nm, lam3_nm):
        ok &= (asc.te_frac_nodes_min(te00, lam) >= te_frac_min) & (ng_gap_nodes(te00, lam) <= ng_gap_max)
    return ok


def sfg2d_maps(te00, lam_grid_nm):
    """
    Delta_k(lambda_1, lambda_2) of one geometry (its TE00 track, read_tracks) on the square grid lam_grid_nm x
    lam_grid_nm (uniform steps), rows = lambda_2 and columns = lambda_1, with 1/lambda_3 = 1/lambda_1 + 1/lambda_2: the
    sfg_arrays dict of 2D arrays (lam3_nm: the SFG output wavelength). NaN where lambda_1, lambda_2 or lambda_3 is
    outside the solved TE00 branch (e.g. lambda_3 below the shortest solved wavelength: the short-wavelength corner).
    Delta_k(lambda_1, lambda_2) = Delta_k(lambda_2, lambda_1).
    """
    L1, L2 = np.meshgrid(lam_grid_nm, lam_grid_nm)
    return sfg_arrays(asc.te00_interpolants(te00), L1, L2)


def _map_grid(maps):
    """(lambda grid [nm], its step [nm]) of a sfg2d_maps result: the same grid on both axes."""
    lam = maps["lam1_nm"][0]
    return lam, float(lam[1] - lam[0])


def _sign_change_cells(A):
    """True for the grid cells (2 x 2 corner groups) over which A changes sign, with all four corners finite."""
    q = np.stack([A[:-1, :-1], A[1:, :-1], A[:-1, 1:], A[1:, 1:]])
    with np.errstate(invalid="ignore"):
        return np.all(np.isfinite(q), axis=0) & (q.min(axis=0) < 0) & (q.max(axis=0) > 0)


def sfg2d_flat_points(te00, maps, edge_margin_nm=SFG2D_EDGE_MARGIN_NM, te_frac_min=SFG2D_TE_FRAC_MIN,
                      ng_gap_max=SFG2D_NG_GAP_MAX, merge_nm=FLAT2D_MERGE_NM, grad_tol=FLAT2D_GRAD_TOL):
    """
    2D flat points of one geometry's Delta_k(lambda_1, lambda_2) map (sfg2d_maps): stationary points, grad Delta_k = 0,
    i.e. n_g1 = n_g2 = n_g3 (all three waves group-velocity matched), where Delta_k is flat in every direction.
    Found as grid cells where both dDelta_k/dlambda_1 and dDelta_k/dlambda_2 change sign. Such cells closer than
    merge_nm form one flat region (regions can be extended: e.g. a valley along the anti-diagonal through an SHG
    flat point when the group index is nearly constant, which the sign changes only catch in fragments). Each region's
    cells are tried from the flattest down, refining |grad Delta_k| on nested local grids (+-1 step, then step/20,
    then step/400); the first that reaches a true stationary point (|grad| < grad_tol) represents the region.
    Regions with none are dropped (listed in the result's attrs["dropped"]). region_extent_nm = the size of the region.
    Edge care: every cell corner must be at least edge_margin_nm from any invalid point (the solved-range limits,
    the lambda_3 limit, the TE00 cutoff), and the data must be reliable at all three waves (sfg2d_reliable with
    te_frac_min, ng_gap_max: no TE/TM anticrossing at the bracketing solved points, no under-resolved feature inside the
    solver interval), since both make spurious sign changes. Delta_k is symmetric, so points are stored with
    lambda_1 <= lambda_2 (lambda_1 = the shorter wavelength, fixed in sfg2d_transfer); mirror duplicates merge.
    best: the smallest |d^2 Delta_k / dlambda_2^2|, i.e. the flattest when the longer wavelength is tuned (SHG rule:
    smallest curvature). Returns a DataFrame with FLAT2D_COLUMNS (empty if the geometry has no 2D flat point).
    """
    interps = asc.te00_interpolants(te00)
    _, step = _map_grid(maps)
    dk, g1, g2 = maps["delta_k_rad_per_um"], maps["dDk_dlam1_rad_per_um_per_nm"], maps["dDk_dlam2_rad_per_um_per_nm"]
    L1, L2, L3 = maps["lam1_nm"], maps["lam2_nm"], maps["lam3_nm"]
    margin = int(np.ceil(edge_margin_nm / step))
    inner = np.isfinite(dk)
    if margin:
        inner = binary_erosion(inner, structure=np.ones((3, 3), bool), iterations=margin, border_value=0)
    good = inner & sfg2d_reliable(te00, L1, L2, L3, te_frac_min, ng_gap_max)
    corners = good[:-1, :-1] & good[1:, :-1] & good[:-1, 1:] & good[1:, 1:]
    cand = _sign_change_cells(g1) & _sign_change_cells(g2) & corners & (L2[:-1, :-1] + step >= L1[:-1, :-1])

    grad_of = lambda s: np.hypot(s["dDk_dlam1_rad_per_um_per_nm"], s["dDk_dlam2_rad_per_um_per_nm"])
    grad_grid = np.hypot(g1, g2)
    grad_cell = (grad_grid[:-1, :-1] + grad_grid[1:, :-1] + grad_grid[:-1, 1:] + grad_grid[1:, 1:]) / 4
    reach = int(np.ceil(merge_nm / 2 / step))  # dilate by half the merge distance: fragments join
    joined = binary_dilation(cand, structure=np.ones((3, 3), bool), iterations=reach) if reach else cand
    regions, n_regions = label(joined, structure=np.ones((3, 3), bool))

    def refine(i, j):
        """Minimize |grad Delta_k| around cell (i, j) on nested 41 x 41 grids; returns (|grad|, lambda_1, lambda_2)."""
        lam1, lam2, grad = L1[i, j] + step / 2, L2[i, j] + step / 2, np.inf  # cell center
        for half in (step, step / 20, step / 400):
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
        extent = float(np.hypot(*(np.ptp(cells, axis=0) + 1)) * step)
        best_try = (np.inf, np.nan, np.nan)
        for i, j in cells[np.argsort(grad_cell[tuple(cells.T)])]:  # flattest cell first
            best_try = min(best_try, refine(i, j))
            if best_try[0] < grad_tol:
                break
        grad, lam1, lam2 = best_try
        if grad < grad_tol and sfg2d_reliable(te00, lam1, lam2, lam3_sfg(lam1, lam2), te_frac_min, ng_gap_max):
            pts.append((grad, min(lam1, lam2), max(lam1, lam2), extent))
        else:  # sign changes without a common zero (|grad| never vanishes): not a flat point
            dropped.append((round(min(lam1, lam2), 1), round(max(lam1, lam2), 1)))
    kept = []
    for p in sorted(pts):  # mirror images / near-duplicates (within 2 grid steps) merge, keeping the smallest |grad|
        if all(np.hypot(p[1] - q[1], p[2] - q[2]) > 2 * step for q in kept):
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
    te_min = np.minimum(np.minimum(asc.te_frac_nodes_min(te00, lam1), asc.te_frac_nodes_min(te00, lam2)),
                        asc.te_frac_nodes_min(te00, s["lam3_nm"]))
    flat = pd.DataFrame({"lam1_nm": lam1, "lam2_nm": lam2, "lam3_nm": s["lam3_nm"], "delta_k_rad_per_um": s["delta_k_rad_per_um"],
                         "period_um": s["period_um"], "grad_rad_per_um_per_nm": grad_of(s),
                         "d2Dk_dlam2_2_rad_per_um_per_nm2": curv, "te_frac_min": te_min,
                         "region_extent_nm": [p[3] for p in kept]}).sort_values("lam1_nm").reset_index(drop=True)
    flat["best"] = np.arange(len(flat)) == np.argmin(np.abs(flat["d2Dk_dlam2_2_rad_per_um_per_nm2"]))
    flat = flat[FLAT2D_COLUMNS]
    flat.attrs["dropped"] = dropped
    return flat


def _period_multiples(step_um, p_lo, p_hi):
    """Poling periods [um] that are whole multiples of step_um, strictly between p_lo and p_hi (rounded to 1e-9 um)."""
    k = np.arange(np.floor(p_lo / step_um), np.ceil(p_hi / step_um) + 1)
    p = np.round(k * step_um, 9)
    return p[(p > p_lo) & (p < p_hi)]


def plot_sfg2d_map(maps, flat, geom_label, label_step_um=None, fine_step_um=None):
    """
    Delta_k(lambda_1, lambda_2) map of one geometry (sfg2d_maps; flat: its sfg2d_flat_points): inferno, color range
    clipped to the 2nd-98th percentile (colorbar arrows), poling-period twin axis on the colorbar, white contours at
    poling periods inside the color range (each contour = every (lambda_1, lambda_2) pair that period phase-matches), the
    lambda_1 = lambda_2 (SHG) diagonal, and the 2D flat points (both mirror images; black = best). Grey: lambda_3 below the
    shortest solved wavelength, or TE00 cut off. geom_label: the geometry part of the title (e.g. t_LN, W_wg, cladding).
    Labelled contours: at the colorbar's round poling periods (ReciprocalLocator) by default; label_step_um: at the
    multiples of this period [um] instead. fine_step_um: also thinner, unlabelled contours at the multiples of this
    period [um] in between (None: none).
    """
    lam, step = _map_grid(maps)
    fig, ax = plt.subplots(figsize=asc.FIGSIZE, tight_layout=True)
    dk = maps["delta_k_rad_per_um"]
    vmin, vmax = np.nanpercentile(dk, [2, 98])
    cmap = plt.get_cmap("inferno").with_extremes(bad="0.85")  # invalid region: light grey
    half = step / 2
    extent = (lam[0] - half, lam[-1] + half, lam[0] - half, lam[-1] + half)
    im = ax.imshow(np.ma.masked_invalid(dk.astype(np.float32)), origin="lower", extent=extent, cmap=cmap, vmin=vmin,
                   vmax=vmax, interpolation="nearest", rasterized=True)  # float32: an open map keeps ~4x less memory

    p_lo, p_hi = 2 * np.pi / vmax, 2 * np.pi / vmin  # poling-period range of the color scale [um]
    if label_step_um is None:  # the round periods of the colorbar's poling-period axis
        levels = np.sort(2 * np.pi / asc.ReciprocalLocator(asc.dk_to_period).tick_values(p_lo, p_hi))
    else:
        levels = np.sort(2 * np.pi / _period_multiples(label_step_um, p_lo, p_hi))
    levels = levels[(levels > vmin) & (levels < vmax)]
    x_c, y_c, dk_c = lam[::2], maps["lam2_nm"][::2, 0], dk[::2, ::2]  # every other grid point: smooth enough, faster
    if fine_step_um is not None:
        fine_p = _period_multiples(fine_step_um, p_lo, p_hi)
        fine_p = fine_p[~np.isclose(fine_p[:, None], 2 * np.pi / levels[None, :], rtol=0, atol=1e-6).any(axis=1)]
        fine = np.sort(2 * np.pi / fine_p)
        fine = fine[(fine > vmin) & (fine < vmax)]
        if fine.size:
            ax.contour(x_c, y_c, dk_c, levels=fine, colors="w", linewidths=0.4, alpha=0.6)
    if levels.size:
        cs = ax.contour(x_c, y_c, dk_c, levels=levels, colors="w", linewidths=0.8, alpha=0.8)
        # one label per contour, at its point farthest from the frame, with a dark halo (readable on yellow and grey)
        manual = []
        for segs in cs.allsegs:
            pts = np.concatenate(segs) if len(segs) else np.empty((0, 2))
            if len(pts):
                to_frame = np.min(np.abs(np.c_[pts - [extent[0], extent[2]], [extent[1], extent[3]] - pts]), axis=1)
                manual.append(pts[np.argmax(to_frame)])
        for txt in ax.clabel(cs, fmt={lv: f"{2 * np.pi / lv:g} µm" for lv in cs.levels}, fontsize=asc.TICK_FS,
                             manual=manual):
            txt.set_path_effects([patheffects.withStroke(linewidth=2.5, foreground="k")])
    ax.plot(extent[:2], extent[2:], ls=":", color="w", lw=1, alpha=0.8)  # lambda_1 = lambda_2: SHG
    for best, color in ((False, "red"), (True, "black")):
        f = flat[flat["best"] == best]
        if f.empty:
            continue
        ax.plot(np.r_[f["lam1_nm"], f["lam2_nm"]], np.r_[f["lam2_nm"], f["lam1_nm"]], ls="none", marker="x", ms=10,
                mew=2.5, color=color, zorder=4, clip_on=False,  # an X near the frame stays whole
                path_effects=[patheffects.Stroke(linewidth=5, foreground="w"), patheffects.Normal()])

    ticks = np.arange(lam[0], lam[-1] + 1, 200)
    ax.set_xlim(extent[:2])
    ax.set_ylim(extent[2:])
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\lambda_1$ (nm)", fontsize=asc.LABEL_FS)
    ax.set_ylabel(r"$\lambda_2$ (nm)", fontsize=asc.LABEL_FS)
    ax.tick_params(labelsize=asc.TICK_FS)
    ax.grid(True, which="major", axis="both", color="k", alpha=0.5)
    n = len(flat)
    ax.set_title(rf"{geom_label}: SFG $\Delta k(\lambda_1, \lambda_2)$, $1/\lambda_3 = 1/\lambda_1 + 1/\lambda_2$" + "\n"
                 + (f"{n} 2D flat point{'s' if n > 1 else ''} (X, black = best)" if n else "no 2D flat point")
                 + rf"; grey: $\lambda_3$ < {lam[0]:g} nm or TE00 cut off; dotted: $\lambda_1 = \lambda_2$ (SHG)",
                 fontsize=asc.TITLE_FS, pad=12)

    # Colorbar right next to the (equal-aspect) map; the pad leaves room for its left-side Delta_k ticks and label
    cax = make_axes_locatable(ax).append_axes("right", size="4%", pad=1.1)
    cbar = fig.colorbar(im, cax=cax, extend="both")
    cbar.ax.yaxis.set_ticks_position("left")
    cbar.ax.yaxis.set_label_position("left")
    cbar.set_label(r"$\Delta k$ (rad/µm)", fontsize=asc.LABEL_FS)
    cbar.ax.tick_params(labelsize=asc.TICK_FS)
    ax_pp = cbar.ax.secondary_yaxis("right", functions=(asc.dk_to_period, asc.dk_to_period))
    ax_pp.yaxis.set_major_locator(asc.ReciprocalLocator(asc.dk_to_period))
    ax_pp.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax_pp.set_ylabel(r"Poling period $\Lambda = 2\pi/\Delta k$ (µm)", fontsize=asc.LABEL_FS)
    ax_pp.tick_params(labelsize=asc.TICK_FS)
    return fig, ax


# ============================================================================ #
# 2D SFG transfer functions: the shorter wavelength fixed, the longer one tuned
# ============================================================================ #
def sfg2d_transfer(te00, flat_pt, L_um, lam_tf_nm, te_frac_min=SFG2D_TE_FRAC_MIN, ng_gap_max=SFG2D_NG_GAP_MAX):
    """
    SFG transfer function of the device poled for one 2D flat point (a sfg2d_flat_points row): the shorter wavelength
    lambda_short = flat_pt lam1_nm is fixed (a fixed laser) and the longer one is tuned over its whole valid range
    (inside lam_tf_nm, the coarse grid of the tuned wavelength [nm]; lambda_3 and TE00 on the solved branch):
        Delta_k_QPM(lambda) = Delta_k(lambda_short, lambda) - Delta_k(lambda_short, lambda_0),  T = sinc^2(Delta_k_QPM L/2)
    with lambda_0 = flat_pt lam2_nm (T(lambda_0) = 1, Lambda = 2 pi / Delta_k(lambda_short, lambda_0)); qpm_transfer
    (analyze_sims_common.py) refines the grid wherever T is non-negligible. reliable: sfg2d_reliable (te_frac_min,
    ng_gap_max) at each tuned wavelength (False: a wave on a TE/TM anticrossing, curve untrustworthy there).
    Returns (curve, info): curve has lam_long_nm, lam3_nm, dk_qpm_rad_per_um, transfer, reliable; info is a dict for a
    device table.
    """
    lam_fix, lam0 = float(flat_pt["lam1_nm"]), float(flat_pt["lam2_nm"])
    dk_fun = lambda lam: delta_k_SFG(te00, lam, lam_fix)["delta_k_rad_per_um"].to_numpy()  # tuned = its lambda_1
    coarse = delta_k_SFG(te00, lam_tf_nm, lam_fix)
    dk0 = dk_fun(np.array([lam0]))[0]
    rate_x = np.abs(coarse["dDk_dlam1_rad_per_um_per_nm"].to_numpy()) * L_um / 2  # exact |dx/dlambda| [rad/nm]
    lam, dk_qpm, transfer, q = asc.qpm_transfer(dk_fun, lam_tf_nm, coarse["delta_k_rad_per_um"].to_numpy(), rate_x,
                                                lam0, dk0, L_um)
    tunable = lam_tf_nm[np.isfinite(coarse["delta_k_rad_per_um"].to_numpy())]
    reliable = sfg2d_reliable(te00, lam, np.full_like(lam, lam_fix), lam3_sfg(lam, lam_fix),  # False: anticrossing
                              te_frac_min, ng_gap_max)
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


def sfg_fixed_period_transfer(te00, lam1_nm, lam2_nm, period_um, L_um, te_frac_min=SFG2D_TE_FRAC_MIN,
                              ng_gap_max=SFG2D_NG_GAP_MAX):
    """
    SFG transfer function of a device with a given poling period, vs. lambda_1 with lambda_2 fixed:
        Delta_k_QPM(lambda_1) = Delta_k(lambda_1, lambda_2) - 2 pi / period_um,   T = sinc^2(Delta_k_QPM L / 2)
    lam1_nm: the lambda_1 grid [nm]; it sets the tuning range, and qpm_transfer (analyze_sims_common.py) adds a fine grid
    wherever T is non-negligible, so the peaks are resolved whatever its step. lam2_nm: the fixed lambda_2 [nm].
    Phase matching (T = 1) where Delta_k = 2 pi / period_um, found by root finding between the grid points where
    Delta_k_QPM changes sign; the first such lambda_1 is lambda_0, whose main lobe gives the FWHM. If there is none in
    the range, lambda_0 is the grid point of smallest |Delta_k_QPM| (T < 1 there) and the FWHM is NaN.
    reliable: sfg2d_reliable (te_frac_min, ng_gap_max) at each lambda_1 (False: a wave on a TE/TM anticrossing).
    Returns (curve, info): curve has lam1_nm, lam2_nm, lam3_nm, delta_k_rad_per_um, dk_qpm_rad_per_um, transfer,
    reliable; info is a dict for a device table: lam2_nm, period_um, n_phase_matched (zeros of Delta_k_QPM in range),
    lam1_pm_nm and lam3_pm_nm (lambda_0, NaN if not phase-matched), transfer_max, fwhm_lam1_nm, fwhm_lam3_nm,
    lobe_lo_lam1_nm, lobe_hi_lam1_nm, fine_step_nm, samples_per_fwhm, n_lobes_above_half, reliable (the whole curve),
    main_lobe_reliable (the main lobe at lambda_0, between its half-max edges; if not phase-matched: wherever T >= 0.5,
    so True when T never reaches 0.5).
    """
    interps = asc.te00_interpolants(te00)
    lam2 = float(lam2_nm)
    lam_c = np.asarray(lam1_nm, dtype=float)
    coarse = sfg_arrays(interps, lam_c, lam2)
    dk_c = coarse["delta_k_rad_per_um"]
    dk0 = 2 * np.pi / period_um
    dk_fun = lambda lam: sfg_arrays(interps, lam, lam2)["delta_k_rad_per_um"]
    rate_x = np.abs(coarse["dDk_dlam1_rad_per_um_per_nm"]) * L_um / 2  # exact |dx/dlambda_1| [rad/nm]

    x = dk_c - dk0
    if not np.isfinite(x).any():
        raise ValueError(f"lambda_2 = {lam2:g} nm: TE00 is not guided at all three waves anywhere on the lambda_1 grid")
    with np.errstate(invalid="ignore"):
        brackets = np.flatnonzero(np.sign(x[:-1]) * np.sign(x[1:]) <= 0)  # NaN: no bracket
    zeros = np.unique(np.round([brentq(lambda l: dk_fun(np.array([l]))[0] - dk0, lam_c[k], lam_c[k + 1], xtol=1e-9)
                                for k in brackets], 6))
    lam0 = zeros[0] if zeros.size else lam_c[np.nanargmin(np.abs(x))]
    lam, dk_qpm, transfer, q = asc.qpm_transfer(dk_fun, lam_c, dk_c, rate_x, lam0, dk0, L_um)
    lam3 = lam3_sfg(lam, lam2)
    reliable = sfg2d_reliable(te00, lam, np.full_like(lam, lam2), lam3, te_frac_min, ng_gap_max)
    curve = pd.DataFrame({"lam1_nm": lam, "lam2_nm": lam2, "lam3_nm": lam3, "delta_k_rad_per_um": dk_qpm + dk0,
                          "dk_qpm_rad_per_um": dk_qpm, "transfer": transfer, "reliable": reliable})
    pm = bool(zeros.size)
    nan_if_not_pm = lambda v: v if pm else np.nan
    if pm:  # the main lobe; an edge where it runs off the data is the end of the curve
        lobe = ((lam >= np.nan_to_num(q["lobe_lo_nm"], nan=lam[0])) & (lam <= np.nan_to_num(q["lobe_hi_nm"], nan=lam[-1])))
    else:
        lobe = np.nan_to_num(transfer) >= 0.5
    info = {"lam2_nm": lam2, "period_um": period_um, "n_phase_matched": int(zeros.size),
            "lam1_pm_nm": nan_if_not_pm(lam0), "lam3_pm_nm": nan_if_not_pm(float(lam3_sfg(lam0, lam2))),
            "transfer_max": float(np.nanmax(transfer)) if np.isfinite(transfer).any() else np.nan,
            "fwhm_lam1_nm": nan_if_not_pm(q["fwhm_nm"]),
            "fwhm_lam3_nm": nan_if_not_pm(float(lam3_sfg(q["lobe_hi_nm"], lam2) - lam3_sfg(q["lobe_lo_nm"], lam2))),
            "lobe_lo_lam1_nm": nan_if_not_pm(q["lobe_lo_nm"]), "lobe_hi_lam1_nm": nan_if_not_pm(q["lobe_hi_nm"]),
            "fine_step_nm": q["fine_step_nm"], "samples_per_fwhm": nan_if_not_pm(q["samples_per_fwhm"]),
            "n_lobes_above_half": q["n_lobes_above_half"], "reliable": bool(reliable.all()),
            "main_lobe_reliable": bool(reliable[lobe].all())}
    return curve, info


def sfg_sweep_transfers(te00, lam1_nm, lam2_values_nm, period_um, L_um, te_frac_min=SFG2D_TE_FRAC_MIN,
                        ng_gap_max=SFG2D_NG_GAP_MAX):
    """
    One device (poling period period_um, length L_um) with both lasers tuned: sfg_fixed_period_transfer for each
    lambda_2 of lam2_values_nm, lambda_1 tuned over the grid lam1_nm. Returns (devices, curves, skipped): devices = one
    info row per lambda_2 (DataFrame), curves[i] = the curve of devices row i, skipped = the lambda_2 values left out
    because TE00 is not guided at all three waves for any lambda_1.
    """
    interps = asc.te00_interpolants(te00)
    rows, curves, skipped = [], [], []
    for lam2 in lam2_values_nm:
        if not np.isfinite(sfg_arrays(interps, lam1_nm, float(lam2))["delta_k_rad_per_um"]).any():
            skipped.append(lam2)
            continue
        curve, info = sfg_fixed_period_transfer(te00, lam1_nm, lam2, period_um, L_um, te_frac_min, ng_gap_max)
        rows.append(info)
        curves.append(curve)
    return pd.DataFrame(rows), curves, skipped


def plot_sfg_sweep_transfer(devices, curves, lam3_lim, title, lam2_all=None, ref_lines_nm=()):
    """
    Transfer functions of one device vs. the SFG wavelength lambda_3, one curve per lambda_2 (devices, curves:
    sfg_sweep_transfers), colored by viridis over lam2_all (default: the devices' lambda_2 values), legend: lambda_2
    and the phase-matched lambda_1. Grey bands: lambda_3 where a wave is on a TE/TM anticrossing (then the title's last
    line gets a note). lam3_lim: the x range (low, high) [nm], round ticks of 1/2/5 x 10^n nm; y: 0-1 in 0.2 steps.
    ref_lines_nm: dashed vertical reference lines at these lambda_3 [nm]. Returns (fig, ax).
    """
    fig, ax = plt.subplots(figsize=asc.FIGSIZE, tight_layout=True)
    lam2_all = devices["lam2_nm"].to_numpy() if lam2_all is None else lam2_all
    colors = asc.sweep_colors(lam2_all, devices["lam2_nm"], plt.cm.viridis)
    for (_, d), curve in zip(devices.iterrows(), curves):
        pm = rf", $\lambda_1$ = {d['lam1_pm_nm']:.1f} nm" if d["n_phase_matched"] else ", not phase-matched"
        ax.plot(curve["lam3_nm"], curve["transfer"], color=colors[d["lam2_nm"]], lw=2, label=f"{d['lam2_nm']:g}{pm}",
                rasterized=True)
    lo, hi = lam3_lim
    for curve in curves:  # grey bands: the lambda_3 stretches of each curve where a wave is on a TE/TM anticrossing
        lam3 = curve["lam3_nm"].to_numpy()
        bad = ~curve["reliable"].to_numpy() & np.isfinite(curve["transfer"].to_numpy())
        edges = np.flatnonzero(np.diff(np.r_[0, bad.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            ax.axvspan(max(lam3[a], lo), min(lam3[b - 1], hi), color="0.85", zorder=0, lw=0)
    step = asc.nice_fh_step(hi - lo)  # round tick step (1/2/5 x 10^n nm), at most 8 ticks
    for lam in ref_lines_nm:
        ax.axvline(lam, color="k", alpha=0.5, ls="--", lw=2)
    ax.set_xlim(lo, hi)
    ax.set_xticks(step * np.arange(np.ceil(lo / step - 1e-9), np.floor(hi / step + 1e-9) + 1))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{round(v, 6):.10g}"))
    ax.set_ylim(0, 1)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
    ax.set_xlabel(r"SFG wavelength $\lambda_3$ (nm)", fontsize=asc.LABEL_FS)
    ax.set_ylabel(r"SFG transfer function $\mathrm{sinc}^2(\Delta k_{QPM} L_{pol}/2)$", fontsize=asc.LABEL_FS)
    ax.tick_params(labelsize=asc.TICK_FS)
    ax.grid(True, which="major", axis="both", color="k", alpha=0.5)
    ax.set_title(title + ("; grey: TE/TM anticrossing (unreliable)" if not devices["reliable"].all() else ""),
                 fontsize=asc.TITLE_FS, pad=12)
    ax.legend(title=r"$\lambda_2$ (nm), phase-matched $\lambda_1$", fontsize=asc.LEGEND_FS, title_fontsize=asc.LEGEND_FS,
              loc="center left", bbox_to_anchor=(1.01, 0.5))
    return fig, ax


# ============================================================================ #
# The poling period that phase-matches the widest lambda_3 range inside the lasers' tuning ranges
# ============================================================================ #
def contour_lam3_range(dk, lam3, K, ok=None):
    """
    lambda_3 extent of the phase-matching contour Delta_k = K [rad/um] on a 2D (lambda_1, lambda_2) grid, e.g. the
    rectangle of both lasers' tuning ranges (dk, lam3: 2D arrays on it, sfg_arrays). The contour's crossings of every
    grid edge (along rows and along columns) are located by linear interpolation of Delta_k - K, and lambda_3 is
    interpolated there. ok: the grid points that may count (e.g. sfg2d_reliable); an edge counts only if both its ends
    are ok and finite. Returns (lam3_min, lam3_max, n_crossings); (NaN, NaN, 0) if the contour does not cross the grid.
    """
    x = np.asarray(dk, dtype=float) - K
    ok = np.isfinite(x) if ok is None else np.asarray(ok, bool) & np.isfinite(x)
    lam3 = np.asarray(lam3, dtype=float)
    found = []
    for sl_a, sl_b in (((slice(None), slice(None, -1)), (slice(None), slice(1, None))),   # along rows (lambda_1)
                       ((slice(None, -1), slice(None)), (slice(1, None), slice(None)))):  # along columns (lambda_2)
        a, b = x[sl_a], x[sl_b]
        with np.errstate(invalid="ignore"):
            cross = ok[sl_a] & ok[sl_b] & (a * b <= 0) & (a != b)  # a sign change, or a zero at one end
        f = a[cross] / (a[cross] - b[cross])
        found.append(lam3[sl_a][cross] + f * (lam3[sl_b][cross] - lam3[sl_a][cross]))
    found = np.concatenate(found)
    return (found.min(), found.max(), found.size) if found.size else (np.nan, np.nan, 0)


def best_poling_period(dk, lam3, ok, periods_coarse_um, fine_step_um):
    """
    The poling period whose phase-matching contour spans the widest lambda_3 range on the grid (contour_lam3_range with
    dk, lam3, ok): a coarse sweep over periods_coarse_um (evenly spaced), then a fine sweep in fine_step_um steps over
    +- one coarse step around the best coarse period. If no coarse period phase-matches anywhere on the grid (its band
    of phase-matching periods is narrower than the coarse step), the fine sweep covers that band instead. Both fine
    sweeps stay inside the coarse range. Ties go to the shortest period.
    Returns (best, sweep): best = dict(period_um, lam3_min_nm, lam3_max_nm, lam3_range_nm, n_crossings, band_lo_um,
    band_hi_um), with period_um NaN and lam3_range_nm 0 if nothing phase-matches in the coarse range (band_lo/hi_um:
    the periods that phase-match some ok grid point); sweep = DataFrame(stage, period_um, lam3_min_nm, lam3_max_nm,
    lam3_range_nm, n_crossings), stage 'coarse' or 'fine'.
    """
    periods_coarse_um = np.asarray(periods_coarse_um, dtype=float)
    dk_ok = np.asarray(dk, dtype=float)[np.asarray(ok, bool) & np.isfinite(dk)]
    dk_ok = dk_ok[dk_ok > 0]  # only Delta_k > 0 has a (positive) poling period
    band = (2 * np.pi / dk_ok.max(), 2 * np.pi / dk_ok.min()) if dk_ok.size else (np.nan, np.nan)

    def sweep(periods, stage):
        rows = []
        for p in np.round(periods, 9):
            lo, hi, n = contour_lam3_range(dk, lam3, 2 * np.pi / p, ok)
            rows.append({"stage": stage, "period_um": p, "lam3_min_nm": lo, "lam3_max_nm": hi,
                         "lam3_range_nm": hi - lo if n else 0.0, "n_crossings": n})
        return pd.DataFrame(rows)

    coarse = sweep(periods_coarse_um, "coarse")
    step = float(np.median(np.diff(periods_coarse_um))) if periods_coarse_um.size > 1 else fine_step_um
    if coarse["n_crossings"].any():
        center = coarse.loc[coarse["lam3_range_nm"].idxmax(), "period_um"]
        fine_lo, fine_hi = max(center - step, periods_coarse_um.min()), min(center + step, periods_coarse_um.max())
    elif np.isfinite(band[0]) and band[1] >= periods_coarse_um.min() and band[0] <= periods_coarse_um.max():
        fine_lo, fine_hi = max(band[0], periods_coarse_um.min()), min(band[1], periods_coarse_um.max())
    else:
        fine_lo = fine_hi = None
    fine = sweep(np.arange(fine_lo, fine_hi + fine_step_um / 2, fine_step_um), "fine") if fine_lo is not None else None
    table = pd.concat([coarse, fine], ignore_index=True) if fine is not None else coarse
    hit = table[table["n_crossings"] > 0]
    if hit.empty:
        best = {"period_um": np.nan, "lam3_min_nm": np.nan, "lam3_max_nm": np.nan, "lam3_range_nm": 0.0, "n_crossings": 0}
    else:
        b = hit.loc[hit.sort_values(["lam3_range_nm", "period_um"], ascending=[False, True]).index[0]]
        best = b[["period_um", "lam3_min_nm", "lam3_max_nm", "lam3_range_nm", "n_crossings"]].to_dict()
    best.update(band_lo_um=band[0], band_hi_um=band[1])
    return best, table


def overlay_tuning_ranges(ax, maps, lam1_range_nm, lam2_range_nm, period_um=None, period_label=None):
    """
    On a plot_sfg2d_map figure (ax, maps: its sfg2d_maps): shade the two lasers' tuning ranges, lam1_range_nm (a
    vertical band) and lam2_range_nm (a horizontal band), in translucent white, so the rectangle where both overlap is
    brightest; and, with period_um, draw that poling period's phase-matching contour Delta_k = 2 pi / period_um in cyan:
    dashed across the map, bold inside the rectangle. Adds a legend in the lower left corner, which is always grey
    (lambda_3 below the solved range), so it hides no data or flat point (period_label: the contour's legend text).
    """
    for span in (ax.axvspan(*lam1_range_nm), ax.axhspan(*lam2_range_nm)):
        span.set(color="w", alpha=0.25, lw=0, zorder=1.5)  # above the map, below the contours
    handles = [Patch(facecolor="w", edgecolor="0.4", alpha=0.6,
                     label=rf"tuning: $\lambda_1$ = {lam1_range_nm[0]:g}-{lam1_range_nm[1]:g} nm, "
                           rf"$\lambda_2$ = {lam2_range_nm[0]:g}-{lam2_range_nm[1]:g} nm")]
    dk = maps["delta_k_rad_per_um"]
    if period_um is not None and np.isfinite(period_um) and np.nanmin(dk) < 2 * np.pi / period_um < np.nanmax(dk):
        # every other grid point, as plot_sfg2d_map's contours (an open figure keeps the contour's input grid)
        cs = ax.contour(maps["lam1_nm"][0, ::2], maps["lam2_nm"][::2, 0], dk[::2, ::2], [2 * np.pi / period_um],
                        colors="c", linewidths=1.2, linestyles="--", zorder=3)
        inside = LineCollection(cs.allsegs[0], colors="c", linewidths=3, zorder=3)  # the same paths, bold, clipped
        ax.add_collection(inside, autolim=False)
        inside.set_clip_path(Rectangle((lam1_range_nm[0], lam2_range_nm[0]), lam1_range_nm[1] - lam1_range_nm[0],
                                       lam2_range_nm[1] - lam2_range_nm[0], transform=ax.transData))
        handles.append(plt.Line2D([], [], color="c", lw=3,
                                  label=period_label or rf"$\Lambda$ = {period_um:.3f} µm phase-matched"))
    ax.legend(handles=handles, loc="lower left", fontsize=asc.LEGEND_FS, framealpha=0.9)


def plot_sfg2d_transfer(dev, curve, geom_label, L_pol_mm, colors, curve_col="W_wg_nm", legend_title=r"$W_{wg}$ (nm)"):
    """
    One 2D-SFG device (a one-row device table with curve_col, x_point ('black' / 'red': solid / dashed line) and the
    sfg2d_transfer info; curve: its sfg2d_transfer curve): transfer function vs. the tuned wavelength (the longer one at the flat point; the zoom can extend below the
    fixed one), zoomed to its peak, with lambda_3 on top. If the main lobe runs past the end of the tunable range, the
    zoom uses its known half and the title gives a lower bound for the FWHM. Grey bands: tuned wavelengths where one of
    the three waves is on a TE/TM anticrossing (curve reliable False), where the curve is not trustworthy.
    geom_label: the geometry part of the title; L_pol_mm: poled length (title); colors: {curve_col value: color};
    legend_title: the legend's title (the legend entry is the device's curve_col value and poling period).
    """
    d = dev.iloc[0]
    bounds = (d["tuning_lo_nm"], d["tuning_hi_nm"])
    setup = lambda ax, xlim=None, step=None: setup_sfg_axes(ax, bounds if xlim is None else xlim, d["lam_fixed_nm"],
                                                            step, xlabel="tuned wavelength (nm)")
    one_sided = d["fwhm_long_nm"] if np.isfinite(d["fwhm_long_nm"]) else (
        d["tuning_hi_nm"] - d["lobe_lo_long_nm"] if np.isfinite(d["lobe_lo_long_nm"]) else d["lobe_hi_long_nm"] - d["tuning_lo_nm"])
    xlim = asc.zoom_window(dev.assign(fwhm_long_nm=one_sided), suffix="long", bounds=bounds)
    if np.isfinite(d["fwhm_long_nm"]):
        fwhm = f"FWHM = {asc.fmt_3sig(d['fwhm_long_nm'])} nm"
    elif np.isfinite(one_sided):
        fwhm = f"FWHM > {asc.fmt_3sig(one_sided)} nm (the main lobe runs past the end of the tunable range)"
    else:
        fwhm = "FWHM n/a"
    title = (rf"{geom_label}, SFG: fixed $\lambda$ = {d['lam_fixed_nm']:.1f} nm, $L_{{pol}}$ = {L_pol_mm:g} mm"
             + "\n" + fwhm)
    fig, ax = asc.plot_transfer_curves(dev, [curve], "lam_long_nm", setup, bounds,
                                       r"SFG transfer function $\mathrm{sinc}^2(\Delta k_{QPM} L_{pol}/2)$", title,
                                       curve_col, colors, legend_title, xlim=xlim)
    # Grey bands over the unreliable stretches of the tuned wavelength that are in view (title note only if any)
    lo, hi = ax.get_xlim()
    lam, bad = curve["lam_long_nm"].to_numpy(), ~curve["reliable"].to_numpy() & np.isfinite(curve["transfer"].to_numpy())
    edges = np.flatnonzero(np.diff(np.r_[0, bad.astype(int), 0]))
    spans = [(lam[a], lam[b - 1]) for a, b in zip(edges[::2], edges[1::2]) if lam[b - 1] >= lo and lam[a] <= hi]
    for a, b in spans:
        ax.axvspan(max(a, lo), min(b, hi), color="0.85", zorder=0, lw=0)
    if spans:
        ax.set_title(title + "; grey: TE/TM anticrossing (unreliable)", fontsize=asc.TITLE_FS, pad=12)
        ax.set_xlim(lo, hi)
    return fig, ax


# ============================================================================ #
# 2D-SFG jobs for run_jobs (analyze_sims_common.py): run one per geometry / device, in parallel worker processes
# ============================================================================ #
def sfg2d_geometry_job(geom, lam_grid_nm, stitch, edge_margin_nm, te_frac_min, ng_gap_max, merge_nm, grad_tol,
                       label_step_um=None, fine_step_um=None, dpi=None, keep_fig=False, repick=False):
    """
    The 2D SFG of one geometry, as one job. geom = (fpath_tracks, geom_label, save_path): its TE00 track is read from
    fpath_tracks (read_tracks; stitch: make it continuous across the chunk seams; repick: replace the solver's picks of
    slab modes by the rib mode, for partially etched ribs), its Delta_k(lambda_1, lambda_2) map
    computed on lam_grid_nm (sfg2d_maps) and its 2D flat points found (sfg2d_flat_points with edge_margin_nm,
    te_frac_min, ng_gap_max, merge_nm, grad_tol). If save_path (an .svg path, or None) or keep_fig: the map figure
    (plot_sfg2d_map with geom_label, label_step_um, fine_step_um), saved to save_path (dpi, default DPI; transparent).
    Returns (flat, dropped, fig): dropped = the candidates sfg2d_flat_points dropped (its attrs['dropped']); fig = the
    open figure if keep_fig (of use only when run in this process), else None.
    """
    fpath_tracks, geom_label, save_path = geom
    te00 = asc.read_tracks(fpath_tracks, "TE00", stitch, repick)
    maps = sfg2d_maps(te00, lam_grid_nm)
    flat = sfg2d_flat_points(te00, maps, edge_margin_nm, te_frac_min, ng_gap_max, merge_nm, grad_tol)
    fig = None
    if save_path is not None or keep_fig:
        fig, _ = plot_sfg2d_map(maps, flat, geom_label, label_step_um=label_step_um, fine_step_um=fine_step_um)
        if save_path is not None:
            fig.savefig(save_path, dpi=asc.DPI if dpi is None else dpi, transparent=True)
        if not keep_fig:
            plt.close(fig)
            fig = None
    return flat, flat.attrs.get("dropped", []), fig


def sfg2d_device_job(dev, L_um, lam_tf_nm, stitch, te_frac_min, ng_gap_max, L_pol_mm, curve_col, legend_title,
                     dpi=None, keep_fig=False, repick=False):
    """
    The SFG transfer function of one device poled at a 2D flat point, as one job. dev = (fpath_tracks, flat_pt, keys,
    geom_label, color, save_path): flat_pt is a sfg2d_flat_points row of the geometry whose TE00 track is in
    fpath_tracks (read_tracks with stitch and repick); its transfer function is sfg2d_transfer with L_um, lam_tf_nm,
    te_frac_min, ng_gap_max. keys: the device-table columns to put first (the geometry, x_point 'black' / 'red'; with curve_col).
    If save_path or keep_fig: its figure (plot_sfg2d_transfer with geom_label, L_pol_mm, the color of its curve_col
    value, legend_title), saved to save_path (dpi, default DPI; transparent).
    Returns (row, curve, fig): row = keys + the sfg2d_transfer info (one device-table row); curve = its transfer
    function; fig = the open figure if keep_fig, else None.
    """
    fpath_tracks, flat_pt, keys, geom_label, color, save_path = dev
    curve, info = sfg2d_transfer(asc.read_tracks(fpath_tracks, "TE00", stitch, repick), flat_pt, L_um, lam_tf_nm,
                                 te_frac_min, ng_gap_max)
    row = {**keys, **info}
    fig = None
    if save_path is not None or keep_fig:
        fig, _ = plot_sfg2d_transfer(pd.DataFrame([row]), curve, geom_label, L_pol_mm, {row[curve_col]: color},
                                     curve_col, legend_title)
        if save_path is not None:
            fig.savefig(save_path, dpi=asc.DPI if dpi is None else dpi, transparent=True)
        if not keep_fig:
            plt.close(fig)
            fig = None
    return row, curve, fig
