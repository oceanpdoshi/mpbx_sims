"""
Difference-frequency generation (DFG) idler tuning ranges: a fixed pump (omega_p) mixes with a tunable signal laser
(omega_s) to give the idler omega_i = omega_p - omega_s (phase matching: Delta k = k_p - k_s - k_i).

With c = lambda * omega / (2 pi) (vacuum wavelengths), omega_i = omega_p - omega_s is 1/lambda_i = 1/lambda_p - 1/lambda_s,
so DFG needs lambda_s > lambda_p. For each pump wavelength lambda_p, tuning lambda_s across its range sweeps the idler over
[lambda_i_min, lambda_i_max] (lambda_i falls as lambda_s grows: the longest signal gives the shortest idler). The figure
plots that idler range as a vertical line at each lambda_p on a grid, with
  - a shaded envelope: the idler range for every lambda_p in the pump range, not only the grid points,
  - one bottom panel per signal range: the idler tuning width Delta lambda_i = lambda_i_max - lambda_i_min vs lambda_p,
  - dashed horizontal lines at the isosbestic points ISOSBESTIC_PTS_NM (values labelled at the right); the lambda_i axis
    is widened where needed so every one is shown.
In frequency the idler tuning width is the signal's own (Delta nu_i = Delta nu_s, whatever lambda_p is); in wavelength
it scales ~ lambda_i^2, so it widens as the pump moves to longer wavelengths (closer to the signal).

Only energy conservation sets these ranges; the phase mismatch Delta k (QPM poling period) is not computed here.

Cases (pump anywhere in 400-600 nm): tunable signal 1020-1100 nm (1), 1250-1350 nm (2).

Run it cell by cell (#%%) in VS Code / Spyder, or top to bottom: `python dfg_tuning_ranges.py`.
Units: wavelengths in nm, angular frequencies in rad/s, frequencies in THz.
"""
#%% Imports and settings
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

SAVE_FIGS = True  # True: write the figure as .svg into OUT_DIR

LABEL_FS = 14
TICK_FS = 12
TITLE_FS = 14
LEGEND_FS = 12
FIGSIZE = (13.33, 7.5)  # default PowerPoint slide [in]
DPI = 300

C_M_PER_S = 299_792_458.0  # speed of light [m/s]

# QD laser and Indie for lamdba < 594nm.
# DFB_LASER_LINES = (399, 405, 450, 488, 515, 532, 561, 594)

LAMP_RANGE_NM = (400.0, 455.0)  # the pump can be set anywhere in this range [nm]
LAMP_STEP_NM = 50.0             # grid step [nm]: lines at the multiples of this step inside LAMP_RANGE_NM
N_DENSE = 1001                  # lambda_p samples for the shaded envelope and the Delta lambda_i curves
X_MINOR_STEP_NM = 10            # minor x ticks and vertical minor grid lines every this many nm; None for none
MAX_GRID_TICKS = 20             # an x tick at every grid lambda_p while there are at most this many (15 if the step
                                # is not a whole number of nm: labels like '412.5' are wider); else automatic ticks
ISOSBESTIC_PTS_NM = (584.0, 570.0, 548.0, 525.0)  # dashed horizontal lines at these idler wavelengths [nm]; () for none
                                                  # (same isosbestic points as SFG_2799.py / SFG_airclad.py)

# Tunable-signal range [nm] and plot color (Okabe-Ito, colorblind-safe) of each case
CASES = {
    "Signal 1": {"lams_nm": (1020.0, 1100.0), "color": "#0072B2"},
    "Signal 2": {"lams_nm": (1250.0, 1350.0), "color": "#009E73"},
}

# Plot styling
LINE_W = 2.5         # vertical range lines [pt]
CAP_SIZE = 10        # end caps of the range lines [pt]
SHADE_ALPHA = 0.15   # shaded envelope
REF_LINE_STYLE = dict(color="0.3", ls="--", lw=1.2, zorder=1.5)  # isosbestic lines: above the shading, below the range lines

#%% Paths
# Outputs go next to this script, in local_mode_solve/dfg_tuning_results/ (git-ignored).
# __file__ is undefined when the cells run in a Jupyter kernel: fall back to the working directory.
HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
if os.path.basename(HERE) != "local_mode_solve" and os.path.isdir(os.path.join(HERE, "local_mode_solve")):
    HERE = os.path.join(HERE, "local_mode_solve")  # the working directory was the repo root
OUT_DIR = os.path.join(HERE, "dfg_tuning_results")
if SAVE_FIGS:
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"outputs: {OUT_DIR}")


def save_fig(fig, name):
    """With SAVE_FIGS: OUT_DIR/<name>_step<LAMP_STEP_NM>nm.svg, transparent background."""
    if SAVE_FIGS:
        os.makedirs(OUT_DIR, exist_ok=True)  # also when SAVE_FIGS was switched on after the Paths cell ran
        path = os.path.join(OUT_DIR, f"{name}_step{LAMP_STEP_NM:g}nm.svg")
        fig.savefig(path, dpi=DPI, bbox_inches="tight", transparent=True)
        print(f"saved {path}")


#%% DFG relations
def omega_rad_s(lam_nm):
    """Angular frequency [rad/s] of a vacuum wavelength [nm], from c = lambda * omega / (2 pi)."""
    return 2 * np.pi * C_M_PER_S / (np.asarray(lam_nm, dtype=float) * 1e-9)


def lam_nm(omega):
    """Vacuum wavelength [nm] of an angular frequency [rad/s], from c = lambda * omega / (2 pi)."""
    return 2 * np.pi * C_M_PER_S / np.asarray(omega, dtype=float) * 1e9


def dfg_lami_nm(lamp, lams):
    """DFG idler wavelength [nm] from omega_i = omega_p - omega_s (inputs in nm, arrays broadcast; needs lams > lamp)."""
    return lam_nm(omega_rad_s(lamp) - omega_rad_s(lams))


def idler_range_nm(lams_range, lamp):
    """(lambda_i_min, lambda_i_max) [nm] at fixed lambda_p [nm] (array OK) as lambda_s tunes across lams_range.
    lambda_i falls monotonically as lambda_s grows, so the longest signal gives the shortest idler and vice versa."""
    return dfg_lami_nm(lamp, max(lams_range)), dfg_lami_nm(lamp, min(lams_range))


def lamp_grid_nm(lam_range, step):
    """Multiples of step inside lam_range (400-600 nm in 50 nm steps -> 400, 450, ..., 600)."""
    k = np.arange(np.ceil(min(lam_range) / step - 1e-9), np.floor(max(lam_range) / step + 1e-9) + 1)
    if k.size == 0:
        raise ValueError(f"no multiple of LAMP_STEP_NM = {step:g} nm lies inside LAMP_RANGE_NM = {lam_range} nm")
    return k * step


def range_text(lam_range):
    """(1020.0, 1100.0) -> '1020–1100 nm'."""
    return f"{min(lam_range):g}–{max(lam_range):g} nm"


#%% Idler wavelength ranges for each case
for name, case in CASES.items():  # omega_i = omega_p - omega_s > 0 for every pump and signal in range
    if min(case["lams_nm"]) <= max(LAMP_RANGE_NM):
        raise ValueError(f"{name}: DFG needs lambda_s > lambda_p, but the signal range {range_text(case['lams_nm'])}"
                         f" does not lie above the pump range {range_text(LAMP_RANGE_NM)}")

LAMP_GRID_NM = lamp_grid_nm(LAMP_RANGE_NM, LAMP_STEP_NM)                      # one vertical line per grid lambda_p
LAMP_DENSE_NM = np.linspace(min(LAMP_RANGE_NM), max(LAMP_RANGE_NM), N_DENSE)  # shaded envelope, Delta lambda_i curves

RANGES = {}  # per case: lambda_i min / max [nm] on the grid and on the dense lambda_p samples
for name, case in CASES.items():
    lo_grid, hi_grid = idler_range_nm(case["lams_nm"], LAMP_GRID_NM)
    lo_dense, hi_dense = idler_range_nm(case["lams_nm"], LAMP_DENSE_NM)
    RANGES[name] = {"lo_grid": lo_grid, "hi_grid": hi_grid, "lo_dense": lo_dense, "hi_dense": hi_dense}

    dnu_thz = (omega_rad_s(min(case["lams_nm"])) - omega_rad_s(max(case["lams_nm"]))) / (2 * np.pi) / 1e12
    print(f"\n{name}: tunable lambda_s = {range_text(case['lams_nm'])}, pump lambda_p = {range_text(LAMP_RANGE_NM)}"
          f" -> lambda_i = {lo_dense.min():.1f}–{hi_dense.max():.1f} nm overall;"
          f" Delta nu_i = Delta nu_s = {dnu_thz:.2f} THz at every lambda_p")
    print(f"  {'lambda_p [nm]':>13}  {'lambda_i min [nm]':>17}  {'lambda_i max [nm]':>17}  {'Delta lambda_i [nm]':>19}")
    for lamp, lo, hi in zip(LAMP_GRID_NM, lo_grid, hi_grid):
        print(f"  {lamp:13g}  {lo:17.2f}  {hi:17.2f}  {hi - lo:19.2f}")


#%% Plot helpers
LAMI_LABEL = r"Idler $\lambda_i$ (nm)"
DLAMI_LABEL = r"$\Delta\lambda_i$ (nm)"
GRID_TEXT = rf"lines: $\lambda_p$ every {LAMP_STEP_NM:g} nm"
SHADE_TEXT = rf"shading: any $\lambda_p$ in {range_text(LAMP_RANGE_NM)}"


def draw_ranges(ax, name, line_label=None, shade_label=None):
    """Idler range of one case: a capped vertical line at each grid lambda_p, over the shaded envelope that covers
    every lambda_p in the pump range."""
    r, color = RANGES[name], CASES[name]["color"]
    ax.fill_between(LAMP_DENSE_NM, r["lo_dense"], r["hi_dense"], color=color, alpha=SHADE_ALPHA, lw=0, label=shade_label)
    for edge in ("lo_dense", "hi_dense"):
        ax.plot(LAMP_DENSE_NM, r[edge], color=color, lw=0.8, alpha=0.5)
    ax.vlines(LAMP_GRID_NM, r["lo_grid"], r["hi_grid"], color=color, lw=LINE_W, label=line_label)
    for edge in ("lo_grid", "hi_grid"):
        ax.plot(LAMP_GRID_NM, r[edge], ls="none", marker="_", ms=CAP_SIZE, mew=LINE_W, color=color)


def draw_width(ax, name, label=None):
    """Idler tuning width Delta lambda_i of one case: continuous over the pump range, dots at the grid lambda_p."""
    r, color = RANGES[name], CASES[name]["color"]
    ax.plot(LAMP_DENSE_NM, r["hi_dense"] - r["lo_dense"], color=color, lw=2, label=label)
    ax.plot(LAMP_GRID_NM, r["hi_grid"] - r["lo_grid"], ls="none", marker="o", ms=6, color=color)


def spread(targets, gap):
    """Positions as close as possible to the sorted targets with neighbours at least gap apart: labels that would
    collide are merged into a cluster spaced by gap and centred on its targets."""
    clusters = []  # [sum of (target_i - i * gap) over the cluster's members, member count]
    for t in targets:
        clusters.append([t, 1])
        while len(clusters) > 1 and clusters[-2][0] / clusters[-2][1] + clusters[-2][1] * gap > clusters[-1][0] / clusters[-1][1]:
            (s1, n1), (s2, n2) = clusters[-2:]
            clusters[-2:] = [[s1 + s2 - n1 * n2 * gap, n1 + n2]]
    return np.concatenate([s / n + gap * np.arange(n) for s, n in clusters])


def label_right(ax, ys, texts, min_gap_pt=1.3 * LEGEND_FS, fontsize=LEGEND_FS, dx_pt=6, leader=None):
    """Direct labels just outside the right edge of the axes, at heights ys (data units), nudged apart vertically so
    neighbours are at least min_gap_pt apart, and kept within the axes height where they fit. leader: arrowprops for a
    line from each label back to its height at the axes edge (None for none). Call once the figure is complete (it uses
    the final axes height)."""
    ax.figure.draw_without_rendering()  # run the layout, so the axes height is final
    y0, y1 = ax.get_ylim()
    height_pt = ax.get_window_extent().height * 72 / ax.figure.dpi
    pt_per_data = height_pt / (y1 - y0)
    order = np.argsort(ys)
    target_pt = (np.asarray(ys, dtype=float)[order] - y0) * pt_per_data  # height above the axes bottom [pt]
    pos_pt = spread(target_pt, min_gap_pt)
    pos_pt += max(0.0, min_gap_pt / 2 - pos_pt.min())                 # lowest label not below the axes
    pos_pt -= max(0.0, pos_pt.max() - (height_pt - min_gap_pt / 2))  # highest label not above the axes
    for i, t_pt, p_pt in zip(order, target_pt, pos_pt):
        ax.annotate(texts[i], xy=(1, ys[i]), xycoords=("axes fraction", "data"), textcoords="offset points",
                    xytext=(dx_pt, p_pt - t_pt), ha="left", va="center", fontsize=fontsize,
                    annotation_clip=False, arrowprops=leader)


def draw_isosbestic_lines(ax):
    """Dashed horizontal lines at the ISOSBESTIC_PTS_NM, the y-range widened where needed so every one is inside, each
    value labelled just outside the right edge (nudged apart where lines are close, with a leader line back to its
    line). Call after the data are drawn and the figure is otherwise complete (see label_right)."""
    if not ISOSBESTIC_PTS_NM:
        return
    y0, y1 = ax.get_ylim()
    pad = 0.03 * (y1 - y0)
    ax.set_ylim(min(y0, min(ISOSBESTIC_PTS_NM) - pad), max(y1, max(ISOSBESTIC_PTS_NM) + pad))
    for y in ISOSBESTIC_PTS_NM:
        ax.axhline(y, **REF_LINE_STYLE)
    label_right(ax, ISOSBESTIC_PTS_NM, [f"{y:g}" for y in ISOSBESTIC_PTS_NM], min_gap_pt=1.2 * TICK_FS,
                fontsize=TICK_FS, dx_pt=16,
                leader=dict(arrowstyle="-", color=REF_LINE_STYLE["color"], lw=0.8, shrinkA=1, shrinkB=0))


def style_axes(ax, ylabel):
    ax.set_ylabel(ylabel, fontsize=LABEL_FS)
    ax.tick_params(labelsize=TICK_FS)
    ax.grid(True, alpha=0.3)
    if X_MINOR_STEP_NM:
        ax.grid(True, which="minor", axis="x", alpha=0.12)


def finish_x_axis(ax):
    """Bottom panel of a figure (x is shared): label, limits, and a tick at each grid lambda_p when they fit."""
    ax.set_xlabel(r"Pump $\lambda_p$ (nm)", fontsize=LABEL_FS)
    pad = 0.04 * (max(LAMP_RANGE_NM) - min(LAMP_RANGE_NM))
    ax.set_xlim(min(LAMP_RANGE_NM) - pad, max(LAMP_RANGE_NM) + pad)
    max_ticks = MAX_GRID_TICKS if float(LAMP_STEP_NM).is_integer() else min(MAX_GRID_TICKS, 15)
    if len(LAMP_GRID_NM) <= max_ticks:
        ax.set_xticks(LAMP_GRID_NM)
    if X_MINOR_STEP_NM:
        ax.xaxis.set_minor_locator(MultipleLocator(X_MINOR_STEP_NM))  # shared x: applies to every panel


#%% Idler ranges of every case on one set of axes, with one Delta lambda_i panel per case below (shared x)
fig, axes = plt.subplots(1 + len(CASES), 1, sharex=True, figsize=FIGSIZE,
                         height_ratios=[3] + [1] * len(CASES), layout="constrained")
ax, width_axes = axes[0], axes[1:]
for (name, case), ax_w in zip(CASES.items(), width_axes):
    signal_text = rf"tunable $\lambda_s$ = {range_text(case['lams_nm'])}"
    draw_ranges(ax, name, line_label=f"{name}: {signal_text}")
    draw_width(ax_w, name, label=f"{name}: {signal_text}")
    style_axes(ax_w, DLAMI_LABEL)
    ax_w.legend(loc="upper left", fontsize=LEGEND_FS)
style_axes(ax, LAMI_LABEL)
ax.set_title(f"DFG idler ranges, all cases ({GRID_TEXT}; {SHADE_TEXT})", fontsize=TITLE_FS)
finish_x_axis(width_axes[-1])
fig.align_ylabels(axes)
draw_isosbestic_lines(ax)  # after the layout-changing steps above (its labels use the final axes height)
handles, _ = ax.get_legend_handles_labels()  # one range-line handle per case, in CASES order
order = np.argsort([-RANGES[n]["hi_dense"].mean() for n in CASES])  # legend top-to-bottom = cases' order on the plot
handles = [handles[i] for i in order]
handles.append(Patch(color="0.5", alpha=2 * SHADE_ALPHA, label=rf"any $\lambda_p$ in {range_text(LAMP_RANGE_NM)}"))
if ISOSBESTIC_PTS_NM:
    handles.append(Line2D([], [], **{k: v for k, v in REF_LINE_STYLE.items() if k != "zorder"},
                          label="isosbestic points (nm, right)"))
ax.legend(handles=handles, loc="upper left", fontsize=LEGEND_FS)  # inside the axes: does not move the labels
save_fig(fig, "dfg_tuning_all_cases")
plt.show()
