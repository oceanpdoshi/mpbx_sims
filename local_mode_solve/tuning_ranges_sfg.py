"""
Sum-frequency generation (SFG) output tuning ranges: a tunable laser (omega_1) plus a fixed laser diode (omega_2)
gives the output omega_3 = omega_1 + omega_2.

With c = lambda * omega / (2 pi) (vacuum wavelengths), omega_3 = omega_1 + omega_2 is 1/lambda_3 = 1/lambda_1 + 1/lambda_2.
For each fixed-diode wavelength lambda_2, tuning lambda_1 across its range sweeps the output over
[lambda_3_min, lambda_3_max] (lambda_3 grows monotonically with lambda_1). Each case plots that output range as a
vertical line at each lambda_2 on a grid, with
  - a shaded envelope: the output range for every lambda_2 in the diode range, not only the grid points,
  - a bottom panel: the output tuning width Delta lambda_3 = lambda_3_max - lambda_3_min vs lambda_2,
  - dashed horizontal reference lines at the output wavelengths LAM3_REF_LINES_NM (values on the right-hand axis). Each
    panel keeps its own lambda_3 range, so a reference outside a case's output range does not appear in that panel.
In frequency the output tuning width is the tunable laser's own (Delta nu_3 = Delta nu_1, whatever lambda_2 is); in
wavelength it scales ~ lambda_3^2, so it widens as the diode moves to longer wavelengths.

Cases (fixed diode anywhere in 935-1200 nm): tunable laser 1000-1100 nm (1), 1240-1380 nm (2), 1480-1680 nm (3).

Run it cell by cell (#%%) in VS Code / Spyder, or top to bottom: `python sfg_tuning_ranges.py`.
Units: wavelengths in nm, angular frequencies in rad/s, frequencies in THz.
"""
#%% Imports and settings
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

SAVE_FIGS = True  # True: write each figure as .svg into OUT_DIR

LABEL_FS = 14
TICK_FS = 12
TITLE_FS = 14
LEGEND_FS = 12
FIGSIZE = (13.33, 7.5)          # default PowerPoint slide [in]: the single-case and overlay figures
FIGSIZE_STACKED = (13.33, 11)   # the stacked figure (one panel per case + the Delta lambda_3 panel)
DPI = 300

C_M_PER_S = 299_792_458.0  # speed of light [m/s]

LAM2_RANGE_NM = (800.0, 1400.0)  # the fixed laser diode can be set anywhere in this range [nm]
LAM2_STEP_NM = 20.0              # grid step [nm]: lines at the multiples of this step inside LAM2_RANGE_NM
N_DENSE = 1001                   # lambda_2 samples for the shaded envelope and the Delta lambda_3 curve
X_MINOR_STEP_NM = 10             # minor x ticks and vertical minor grid lines every this many nm; None for none
MAX_GRID_TICKS = 20             # an x tick at every grid lambda_2 while there are at most this many (15 if the step
                                 # is not a whole number of nm: labels like '1012.5' are wider); else automatic ticks
LAM3_REF_LINES_NM = (525, 548, 570, 584)  # dashed horizontal reference lines at these output wavelengths [nm]; () for none

# Tunable-laser range [nm] and plot color (Okabe-Ito, colorblind-safe) of each case
CASES = {
    "Case 1": {"lam1_nm": (1020.0, 1100.0), "color": "#0072B2"},
    "Case 2": {"lam1_nm": (1250.0, 1350.0), "color": "#009E73"},
    "Case 3": {"lam1_nm": (1480.0, 1680.0), "color": "#D55E00"},
}

# Plot styling
LINE_W = 2.5         # vertical range lines [pt]
CAP_SIZE = 10        # end caps of the range lines [pt]
SHADE_ALPHA = 0.15   # shaded envelope
REF_LINE_STYLE = dict(color="0.3", ls="--", lw=1.2, zorder=1.5)  # reference lines: above the shading, below the range lines

#%% Paths
# Outputs go next to this script, in local_mode_solve/sfg_tuning_results/ (git-ignored).
# __file__ is undefined when the cells run in a Jupyter kernel: fall back to the working directory.
HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
if os.path.basename(HERE) != "local_mode_solve" and os.path.isdir(os.path.join(HERE, "local_mode_solve")):
    HERE = os.path.join(HERE, "local_mode_solve")  # the working directory was the repo root
OUT_DIR = os.path.join(HERE, "sfg_tuning_results")
if SAVE_FIGS:
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"outputs: {OUT_DIR}")


def save_fig(fig, name):
    """With SAVE_FIGS: OUT_DIR/<name>_step<LAM2_STEP_NM>nm.svg, transparent background."""
    if SAVE_FIGS:
        os.makedirs(OUT_DIR, exist_ok=True)  # also when SAVE_FIGS was switched on after the Paths cell ran
        path = os.path.join(OUT_DIR, f"{name}_step{LAM2_STEP_NM:g}nm.svg")
        fig.savefig(path, dpi=DPI, bbox_inches="tight", transparent=True)
        print(f"saved {path}")


#%% SFG relations
def omega_rad_s(lam_nm):
    """Angular frequency [rad/s] of a vacuum wavelength [nm], from c = lambda * omega / (2 pi)."""
    return 2 * np.pi * C_M_PER_S / (np.asarray(lam_nm, dtype=float) * 1e-9)


def lam_nm(omega):
    """Vacuum wavelength [nm] of an angular frequency [rad/s], from c = lambda * omega / (2 pi)."""
    return 2 * np.pi * C_M_PER_S / np.asarray(omega, dtype=float) * 1e9


def sfg_lam3_nm(lam1, lam2):
    """SFG output wavelength [nm] from omega_3 = omega_1 + omega_2 (inputs in nm, arrays broadcast)."""
    return lam_nm(omega_rad_s(lam1) + omega_rad_s(lam2))


def output_range_nm(lam1_range, lam2):
    """(lambda_3_min, lambda_3_max) [nm] at fixed lambda_2 [nm] (array OK) as lambda_1 tunes across lam1_range.
    lambda_3 grows monotonically with lambda_1, so the output range ends come from the ends of lam1_range."""
    return sfg_lam3_nm(min(lam1_range), lam2), sfg_lam3_nm(max(lam1_range), lam2)


def lam2_grid_nm(lam_range, step):
    """Multiples of step inside lam_range (935-1200 nm in 20 nm steps -> 940, 960, ..., 1200)."""
    k = np.arange(np.ceil(min(lam_range) / step - 1e-9), np.floor(max(lam_range) / step + 1e-9) + 1)
    if k.size == 0:
        raise ValueError(f"no multiple of LAM2_STEP_NM = {step:g} nm lies inside LAM2_RANGE_NM = {lam_range} nm")
    return k * step


def range_text(lam_range):
    """(1000.0, 1100.0) -> '1000–1100 nm'."""
    return f"{min(lam_range):g}–{max(lam_range):g} nm"


#%% Output wavelength ranges for each case
LAM2_GRID_NM = lam2_grid_nm(LAM2_RANGE_NM, LAM2_STEP_NM)                # one vertical line per grid lambda_2
LAM2_DENSE_NM = np.linspace(min(LAM2_RANGE_NM), max(LAM2_RANGE_NM), N_DENSE)  # shaded envelope, Delta lambda_3 curve

RANGES = {}  # per case: lambda_3 min / max [nm] on the grid and on the dense lambda_2 samples
for name, case in CASES.items():
    lo_grid, hi_grid = output_range_nm(case["lam1_nm"], LAM2_GRID_NM)
    lo_dense, hi_dense = output_range_nm(case["lam1_nm"], LAM2_DENSE_NM)
    RANGES[name] = {"lo_grid": lo_grid, "hi_grid": hi_grid, "lo_dense": lo_dense, "hi_dense": hi_dense}

    dnu_thz = (omega_rad_s(min(case["lam1_nm"])) - omega_rad_s(max(case["lam1_nm"]))) / (2 * np.pi) / 1e12
    print(f"\n{name}: tunable lambda_1 = {range_text(case['lam1_nm'])}, fixed lambda_2 = {range_text(LAM2_RANGE_NM)}"
          f" -> lambda_3 = {lo_dense.min():.1f}–{hi_dense.max():.1f} nm overall;"
          f" Delta nu_3 = Delta nu_1 = {dnu_thz:.2f} THz at every lambda_2")
    print(f"  {'lambda_2 [nm]':>13}  {'lambda_3 min [nm]':>17}  {'lambda_3 max [nm]':>17}  {'Delta lambda_3 [nm]':>19}")
    for lam2, lo, hi in zip(LAM2_GRID_NM, lo_grid, hi_grid):
        print(f"  {lam2:13g}  {lo:17.2f}  {hi:17.2f}  {hi - lo:19.2f}")


#%% Plot helpers
LAM3_LABEL = r"Output $\lambda_3$ (nm)"
DLAM3_LABEL = r"$\Delta\lambda_3$ (nm)"
GRID_TEXT = rf"lines: $\lambda_2$ every {LAM2_STEP_NM:g} nm"
SHADE_TEXT = rf"shading: any $\lambda_2$ in {range_text(LAM2_RANGE_NM)}"


def draw_ranges(ax, name, line_label=None, shade_label=None):
    """Output range of one case: a capped vertical line at each grid lambda_2, over the shaded envelope that covers
    every lambda_2 in the diode range."""
    r, color = RANGES[name], CASES[name]["color"]
    ax.fill_between(LAM2_DENSE_NM, r["lo_dense"], r["hi_dense"], color=color, alpha=SHADE_ALPHA, lw=0, label=shade_label)
    for edge in ("lo_dense", "hi_dense"):
        ax.plot(LAM2_DENSE_NM, r[edge], color=color, lw=0.8, alpha=0.5)
    ax.vlines(LAM2_GRID_NM, r["lo_grid"], r["hi_grid"], color=color, lw=LINE_W, label=line_label)
    for edge in ("lo_grid", "hi_grid"):
        ax.plot(LAM2_GRID_NM, r[edge], ls="none", marker="_", ms=CAP_SIZE, mew=LINE_W, color=color)


def draw_width(ax, name):
    """Output tuning width Delta lambda_3 of one case: continuous over the diode range, dots at the grid lambda_2."""
    r, color = RANGES[name], CASES[name]["color"]
    ax.plot(LAM2_DENSE_NM, r["hi_dense"] - r["lo_dense"], color=color, lw=2)
    ax.plot(LAM2_GRID_NM, r["hi_grid"] - r["lo_grid"], ls="none", marker="o", ms=6, color=color)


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


def label_right(ax, ys, texts, min_gap_pt=1.3 * LEGEND_FS):
    """Direct labels just outside the right edge of the axes, at heights ys (data units), nudged apart vertically so
    neighbours are at least min_gap_pt apart. Call once the figure is complete (it uses the final axes height)."""
    ax.figure.draw_without_rendering()  # run the layout, so the axes height is final
    y0, y1 = ax.get_ylim()
    pt_per_data = ax.get_window_extent().height * 72 / ax.figure.dpi / (y1 - y0)
    order = np.argsort(ys)
    target_pt = np.asarray(ys, dtype=float)[order] * pt_per_data
    for i, pos_pt in zip(order, spread(target_pt, min_gap_pt)):
        ax.annotate(texts[i], xy=(1, ys[i]), xycoords=("axes fraction", "data"), textcoords="offset points",
                    xytext=(6, pos_pt - ys[i] * pt_per_data), ha="left", va="center", fontsize=LEGEND_FS,
                    annotation_clip=False)


def draw_ref_lines(ax):
    """Dashed horizontal lines at LAM3_REF_LINES_NM, their values as ticks on a right-hand axis (same scale as the left).
    Call after the data are drawn: the panel keeps its y-range, so references outside it are not shown."""
    if not LAM3_REF_LINES_NM:
        return
    ylim = ax.get_ylim()
    for y in LAM3_REF_LINES_NM:
        ax.axhline(y, **REF_LINE_STYLE)
    ax.set_ylim(ylim)
    ref_axis = ax.secondary_yaxis("right")
    ref_axis.set_yticks(LAM3_REF_LINES_NM)
    ref_axis.tick_params(labelsize=TICK_FS)


def style_axes(ax, ylabel):
    ax.set_ylabel(ylabel, fontsize=LABEL_FS)
    ax.tick_params(labelsize=TICK_FS)
    ax.grid(True, alpha=0.3)
    if X_MINOR_STEP_NM:
        ax.grid(True, which="minor", axis="x", alpha=0.12)


def finish_x_axis(ax):
    """Bottom panel of a figure (x is shared): label, limits, and a tick at each grid lambda_2 when they fit."""
    ax.set_xlabel(r"Fixed laser $\lambda_2$ (nm)", fontsize=LABEL_FS)
    pad = 0.04 * (max(LAM2_RANGE_NM) - min(LAM2_RANGE_NM))
    ax.set_xlim(min(LAM2_RANGE_NM) - pad, max(LAM2_RANGE_NM) + pad)
    max_ticks = MAX_GRID_TICKS if float(LAM2_STEP_NM).is_integer() else min(MAX_GRID_TICKS, 15)
    if len(LAM2_GRID_NM) <= max_ticks:
        ax.set_xticks(LAM2_GRID_NM)
    if X_MINOR_STEP_NM:
        ax.xaxis.set_minor_locator(MultipleLocator(X_MINOR_STEP_NM))  # shared x: applies to every panel


#%% 1. Each case on its own
for name, case in CASES.items():
    fig, (ax, ax_w) = plt.subplots(2, 1, sharex=True, figsize=FIGSIZE, height_ratios=[3, 1], layout="constrained")
    draw_ranges(ax, name,
                line_label=rf"$\lambda_3$ range, $\lambda_2$ every {LAM2_STEP_NM:g} nm",
                shade_label=rf"$\lambda_3$ range, any $\lambda_2$ in {range_text(LAM2_RANGE_NM)}")
    draw_ref_lines(ax)
    style_axes(ax, LAM3_LABEL)
    # ax.legend(loc="upper left", fontsize=LEGEND_FS)
    ax.set_title(rf"{name}: SFG output range, tunable laser $\lambda_1$ = {range_text(case['lam1_nm'])}"
                 rf" + fixed laser $\lambda_2$ = {range_text(LAM2_RANGE_NM)}", fontsize=TITLE_FS)
    draw_width(ax_w, name)
    style_axes(ax_w, DLAM3_LABEL)
    finish_x_axis(ax_w)
    save_fig(fig, f"sfg_tuning_{name.lower().replace(' ', '')}")
plt.show()


#%% 2. All cases together: one set of axes
fig, (ax, ax_w) = plt.subplots(2, 1, sharex=True, figsize=FIGSIZE, height_ratios=[3, 1], layout="constrained")
for name, case in CASES.items():
    draw_ranges(ax, name, line_label=rf"{name}: tunable $\lambda_1$ = {range_text(case['lam1_nm'])}")
    draw_width(ax_w, name)
draw_ref_lines(ax)
handles, _ = ax.get_legend_handles_labels()
handles = handles[::-1]  # top-to-bottom legend order matches the cases' vertical order on the plot
handles.append(Patch(color="0.5", alpha=2 * SHADE_ALPHA, label=rf"any $\lambda_2$ in {range_text(LAM2_RANGE_NM)}"))
ax.legend(handles=handles, loc="upper left", fontsize=LEGEND_FS)
style_axes(ax, LAM3_LABEL)
ax.set_title(f"SFG output ranges, all cases ({GRID_TEXT}; {SHADE_TEXT})", fontsize=TITLE_FS)
style_axes(ax_w, DLAM3_LABEL)
finish_x_axis(ax_w)
label_right(ax_w, [RANGES[n]["hi_dense"][-1] - RANGES[n]["lo_dense"][-1] for n in CASES], list(CASES))  # case names at the curve ends
save_fig(fig, "sfg_tuning_all_cases_overlay")
plt.show()


#%% 3. All cases together: one panel per case, shared x
fig, axes = plt.subplots(len(CASES) + 1, 1, sharex=True, figsize=FIGSIZE_STACKED,
                         height_ratios=[2] * len(CASES) + [1.5], layout="constrained")
for ax, (name, case) in zip(axes[:-1], CASES.items()):
    draw_ranges(ax, name, line_label=rf"{name}: tunable $\lambda_1$ = {range_text(case['lam1_nm'])}")
    draw_ref_lines(ax)
    style_axes(ax, LAM3_LABEL)
    ax.legend(loc="upper left", fontsize=LEGEND_FS)
    draw_width(axes[-1], name)
style_axes(axes[-1], DLAM3_LABEL)
finish_x_axis(axes[-1])
fig.suptitle(f"SFG output ranges, all cases ({GRID_TEXT}; {SHADE_TEXT})", fontsize=TITLE_FS)
label_right(axes[-1], [RANGES[n]["hi_dense"][-1] - RANGES[n]["lo_dense"][-1] for n in CASES], list(CASES))  # case names at the curve ends
save_fig(fig, "sfg_tuning_all_cases_stacked")
plt.show()
