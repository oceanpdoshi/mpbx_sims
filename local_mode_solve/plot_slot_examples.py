"""Example refractive-index cross-sections of the three slot-pair geometries in
geometry_gen/tfln_rib.py (RibGeometrySlot, RibGeometrySlotUndercut, RibGeometrySlotConformalClad).

    python plot_slot_examples.py            (~1 min on CPU)

Writes to slot_geometry_examples/ next to this file:
    overview.png                  n_xx maps of the three structures side by side, outlines drawn over
    slot_planar_clad.png          tfln_rib.plot_index_map check figure of each structure
    slot_undercut.png
    slot_conformal_clad.png

Parameters (µm, degrees). t_gap is the CENTER-TO-CENTER distance of the two ridges; here it is set
so the ridges' bases are 200 nm apart edge to edge: t_gap = w_base + 0.2 with
w_base = w_top + 2·etch_depth / tan(sidewall).
    1. RibGeometrySlot:              t_LN 0.4, slab 0.2 (etch 0.2), W_WG 0.4, 70°, planar SiO2 t_clad 0.4
    2. RibGeometrySlotUndercut:      t_LN 0.4 (fully etched), W_WG 0.4, 70°, t_undercut 0.05, air (t_clad 0)
    3. RibGeometrySlotConformalClad: t_LN 0.4, slab 0.2 (etch 0.2), W_WG 0.4, 70°, conformal SiO2 t_clad 0.01
The 5 nm grid keeps the 10 nm coat resolved on the sloped walls (RibDielectric warns below
dx·sinθ + dy·cosθ = t_clad) and every layer a whole number of pixels thick.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [p for p in (ROOT, HERE) if p not in sys.path]
from utils.setup_jax import setup_jax

setup_jax("cpu", verbose=False)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import geometry_gen.tfln_rib as R

OUT = os.path.join(HERE, "slot_geometry_examples")
LAM = 1.55            # µm
D = 0.005             # µm pixel pitch (x and y)
WINDOW = (3.0, 2.0)   # µm


def base_gap_to_t_gap(w_top, etch_depth, sidewall_deg, base_gap):
    """Center-to-center t_gap that leaves ``base_gap`` between the ridge bases (edge to edge)."""
    return w_top + 2.0 * etch_depth / math.tan(math.radians(sidewall_deg)) + base_gap


CASES = [
    ("slot_planar_clad", "1. RibGeometrySlot (planar SiO2 cladding)",
     R.RibGeometrySlot(t_ln=0.4, etch_depth=0.2, w_top=0.4, sidewall_deg=70.0, t_clad=0.4,
                       t_gap=base_gap_to_t_gap(0.4, 0.2, 70.0, 0.2))),
    ("slot_undercut", "2. RibGeometrySlotUndercut (air clad)",
     R.RibGeometrySlotUndercut(t_ln=0.4, w_top=0.4, sidewall_deg=70.0, t_undercut=0.05,
                               t_gap=base_gap_to_t_gap(0.4, 0.4, 70.0, 0.2))),
    ("slot_conformal_clad", "3. RibGeometrySlotConformalClad (10 nm SiO2 coat, air above)",
     R.RibGeometrySlotConformalClad(t_ln=0.4, etch_depth=0.2, w_top=0.4, sidewall_deg=70.0, t_clad=0.01,
                                    t_gap=base_gap_to_t_gap(0.4, 0.2, 70.0, 0.2))),
]


def main():
    os.makedirs(OUT, exist_ok=True)
    grid = R.make_grid(*WINDOW, dx=D)
    xe, ye = R._pixel_edges(grid)
    n_e, n_o = R.ln_indices(LAM)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), layout="constrained")
    for (stem, title, geom), ax in zip(CASES, axes):
        geom = R.align_to_grid(geom, grid, frac=0.0)                 # LN / substrate interface on a pixel center
        print(f"{stem}: {geom.describe()}")
        diel = R.RibDielectric(geom, grid)
        fname = os.path.join(OUT, f"{stem}.png")
        f = R.plot_index_map(geom, grid, lam=LAM, diel=diel, fname=fname)
        plt.close(f)
        print(f"  -> {fname}")
        n_xx = np.sqrt(diel.at(LAM)["eps"][0, 0])
        im = ax.pcolormesh(xe, ye, n_xx.T, cmap="Greys", vmin=1.0, vmax=n_o + 0.02, shading="flat")
        R.draw_outline(ax, geom, grid, lw=0.8)
        ax.set(xlim=(-1.0, 1.0), ylim=(-0.45, 0.75), aspect="equal", xlabel="x [µm]", ylabel="y [µm]")
        ax.set_title(f"{title}\nt_gap = {geom.t_gap * 1e3:.1f} nm center to center "
                     f"({geom.w_slot_base * 1e3:.0f} nm between the bases)", fontsize=9)
    fig.colorbar(im, ax=axes, shrink=0.8, label=f"$n_{{xx}}$ at λ = {LAM} µm (TE; LN n_e = {n_e:.3f})")
    fig.suptitle(f"Slot-pair geometries: X-cut MgO:LN, Kottke-smoothed index on a {D * 1e3:g} nm grid", fontsize=10)
    fname = os.path.join(OUT, "overview.png")
    fig.savefig(fname, dpi=170)
    print(f"  -> {fname}")


if __name__ == "__main__":
    main()
