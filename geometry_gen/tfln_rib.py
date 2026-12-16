r"""X-cut MgO:LN (Matsuda) rib waveguide for mpbx: geometry, materials, smoothed
dielectric, and a refractive-index plot with the geometry outline drawn over it.

Frames and conventions
----------------------
mpbx lab frame for 2-D waveguide cross-sections:
    x : horizontal, in the film plane (waveguide width)
    y : vertical, film normal (the SiO2 substrate is below the LN film)
    z : propagation direction
X-cut, Y-propagating TFLN, crystal axes in that lab frame:
    lab x = crystal Z  -> sees n_e   -> "TE"  = Ex-dominant
    lab y = crystal X  -> sees n_o   -> "TM"  = Ey-dominant
    lab z = crystal Y  -> sees n_o   (propagation)
The Tidy3D notebook (local_mode_solve.ipynb) uses x = vertical, z = horizontal,
y = propagation, so:   mpbx Ex <-> Tidy3D Ez (TE),   mpbx Ey <-> Tidy3D Ex (TM).

Units: µm everywhere; ω = 1/λ [µm⁻¹] (no 2π); n_eff = k/ω.

Rib cross-section (all heights measured from the LN/substrate interface):

             |<-- w_top -->|
              _____________          ___ y_top  = y_bot + t_ln
             /             \            |  etch_depth
    ________/               \________  _|_ y_slab = y_bot + (t_ln - etch_depth)
   |              LN slab            |  |  slab thickness = t_ln - etch_depth
   |_________________________________| _|_ y_bot  (LN / SiO2 substrate interface)
             SiO2 substrate (BOX)
   sidewall angle = interior angle at the ridge base, measured from HORIZONTAL
   (90° = vertical walls), the same convention as the Tidy3D notebook (73°).

Undercut rib (RibGeometryUndercut): a fully etched ridge whose etch continues t_undercut
into the SiO2 at the same sidewall angle, leaving the LN on a SiO2 pedestal. No cladding.

             |<-- w_top -->|
              _____________          ___ y_top = y0 + t_ln
             /     LN      \            |  t_ln (fully etched: no slab)
            /_______________\        ___|_ y0   (LN / SiO2 interface)
           /  SiO2 pedestal  \          |  t_undercut
    ______/                   \______  _|_ y_sub = y0 - t_undercut
   |         SiO2 substrate          |      (fills the window below y_sub)
   air everywhere else: beside the ridge and the pedestal, and above.

Conformal-clad rib (RibGeometryConformalClad): the SiO2 cladding coats every LN face with the
same thickness t_clad, measured perpendicular to the face, so its outer surface is the ridge
offset outward by t_clad with sharp corners. Air above.

                  |<-- w_top -->|
             _______________________          ___ y_top + t_clad = y_clad_top
            /    _______________    \         ___ y_top
           /    /               \    \            (outer top width w_clad_top
   _______/    /       LN        \    \_______ ___ y_slab + t_clad = y_clad_slab
              /                   \                = w_top + 2·t_clad·tan(θ/2))
   __________/                     \__________ ___ y_slab
  |                 LN slab                   |
  |___________________________________________| ___ y0
                 SiO2 substrate
   SiO2 between the two outlines (t_clad thick on the top, the sidewalls and the slab).

Slot pairs (RibGeometrySlot, RibGeometrySlotUndercut, RibGeometrySlotConformalClad): two copies of
the ridge of RibGeometry / RibGeometryUndercut / RibGeometryConformalClad, centered at x = ±t_gap/2
(t_gap = CENTER-TO-CENTER distance), sharing that class's slab, pedestal substrate or coat. The
low-index gap between the inner sidewalls (the slot: cladding SiO2 or air) is where a slot mode's
E field normal to those walls (Ex, TE) concentrates, since D_x = ε E_x is continuous across them.

           |<---------- t_gap ---------->|
      _____________                 _____________          ___ y_top
     /             \   slot (SiO2  /             \
    /      LN       \   or air)   /      LN       \
 __/                 \___________/                 \__     ___ y_slab
|                     LN slab                         |
|_____________________________________________________|    ___ y0

   t_gap >= w_base           separate ridges, the slot reaches the slab (or the substrate)
   w_top < t_gap < w_base    the ridge bases overlap: a V-shaped slot closing at y_slot_bottom
   t_gap <= w_top            the ridge tops overlap: one merged ridge (t_gap + w_top wide), no slot
RibGeometrySlotUndercut requires separate ridges (t_gap > w_base), and its oxide etch between the
pedestals is the inverted trapezoid the two sloped etches leave: at most a triangle (V groove), so
t_undercut <= (t_gap - w_base)/2 · tan(sidewall). The coat of RibGeometrySlotConformalClad lines the
slot; where the coats on the two inner walls meet, it fills the slot below that height.

Suspended rib (RibGeometrySuspended): RibGeometry's ridge and slab (t_slab = 0 allowed: a free-standing
ridge) with AIR above and below, no substrate and no cladding. It combines with no other option
(undercut, conformal coat, slot pair).

             |<-- w_top -->|
              _____________          ___ y_top
             /             \            |  etch_depth
    ________/      LN       \________  _|_ y_slab
   |              LN slab            |  |  t_slab = t_ln - etch_depth (0: no slab)
   |_________________________________| _|_ y0 (LN / air)
   air everywhere else: above, beside and below.

``make_geometry(**params)`` picks the class from the parameters: t_undercut > 0 gives a
RibGeometryUndercut, a missing / 0 t_undercut a RibGeometry (the sweep CSVs use this toggle);
a true ``conformal_clad`` gives a RibGeometryConformalClad; a t_gap > 0 gives the slot version
of any of them; a true ``suspended`` gives a RibGeometrySuspended.
"""
from __future__ import annotations

import dataclasses
import math
import matplotlib.pyplot as plt
import warnings

import jax.numpy as jnp
import numpy as np

from mpbjax import grid_2d, shapes as Shp
from mpbjax.bend import slab_neff
from mpbjax.helmholtz import sliceinv_3x3
from mpbjax.materials import MgO_LiNbO3_matsuda, SiO2, Vacuum, eps_dispersion, mat_vals, rotate
from mpbjax.smoothing_plan import apply_plan, smoothing_plan

# --------------------------------------------------------------------------------------
# Materials
# --------------------------------------------------------------------------------------
# mpbx's rotate(mat, R) gives eps_lab = R^T · eps_crystal · R, so lab axis i is the
# crystal direction R[:, i]. This R puts crystal Z on lab x, crystal X on lab y
# (film normal) and crystal Y on lab z (propagation): a true X-cut, Y-propagating film.
R_XCUT = np.array([[0.0, 1.0, 0.0],
                   [0.0, 0.0, 1.0],
                   [1.0, 0.0, 0.0]])
# The mpbx example (inverse_design_waveguide_dispersion.py) and tutorial_LN_waveguide_modes.py
# use this Ry instead. It gives the SAME permittivity tensor (diag(n_e², n_o², n_o²) in
# the lab frame) because n_X = n_Y = n_o, but it puts crystal Y on the film normal and
# crystal X along propagation. That only matters for chi(2)/electro-optic tensors.
R_Y_MPBX_EXAMPLE = np.array([[0.0, 0.0, 1.0],
                             [0.0, 1.0, 0.0],
                             [-1.0, 0.0, 0.0]])

LN_XCUT = rotate(MgO_LiNbO3_matsuda, R_XCUT, name="MgO_LiNbO3_matsuda_xcut")
MATS = [LN_XCUT, SiO2, Vacuum]          # material columns used by every geometry below
I_LN, I_SIO2, I_AIR = 0, 1, 2
LAM_RANGE = (0.4, 2.0)                  # Matsuda 2015 Sellmeier validity (MgO_LiNbO3_matsuda.lam_range)
# Default temperature [°C] of every geometry (RibGeometry.temp_c): the reference temperature of
# both models (MgO_LiNbO3_matsuda.default_T = SiO2.default_T = 20), so the default solves are
# the ones of before. A geometry's temp_c is passed to every material evaluation (all of MATS).
T_DEFAULT_C = 20.0


def ln_indices(lam, temp_c=T_DEFAULT_C):
    """(n_e, n_o) of the Matsuda MgO:LN model at wavelength ``lam`` [µm] and ``temp_c`` [°C]."""
    eps = np.asarray(eps_dispersion(LN_XCUT, 1.0 / lam, temp_c)[0])
    return float(np.sqrt(eps[0, 0])), float(np.sqrt(eps[1, 1]))


def sio2_index(lam, temp_c=T_DEFAULT_C):
    """n of the Malitson SiO2 model at ``lam`` [µm] and ``temp_c`` [°C]."""
    return float(np.sqrt(np.asarray(eps_dispersion(SiO2, 1.0 / lam, temp_c)[0])[0, 0]))


def layered_slab_neff(n_layers, t_layers, n_below, n_above, omega, pol="TE", n_scan=4000):
    """Fundamental-mode n_eff of a planar MULTILAYER slab: isotropic layers ``n_layers[i]``,
    ``t_layers[i]`` µm thick, listed bottom to top, between the half-spaces ``n_below`` and
    ``n_above``, at ω = 1/λ [µm⁻¹]. pol "TE" (E in the layer plane: E and E' continuous) or
    "TM" (H in the plane: H and H'/n² continuous); for the x-cut film use n_e (TE) and n_o (TM),
    as ``cutoff_index`` does with mpbjax.bend.slab_neff (which it equals for a single layer).

    The transfer-matrix residual (bottom half-space decaying in, top one decaying out) is a
    continuous function of n_eff whose zeros are the guided modes; the highest sign change on
    an ``n_scan``-point scan of (max(n_below, n_above), max(n_layers)) is the fundamental mode,
    bisected to machine precision. Returns max(n_below, n_above) when nothing is guided, as
    slab_neff does. Evanescent layers are propagated with the transfer matrix divided by
    cosh(g·t) > 0 (signs unchanged), so a thick layer cannot overflow.

    Limitation: two guided modes closer in n_eff than one scan step cancel their sign changes
    and are missed. That needs near-degenerate supermodes of separated high-index layers or
    a layer many wavelengths thick; for the TFLN slab + coat stacks of ``cutoff_index`` the
    fundamental mode is well separated. Raise ``n_scan`` for other stacks."""
    n_layers = [float(n) for n in n_layers]
    t_layers = [float(t) for t in t_layers]
    if len(n_layers) != len(t_layers) or not n_layers:
        raise ValueError(f"need one thickness per layer, got {len(n_layers)} indices and {len(t_layers)} thicknesses")
    if not all(math.isfinite(t) and t >= 0 for t in t_layers):
        raise ValueError(f"layer thicknesses must be finite and >= 0, got {t_layers}")
    if not all(math.isfinite(n) and n > 0 for n in n_layers + [float(n_below), float(n_above)]):
        raise ValueError(f"indices must be finite and > 0, got {n_layers}, {n_below}, {n_above}")
    if not (math.isfinite(omega) and omega > 0):
        raise ValueError(f"omega must be finite and > 0, got {omega}")
    if pol not in ("TE", "TM"):
        raise ValueError(f"pol must be 'TE' or 'TM', got {pol!r}")
    if int(n_scan) < 2:
        raise ValueError(f"n_scan must be >= 2, got {n_scan}")
    k0 = 2.0 * math.pi * float(omega)
    n_lo, n_hi = max(n_below, n_above), max(n_layers)
    if n_hi <= n_lo:
        return float(n_lo)

    def weight(n):                          # the continuous quantity is psi' / weight
        return 1.0 if pol == "TE" else n * n

    def residual(neff):
        psi, phi = 1.0, k0 * math.sqrt(max(neff ** 2 - n_below ** 2, 0.0)) / weight(n_below)
        for n, t in zip(n_layers, t_layers):
            q2, p = k0 ** 2 * (n * n - neff * neff), weight(n)
            if q2 > 0:                      # oscillating in this layer
                q = math.sqrt(q2)
                c, s = math.cos(q * t), math.sin(q * t)
                psi, phi = c * psi + p / q * s * phi, -q / p * s * psi + c * phi
            elif q2 < 0:                    # evanescent: the cosh-matrix / cosh(g·t), no overflow
                g = math.sqrt(-q2)
                th = math.tanh(g * t)
                psi, phi = psi + p / g * th * phi, g / p * th * psi + phi
            else:
                psi = psi + p * t * phi
            scale = max(abs(psi), abs(phi))     # positive rescaling: the residual's sign is unchanged
            if scale > 0:
                psi, phi = psi / scale, phi / scale
        return phi + k0 * math.sqrt(max(neff ** 2 - n_above ** 2, 0.0)) / weight(n_above) * psi

    span = n_hi - n_lo
    scan = n_hi - span * np.linspace(1e-12, 1.0 - 1e-12, int(n_scan))     # high -> low
    f = np.array([residual(n) for n in scan])
    flips = np.flatnonzero(np.sign(f[:-1]) * np.sign(f[1:]) < 0)
    if flips.size == 0:
        return float(n_lo)
    i = int(flips[0])                       # highest-n_eff root: the fundamental mode
    a, b, fa = scan[i + 1], scan[i], f[i + 1]
    for _ in range(200):
        m = 0.5 * (a + b)
        if m in (a, b):
            break
        fm = residual(m)
        if np.sign(fm) == np.sign(fa):
            a, fa = m, fm
        else:
            b = m
    return float(0.5 * (a + b))


def check_material_frame(lam=1.55, verbose=True):
    """Check that lab x sees n_e and lab y, z see n_o, and that the mpbx-example Ry
    rotation gives the same permittivity tensor. Returns the lab-frame index diagonal."""
    eps = np.asarray(eps_dispersion(LN_XCUT, 1.0 / lam)[0])
    eps_ry = np.asarray(eps_dispersion(rotate(MgO_LiNbO3_matsuda, R_Y_MPBX_EXAMPLE), 1.0 / lam)[0])
    n_diag = np.sqrt(np.diag(eps))
    assert np.allclose(eps, np.diag(np.diag(eps))), "lab-frame LN tensor should be diagonal"
    assert n_diag[0] < n_diag[1] and np.isclose(n_diag[1], n_diag[2]), "expected (n_e, n_o, n_o)"
    assert np.allclose(eps, eps_ry, atol=1e-14), "R_XCUT and the mpbx-example Ry should agree"
    if verbose:
        print(f"[material] λ={lam:.3f} µm  lab-frame n = (x: {n_diag[0]:.6f}, y: {n_diag[1]:.6f}, "
              f"z: {n_diag[2]:.6f}) = (n_e, n_o, n_o);  n_SiO2 = {sio2_index(lam):.6f}")
    return n_diag


# --------------------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class RibGeometry:
    """X-cut TFLN rib (trapezoid ridge on an optional LN slab) on a SiO2 substrate.

    t_ln         : total LN film thickness [µm]
    etch_depth   : ridge height = etch depth [µm]. etch_depth == t_ln is a fully etched
                   ridge (no slab); 0 < etch_depth < t_ln leaves a slab of thickness
                   t_ln - etch_depth; etch_depth == 0 is an unetched film.
    w_top        : ridge top width [µm]
    sidewall_deg : sidewall angle at the ridge base, from HORIZONTAL [deg] (90 = vertical)
    t_clad       : SiO2 top cladding. 0 -> no cladding (air); 0 < t_clad < inf -> planar
                   SiO2 that fills the etched trenches with its flat top surface t_clad
                   above the ridge top; inf -> SiO2 everywhere above (fully clad, as in
                   the Tidy3D notebook).
    y_bot        : y of the LN/substrate interface [µm]. None centers the LN film on y = 0.
    temp_c       : temperature [°C] of every material (LN, SiO2) in the solve and the cutoff
                   indices; default T_DEFAULT_C = 20 (the models' reference temperature).
    """
    t_ln: float = 0.400
    etch_depth: float = 0.400
    w_top: float = 1.800
    sidewall_deg: float = 73.0
    t_clad: float = math.inf
    y_bot: float | None = None
    temp_c: float = T_DEFAULT_C

    def __post_init__(self):
        if not self.t_ln > 0:
            raise ValueError(f"t_ln must be > 0, got {self.t_ln}")
        if not 0 <= self.etch_depth <= self.t_ln:
            raise ValueError(f"etch_depth must be in [0, t_ln={self.t_ln}], got {self.etch_depth}")
        if not 0 < self.sidewall_deg <= 90:
            raise ValueError(f"sidewall_deg must be in (0, 90], got {self.sidewall_deg}")
        if self.etch_depth > 0 and not self.w_top > 0:
            raise ValueError(f"w_top must be > 0, got {self.w_top}")
        if not self.t_clad >= 0:
            raise ValueError(f"t_clad must be >= 0 (0 = air, inf = fully clad), got {self.t_clad}")
        if not (math.isfinite(self.temp_c) and self.temp_c > -273.15):
            raise ValueError(f"temp_c must be a finite temperature in °C (> -273.15), got {self.temp_c}")

    # ---- derived heights / widths ---------------------------------------------------
    @property
    def t_slab(self):
        """Remaining LN slab thickness after the etch [µm]."""
        return self.t_ln - self.etch_depth

    @property
    def w_base(self):
        """Ridge width at its base (slab top / substrate) [µm]."""
        if self.sidewall_deg >= 90:
            return self.w_top
        return self.w_top + 2.0 * self.etch_depth / math.tan(math.radians(self.sidewall_deg))

    @property
    def y0(self):
        """LN / substrate interface height [µm]."""
        return -0.5 * self.t_ln if self.y_bot is None else float(self.y_bot)

    @property
    def y_slab(self):
        """Top of the slab = base of the ridge [µm]."""
        return self.y0 + self.t_slab

    @property
    def y_top(self):
        """Top of the ridge [µm]."""
        return self.y0 + self.t_ln

    @property
    def y_clad_top(self):
        """Top surface of the SiO2 cladding [µm] (inf if fully clad, y0 if no cladding)."""
        if math.isinf(self.t_clad):
            return math.inf
        return self.y_top + self.t_clad if self.t_clad > 0 else self.y0

    @property
    def fully_clad(self):
        return math.isinf(self.t_clad)

    @property
    def y_sub(self):
        """Top of the full-width SiO2 substrate [µm]: the film sits on it (= y0). Lower for an
        undercut rib (RibGeometryUndercut), whose SiO2 pedestal sits on it."""
        return self.y0

    @property
    def w_footprint(self):
        """Widest part of the etched structure [µm]: the ridge (an undercut rib: its pedestal base)."""
        return max(self.w_base, self.w_top)

    def replace(self, **kw):
        """Copy with some parameters changed, e.g. ``geom.replace(w_top=1.6)``."""
        return dataclasses.replace(self, **kw)

    def as_dict(self):
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}

    def _clad_text(self):
        """The cladding part of ``describe()``."""
        return ("SiO2 everywhere above (fully clad)" if self.fully_clad else
                "none (air)" if self.t_clad == 0 else
                f"planar SiO2, top surface {self.t_clad:.3f} µm above the ridge top")

    def describe(self):
        return (f"LN film t_ln = {self.t_ln:.3f} µm, etch depth = {self.etch_depth:.3f} µm "
                f"(slab {self.t_slab:.3f} µm), w_top = {self.w_top:.3f} µm, "
                f"w_base = {self.w_base:.3f} µm, sidewall = {self.sidewall_deg:.1f}° from horizontal; "
                f"cladding: {self._clad_text()}; LN/SiO2 interface at y = {self.y0:+.3f} µm"
                + self._temp_text())

    def _temp_text(self):
        """The temperature part of ``describe()``."""
        return f"; materials at {self.temp_c:g} °C"

    # ---- mpbx shapes ----------------------------------------------------------------
    def shapes(self, far=200.0):
        """(shapes, minds) for ``kottke.smooth_eps`` / ``smoothing_plan``.

        mpbx resolves overlaps FIRST-shape-wins (the opposite of Tidy3D), so the LN ridge
        and slab come before the SiO2 box. The SiO2 substrate and the cladding are one
        box spanning y in [y0 - far/2, y_clad_top]. ``minds`` has one entry per shape plus
        the background (last), each an index into ``MATS``. ``far`` [µm] only needs to
        exceed the simulation window.
        """
        shapes, minds = [], []
        if self.etch_depth > 0:          # a zero-height Trapezoid raises in mpbx: omit it
            shapes.append(Shp.Trapezoid([0.0, self.y_slab], self.w_base, self.etch_depth,
                                        math.radians(self.sidewall_deg)))
            minds.append(I_LN)
        if self.t_slab > 0:
            shapes.append(Shp.Cuboid.make([0.0, self.y0 + 0.5 * self.t_slab], [far, self.t_slab]))
            minds.append(I_LN)
        if self.fully_clad:
            minds.append(I_SIO2)         # background SiO2 = substrate + cladding
        else:
            y_lo = self.y0 - 0.5 * far
            y_hi = self.y_clad_top
            shapes.append(Shp.Cuboid.make([0.0, 0.5 * (y_lo + y_hi)], [far, y_hi - y_lo]))
            minds.append(I_SIO2)
            minds.append(I_AIR)          # background = air above the oxide
        return tuple(shapes), tuple(minds)

    # ---- analytic masks / outline (for diagnostics and plots) -----------------------
    def ln_mask(self, X, Y):
        """Boolean mask of points (X, Y) inside the LN (ridge or slab); half-open in y so a
        point exactly on an interface is assigned to one side only."""
        X, Y = np.asarray(X), np.asarray(Y)
        in_slab = (self.t_slab > 0) & (Y >= self.y0) & (Y < self.y_slab)
        frac = np.clip((Y - self.y_slab) / max(self.etch_depth, 1e-30), 0.0, 1.0)
        half_w = 0.5 * (self.w_base + (self.w_top - self.w_base) * frac)
        in_ridge = (self.etch_depth > 0) & (Y >= self.y_slab) & (Y < self.y_top) & (np.abs(X) <= half_w)
        return in_slab | in_ridge

    def ln_fill(self, grid, ss=4):
        """(Nx, Ny) LN area fraction of every pixel (ss x ss sub-samples per pixel)."""
        xs, ys = grid_coords(grid)
        dx, dy = grid.Lx / grid.Nx, grid.Ly / grid.Ny
        off = (np.arange(ss) + 0.5) / ss - 0.5
        fill = np.zeros((len(xs), len(ys)))
        for ox in off:
            for oy in off:
                X, Y = np.meshgrid(xs + ox * dx, ys + oy * dy, indexing="ij")
                fill += self.ln_mask(X, Y)
        return fill / ss ** 2

    def outline(self, x_extent):
        """Polylines [(x, y), ...] tracing the material boundaries inside ``x_extent``."""
        xa, xb = x_extent
        lines = self._film_outline(xa, xb)
        if not self.fully_clad and self.t_clad > 0:
            lines.append((np.array([xa, xb]), np.array([self.y_clad_top] * 2)))
        return lines

    def _film_outline(self, xa, xb, substrate_line=True):
        """The LN part of ``outline``: ridge, slab top and (``substrate_line``) the LN /
        substrate plane across the window."""
        lines = []
        if self.etch_depth > 0:          # ridge (trapezoid; closed when fully etched)
            xs = [-self.w_base / 2, -self.w_top / 2, self.w_top / 2, self.w_base / 2]
            ys = [self.y_slab, self.y_top, self.y_top, self.y_slab]
            if self.t_slab == 0:
                xs.append(xs[0]), ys.append(ys[0])
            lines.append((np.array(xs), np.array(ys)))
        if self.t_slab > 0:              # slab top on both sides of the ridge
            xl = -self.w_base / 2 if self.etch_depth > 0 else xb
            xr = self.w_base / 2 if self.etch_depth > 0 else xa
            lines.append((np.array([xa, xl]), np.array([self.y_slab] * 2)))
            lines.append((np.array([xr, xb]), np.array([self.y_slab] * 2)))
        if substrate_line:
            lines.append((np.array([xa, xb]), np.array([self.y0] * 2)))    # LN / substrate
        return lines

    def cutoff_index(self, lam):
        """Guidance cutoff n_eff at ``lam``: a ridge mode is guided if n_eff is above the
        cladding/substrate indices AND, for a partial etch, above the slab-mode indices.
        (An unetched film has no ridge, so only the cladding/substrate cutoff applies.)"""
        n_sub = sio2_index(lam, self.temp_c)
        n_top = n_sub if (self.fully_clad or self.t_clad > 0) else 1.0
        n_cut = max(n_sub, n_top)
        if self.t_slab > 0 and self.etch_depth > 0:
            n_e, n_o = ln_indices(lam, self.temp_c)
            om = 1.0 / lam
            n_cut = max(n_cut,
                        float(slab_neff(n_e, n_sub, n_top, self.t_slab, om, pol="TE")),
                        float(slab_neff(n_o, n_sub, n_top, self.t_slab, om, pol="TM")))
        return n_cut


@dataclasses.dataclass(frozen=True)
class RibGeometryUndercut(RibGeometry):
    """Fully etched X-cut TFLN ridge on a SiO2 PEDESTAL, no cladding (module docstring sketch).

    The etch goes ``t_undercut`` into the SiO2 below the LN at the same sidewall angle, so the
    ridge sidewalls continue straight into the oxide: the pedestal is ``w_base`` wide under the
    LN and ``w_pedestal`` wide on the substrate. Below the pedestal (y < y_sub) SiO2 fills the
    window; everything that is neither LN nor SiO2 is air.

    Parameters: those of RibGeometry, plus
    t_undercut : depth of the oxide etch below the LN [µm], >= 0. 0 is the same structure as
                 RibGeometry(t_clad=0) with a full etch (``make_geometry`` returns that for 0).
    and two constraints (a slab or a cladding would make the undercut meaningless):
    etch_depth : must equal t_ln (fully etched). None (the default) -> t_ln.
    t_clad     : must be 0 (air), the default.

    The guidance cutoff (``cutoff_index``) is n_SiO2, as for any air-clad ridge on SiO2: the
    substrate is still semi-infinite below the pedestal.
    """
    etch_depth: float | None = None
    t_clad: float = 0.0
    t_undercut: float = 1.0

    def __post_init__(self):
        # snap etch_depth to t_ln (None, or float noise): a 1e-17 µm "slab" would be a real layer
        if self.etch_depth is None or abs(self.etch_depth - self.t_ln) <= 1e-9:
            object.__setattr__(self, "etch_depth", self.t_ln)
        super().__post_init__()
        if self.etch_depth != self.t_ln:
            raise ValueError(f"RibGeometryUndercut needs a fully etched ridge: etch_depth = t_ln = {self.t_ln} "
                             f"(got etch_depth = {self.etch_depth}); a slab would cover the oxide")
        if self.t_clad != 0:
            raise ValueError(f"RibGeometryUndercut has no top cladding: t_clad must be 0 (air), got {self.t_clad}")
        if not (math.isfinite(self.t_undercut) and self.t_undercut >= 0):
            raise ValueError(f"t_undercut must be finite and >= 0, got {self.t_undercut}")

    # ---- derived heights / widths ---------------------------------------------------
    @property
    def y_sub(self):
        """Top of the full-width SiO2 substrate = base of the pedestal [µm]."""
        return self.y0 - self.t_undercut

    @property
    def w_pedestal(self):
        """Width of the SiO2 pedestal at its base, on the substrate [µm] (its top is w_base)."""
        if self.sidewall_deg >= 90:
            return self.w_base
        return self.w_base + 2.0 * self.t_undercut / math.tan(math.radians(self.sidewall_deg))

    @property
    def w_footprint(self):
        return max(self.w_pedestal, self.w_top)

    def replace(self, **kw):
        """Copy with some parameters changed; the ridge stays fully etched (etch_depth follows t_ln)."""
        if "t_ln" in kw and "etch_depth" not in kw:
            kw["etch_depth"] = None
        return dataclasses.replace(self, **kw)

    def describe(self):
        return (f"UNDERCUT rib: LN film t_ln = {self.t_ln:.3f} µm, fully etched, w_top = {self.w_top:.3f} µm, "
                f"w_base = {self.w_base:.3f} µm, sidewall = {self.sidewall_deg:.1f}° from horizontal; "
                f"SiO2 etched t_undercut = {self.t_undercut:.3f} µm below the LN at the same angle "
                f"(pedestal {self.w_base:.3f} -> {self.w_pedestal:.3f} µm wide); cladding: none (air); "
                f"LN/SiO2 interface at y = {self.y0:+.3f} µm, substrate top at y = {self.y_sub:+.3f} µm"
                + self._temp_text())

    # ---- mpbx shapes ----------------------------------------------------------------
    def shapes(self, far=200.0):
        """(shapes, minds) as in RibGeometry.shapes: LN ridge, SiO2 pedestal, SiO2 substrate box
        (y in [y_sub - far/2, y_sub]), air background. First-shape-wins, so the LN owns the
        edge it shares with the pedestal top. mpbx polygons are convex, hence pedestal and
        substrate are two shapes; where both meet air (the pedestal's base corners) the pixel
        is a 3-shape "multi" pixel, like the LN / SiO2 / air corners at the ridge base."""
        th = math.radians(self.sidewall_deg)
        shapes = [Shp.Trapezoid([0.0, self.y0], self.w_base, self.t_ln, th)]
        minds = [I_LN]
        if self.t_undercut > 0:          # a zero-height Trapezoid raises in mpbx: omit it
            shapes.append(Shp.Trapezoid([0.0, self.y_sub], self.w_pedestal, self.t_undercut, th))
            minds.append(I_SIO2)
        y_lo = self.y_sub - 0.5 * far
        shapes.append(Shp.Cuboid.make([0.0, 0.5 * (y_lo + self.y_sub)], [far, self.y_sub - y_lo]))
        minds += [I_SIO2, I_AIR]         # substrate, then the background = air
        return tuple(shapes), tuple(minds)

    # ---- outline (ln_mask / ln_fill / cutoff_index are RibGeometry's: same LN, n_cut = n_SiO2)
    def outline(self, x_extent):
        """Polylines [(x, y), ...] of the material boundaries inside ``x_extent``."""
        xa, xb = x_extent
        hb, hp = 0.5 * self.w_base, 0.5 * self.w_pedestal
        lines = [(np.array([-hb, -0.5 * self.w_top, 0.5 * self.w_top, hb, -hb]),     # LN ridge, closed:
                  np.array([self.y0, self.y_top, self.y_top, self.y0, self.y0]))]     # its base is LN/SiO2
        if self.t_undercut > 0:          # pedestal sidewalls, clipped to the window
            for s, edge in ((-1.0, -xa), (1.0, xb)):
                h = min(hp, edge)
                if h > hb:
                    y_end = self.y0 - (h - hb) / (hp - hb) * self.t_undercut
                    lines.append((np.array([s * hb, s * h]), np.array([self.y0, y_end])))
        if xa < -hp:                     # substrate top / air, beside the pedestal
            lines.append((np.array([xa, -hp]), np.array([self.y_sub] * 2)))
        if hp < xb:
            lines.append((np.array([hp, xb]), np.array([self.y_sub] * 2)))
        return lines


@dataclasses.dataclass(frozen=True)
class RibGeometryConformalClad(RibGeometry):
    """X-cut TFLN rib with a CONFORMAL SiO2 cladding (module docstring sketch), air above.

    The SiO2 coats every LN face with the same thickness t_clad, measured perpendicular to the
    face: on the ridge top, on both sidewalls and on the slab beside the ridge (for a fully
    etched ridge, on the SiO2 substrate, with which it merges). Its outer surface is the ridge
    offset outward by t_clad with sharp (mitered) corners: a trapezoid with the ridge's height
    (etch_depth) and sidewall angle θ, t_clad higher and 2·t_clad·tan(θ/2) wider than the LN
    ridge (so t_clad/sin θ beside each LN sidewall at any height), standing on the flat
    cladding surface y_clad_slab = y_slab + t_clad.

    Parameters: those of RibGeometry (w_top is still the LN ridge's top width), plus
    t_clad         : conformal SiO2 thickness [µm], default 0.2. 0 (no cladding, air) and inf
                     (SiO2 everywhere above) give the same structure as RibGeometry with that
                     t_clad; so does an unetched film (etch_depth = 0), whose conformal coat is
                     a planar layer t_clad thick. ``has_shell`` is False in those cases.
    conformal_clad : always True. It is the tag ``as_dict()`` stores so that ``make_geometry``
                     (and a saved ModeSweep's ``geometry``) rebuilds this class, not RibGeometry.

    ``cutoff_index`` uses the 4-layer slab beside the ridge (SiO2 substrate | LN slab | t_clad
    SiO2 | air), which the thin coat makes differ from RibGeometry's SiO2-clad slab.
    """
    t_clad: float = 0.200
    conformal_clad: bool = True

    def __post_init__(self):
        super().__post_init__()
        if not _flag_set(self.conformal_clad):
            raise ValueError(f"RibGeometryConformalClad needs conformal_clad = True, got {self.conformal_clad!r} "
                             "(use RibGeometry for a planar cladding)")
        object.__setattr__(self, "conformal_clad", True)    # a plain bool (JSON), whatever truthy value came in

    # ---- derived heights / widths ---------------------------------------------------
    @property
    def has_shell(self):
        """True when the conformal coat differs from a planar cladding: a ridge (etch_depth > 0)
        and 0 < t_clad < inf. Otherwise every method falls back to RibGeometry's."""
        return self.etch_depth > 0 and 0 < self.t_clad < math.inf

    @property
    def _corner_offset(self):
        """Extra half-width of the outer trapezoid over the LN ridge: t_clad·tan(θ/2) [µm]."""
        return self.t_clad * math.tan(0.5 * math.radians(self.sidewall_deg))

    @property
    def w_clad_top(self):
        """Width of the cladding's flat top surface (at y_clad_top) [µm]."""
        return self.w_top + 2.0 * self._corner_offset

    @property
    def w_clad_base(self):
        """Width of the cladding's outer trapezoid at its base, the concave corners on the
        cladding surface beside the ridge (at y_clad_slab) [µm]."""
        return self.w_base + 2.0 * self._corner_offset

    @property
    def y_clad_slab(self):
        """Top surface of the cladding beside the ridge [µm] (inf if fully clad; y_slab if none)."""
        return self.y_slab + self.t_clad

    @property
    def w_footprint(self):
        return max(self.w_clad_base, self.w_clad_top) if self.has_shell else super().w_footprint

    def shell_half_width(self, y):
        """Half-width of the cladding's outer (SiO2 / air) surface at height ``y`` [µm], for
        y_clad_slab <= y <= y_clad_top: the LN sidewall's half-width there plus t_clad / sin θ."""
        th = math.radians(self.sidewall_deg)
        return 0.5 * self.w_clad_base - (y - self.y_clad_slab) * math.cos(th) / math.sin(th)

    def _clad_text(self):
        if not self.has_shell:
            return super()._clad_text()
        return (f"conformal SiO2, {self.t_clad:.3f} µm thick on every LN face (top surface at "
                f"y = {self.y_clad_top:+.3f} µm, {self.w_clad_top:.3f} µm wide; {self.y_clad_slab:+.3f} µm "
                f"beside the ridge), air above")

    # ---- mpbx shapes ----------------------------------------------------------------
    def shapes(self, far=200.0):
        """(shapes, minds) for ``smoothing_plan``: LN ridge, LN slab, then the AIR above the
        coat as three convex pieces; the background is SiO2 (substrate + coat).

        mpbx polygons are convex, and neither the SiO2 (substrate + coat) nor the air above it
        is, so one of them has to be split. A seam between two pieces of one material is exact
        (Kottke of two equal ε), but a pixel whose corners touch three SHAPES gets a plain
        corner average ("multi" pixel). Splitting the air keeps every seam away from the LN: the
        pieces beside the coat's sloped walls (from y_clad_slab up to y_clad_top) share only the
        line y = y_clad_top beside the coat (an air / air seam) with the piece above, which
        reaches the SiO2 only at the coat's outer top corners. The multi pixels are then the
        ridge-base corners (as in RibGeometry) and one pixel at or right next to each of those
        two coat corners.
        Splitting the SiO2 instead (along the corner bisectors, or at y_clad_slab) puts a
        SiO2 / SiO2 seam against the LN sidewall. That costs extra multi pixels on the
        high-field sidewall, a ~4x less regular n_eff(dy) (worse Richardson extrapolation) and,
        for 90° walls, an x-mirror asymmetry set by round-off."""
        if not self.has_shell:
            return super().shapes(far)
        hcb, hct = 0.5 * self.w_clad_base, 0.5 * self.w_clad_top
        yc, yt = self.y_clad_slab, self.y_clad_top
        xf, y_hi = max(0.5 * far, hcb + 1.0), yt + 0.5 * far   # (xf > hcb: else the air quads fold over)
        shapes = [Shp.Trapezoid([0.0, self.y_slab], self.w_base, self.etch_depth, math.radians(self.sidewall_deg))]
        minds = [I_LN]
        if self.t_slab > 0:
            shapes.append(Shp.Cuboid.make([0.0, self.y0 + 0.5 * self.t_slab], [far, self.t_slab]))
            minds.append(I_LN)
        for s in (-1.0, 1.0):            # air beside the coat's sloped walls, y_clad_slab .. y_clad_top
            shapes.append(Shp.Polygon.make(np.array([[s * hcb, s * xf, s * xf, s * hct],
                                                     [yc, yc, yt, yt]])))
        shapes.append(Shp.Cuboid.make([0.0, 0.5 * (yt + y_hi)], [far, y_hi - yt]))   # air above the coat
        minds += [I_AIR, I_AIR, I_AIR, I_SIO2]       # the background = SiO2 (substrate + coat)
        return tuple(shapes), tuple(minds)

    # ---- outline / guidance cutoff (ln_mask / ln_fill are RibGeometry's: the LN is the same)
    def outline(self, x_extent):
        """Polylines [(x, y), ...] of the material boundaries inside ``x_extent`` (like the
        ridge, the coat's outline overhangs a window narrower than the coat). A fully etched
        ridge's base plane y0 is drawn only under the ridge: beside it, coat and substrate are
        both SiO2."""
        if not self.has_shell:
            return super().outline(x_extent)
        xa, xb = x_extent
        hcb, hct = 0.5 * self.w_clad_base, 0.5 * self.w_clad_top
        yc, yt = self.y_clad_slab, self.y_clad_top
        x, y = [-hcb, -hct, hct, hcb], [yc, yt, yt, yc]          # cladding / air surface
        if xa < -hcb:
            x, y = [xa] + x, [yc] + y
        if hcb < xb:
            x, y = x + [xb], y + [yc]
        return self._film_outline(xa, xb, substrate_line=self.t_slab > 0) + [(np.array(x), np.array(y))]

    def cutoff_index(self, lam):
        """Guidance cutoff n_eff at ``lam``: as RibGeometry.cutoff_index, but for a partial
        etch the slab modes beside the ridge are those of the 4-layer stack SiO2 substrate |
        LN slab | t_clad of SiO2 | air (``layered_slab_neff``), not of an SiO2-clad slab: a
        thin coat leaves them well below that bound. Fully etched (the coat on the substrate
        is just SiO2) or no shell: RibGeometry's cutoff."""
        if not (self.has_shell and self.t_slab > 0):
            return super().cutoff_index(lam)
        n_sub = sio2_index(lam, self.temp_c)
        n_e, n_o = ln_indices(lam, self.temp_c)
        om = 1.0 / lam
        stack = dict(t_layers=[self.t_slab, self.t_clad], n_below=n_sub, n_above=1.0, omega=om)
        return max(n_sub,
                   layered_slab_neff([n_e, n_sub], pol="TE", **stack),
                   layered_slab_neff([n_o, n_sub], pol="TM", **stack))


@dataclasses.dataclass(frozen=True)
class RibGeometrySuspended(RibGeometry):
    """X-cut TFLN rib SUSPENDED in air (module docstring sketch): RibGeometry's ridge and slab with
    air above, beside and below them, no SiO2 substrate and no cladding.

    Parameters: those of RibGeometry, with the same rules (0 <= etch_depth <= t_ln: etch_depth =
    t_ln is a free-standing ridge with no slab, 0 an unetched membrane; 0 < sidewall_deg <= 90;
    w_top > 0), plus
    t_clad    : must be 0 (air above), the default.
    suspended : always True. It is the tag ``as_dict()`` stores so that ``make_geometry`` (and a
                saved ModeSweep's ``geometry``) rebuilds this class, not RibGeometry.
    It combines with no other option: ``make_geometry`` refuses it with t_undercut > 0, a
    conformal_clad or a t_gap > 0. ``y_sub`` stays y0 (there is no substrate; nothing is undercut).

    ``cutoff_index``: n_eff must exceed 1 (air) and, for a partial etch, the modes of the
    symmetric air | LN slab | air membrane beside the ridge.
    """
    t_clad: float = 0.0
    suspended: bool = True

    def __post_init__(self):
        if not _flag_set(self.suspended):
            raise ValueError(f"RibGeometrySuspended needs suspended = True, got {self.suspended!r} "
                             "(use RibGeometry for a rib on a SiO2 substrate)")
        object.__setattr__(self, "suspended", True)        # a plain bool (JSON), whatever truthy value came in
        if self.t_clad != 0:                               # (before RibGeometry's check, whose message allows inf)
            raise ValueError(f"RibGeometrySuspended has air above and below the LN: t_clad must be 0, got {self.t_clad}")
        super().__post_init__()

    def _clad_text(self):
        return "none: air above and below (suspended, no substrate)"

    def describe(self):
        return (f"SUSPENDED rib: LN film t_ln = {self.t_ln:.3f} µm, etch depth = {self.etch_depth:.3f} µm "
                f"(slab {self.t_slab:.3f} µm), w_top = {self.w_top:.3f} µm, w_base = {self.w_base:.3f} µm, "
                f"sidewall = {self.sidewall_deg:.1f}° from horizontal; cladding: {self._clad_text()}; "
                f"LN bottom (LN / air) at y = {self.y0:+.3f} µm" + self._temp_text())

    # ---- mpbx shapes ----------------------------------------------------------------
    def shapes(self, far=200.0):
        """(shapes, minds): the LN ridge and slab of RibGeometry.shapes, then the background =
        air (no SiO2 box). With a slab, the ridge-base corners touch three shapes (ridge, slab,
        air) and get the corner average, as in RibGeometry; a free-standing ridge's base corners
        (no slab, or one thinner than dy that holds no pixel corner) are plain LN / air Kottke
        pixels."""
        shapes, minds = [], []
        if self.etch_depth > 0:          # a zero-height Trapezoid raises in mpbx: omit it
            shapes.append(Shp.Trapezoid([0.0, self.y_slab], self.w_base, self.etch_depth,
                                        math.radians(self.sidewall_deg)))
            minds.append(I_LN)
        if self.t_slab > 0:
            shapes.append(Shp.Cuboid.make([0.0, self.y0 + 0.5 * self.t_slab], [far, self.t_slab]))
            minds.append(I_LN)
        minds.append(I_AIR)              # background = air above, beside and below
        return tuple(shapes), tuple(minds)

    # ---- outline / guidance cutoff (ln_mask / ln_fill are RibGeometry's: the LN is the same)
    def outline(self, x_extent):
        """Polylines [(x, y), ...] of the material boundaries inside ``x_extent``: the LN only.
        The film bottom y0 is drawn across the window under a slab; a free-standing ridge (no
        slab) is closed at its base, with air on both sides of y0 beside it."""
        xa, xb = x_extent
        return self._film_outline(xa, xb, substrate_line=self.t_slab > 0)

    def cutoff_index(self, lam):
        """Guidance cutoff n_eff at ``lam``: 1 (air above and below), raised for a partial etch
        to the TE / TM modes of the symmetric air | LN slab | air membrane beside the ridge (an
        unetched membrane has no ridge, so only the air cutoff applies, as in RibGeometry)."""
        n_cut = 1.0
        if self.t_slab > 0 and self.etch_depth > 0:
            n_e, n_o = ln_indices(lam, self.temp_c)
            om = 1.0 / lam
            n_cut = max(n_cut,
                        float(slab_neff(n_e, 1.0, 1.0, self.t_slab, om, pol="TE")),
                        float(slab_neff(n_o, 1.0, 1.0, self.t_slab, om, pol="TM")))
        return n_cut


# --------------------------------------------------------------------------------------
# Slot pairs: two copies of a ridge, t_gap apart center to center (module docstring sketch)
# --------------------------------------------------------------------------------------
_GAP_TOL = 1e-6     # µm: a slot (or coated slot) narrower than this at its top counts as closed


def _union_edges(intervals):
    """Sorted end points of the union of the closed intervals [(a, b), ...]."""
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [x for ab in out for x in ab]


def _clip_x(x0, y0, x1, y1, xa, xb):
    """The segment (x0, y0)-(x1, y1) clipped to xa <= x <= xb as (xs, ys) arrays, or None."""
    lo, hi = max(min(x0, x1), xa), min(max(x0, x1), xb)
    if lo > hi:
        return None
    if x0 == x1:
        return np.array([x0, x1]), np.array([y0, y1])
    xs = np.clip([x0, x1], lo, hi)
    return xs, y0 + (y1 - y0) * (xs - x0) / (x1 - x0)


@dataclasses.dataclass(frozen=True)
class _SlotPair:
    """Mixin of the slot classes: two copies of the parent class's ridge centered at x = ±t_gap/2,
    on the parent's slab / pedestal substrate / coat. It replaces what depends on where the ridges
    are (LN shapes and mask, film outline, footprint, describe); heights, cladding rules and the
    guidance cutoff stay the parent's, as the slab or substrate beside the pair is the parent's.

    t_gap : center-to-center distance of the two ridges [µm], finite and >= 0, keyword-only and
            required. Overlapping ridges are one LN body: ``ridge_layout`` says how they meet.
            t_gap = 0 is the single ridge; ``make_geometry`` (and so a saved ModeSweep's
            ``geometry``) rebuilds such a pair as the single-ridge class, as t_undercut = 0 does.

    Shapes: separate ridges are two trapezoids. Overlapping ones are their common outline (a
    trapezoid t_gap + w_base wide at the base) with the V notch between the inner walls cut out
    by a shape listed before it (first-shape-wins) holding the slot's material. That keeps the
    smoothed ε x-mirror symmetric (an LN / LN seam at x = 0 is not, on an odd-Nx grid; on an
    even-Nx grid RibDielectric zeroes ε_xy on the x = 0 column, where a V tip's Kottke normal
    would pick one wall) and adds no seam inside the LN; the notch's seam with the cladding
    around it ends at the ridges' two inner top corners. As for any convex split, a pixel can
    switch between Kottke and corner-average smoothing as t_gap moves a corner across it, so
    n_eff(t_gap) has small steps: take t_gap derivatives over steps larger than a pixel.
    """
    t_gap: float = dataclasses.field(kw_only=True)
    is_slot = True                       # (no annotation: not a field) the tag RibDielectric / plot_index_map read

    def __post_init__(self):
        super().__post_init__()
        if not (math.isfinite(self.t_gap) and self.t_gap >= 0):
            raise ValueError(f"t_gap (center-to-center distance of the two ridges) must be finite and >= 0, "
                             f"got {self.t_gap}")

    # ---- derived positions ----------------------------------------------------------
    @property
    def x_ridges(self):
        """x of the two ridge centers [µm]."""
        return (-0.5 * self.t_gap, 0.5 * self.t_gap)

    @property
    def _cot(self):
        """cot(sidewall): horizontal run of a sidewall per µm of height (0 for vertical walls)."""
        return 0.0 if self.sidewall_deg >= 90 else 1.0 / math.tan(math.radians(self.sidewall_deg))

    @property
    def ridge_layout(self):
        """'split' (t_gap > w_base: separate ridges; at t_gap = w_base the bases touch and the
        notch below is used), 'notch' (bases overlap: a V-shaped slot), 'merged' (tops overlap or
        touch: one ridge, no slot), or 'film' (etch_depth = 0: no ridges at all)."""
        if self.etch_depth == 0:
            return "film"
        if self.t_gap <= self.w_top + _GAP_TOL:
            return "merged"
        return "split" if self.t_gap > self.w_base else "notch"

    @property
    def w_slot_top(self):
        """Edge-to-edge gap between the ridge tops [µm] (<= 0: the tops overlap)."""
        return self.t_gap - self.w_top

    @property
    def w_slot_base(self):
        """Edge-to-edge gap between the ridge bases [µm] (< 0: the bases overlap)."""
        return self.t_gap - self.w_base

    @property
    def y_slot_bottom(self):
        """Lowest point of the open slot between the LN ridges [µm]: y_slab for separate ridges
        (the slab top, or the substrate when fully etched), the height where the inner sidewalls
        cross for overlapping bases, y_top when the tops overlap (no slot)."""
        lay = self.ridge_layout
        if lay in ("split", "film"):
            return self.y_slab
        if lay == "merged":
            return self.y_top
        return self.y_slab + 0.5 * (self.w_base - self.t_gap) * math.tan(math.radians(self.sidewall_deg))

    @property
    def slot_opening(self):
        """Width of the open slot at its widest (the top) [µm]; 0 when there is none."""
        return max(0.0, self.w_slot_top) if self.ridge_layout in ("split", "notch") else 0.0

    @property
    def w_footprint(self):
        return self.t_gap + super().w_footprint

    # ---- LN shapes / mask / outline -------------------------------------------------
    def _ridge_shapes(self, notch_mind, notch_cap=None):
        """([shapes], [minds]) of the two LN ridges, to be listed first. ``notch_mind`` is the
        material of the V notch between overlapping ridges (the cladding there): a triangle up
        to y_top, or with ``notch_cap = (a, y)`` a pentagon that goes on from the ridges' inner
        top corners to (±a, y), above them."""
        th = math.radians(self.sidewall_deg)
        lay, g = self.ridge_layout, self.t_gap
        if lay == "film":
            return [], []
        if lay == "split":
            return ([Shp.Trapezoid([c, self.y_slab], self.w_base, self.etch_depth, th) for c in self.x_ridges],
                    [I_LN, I_LN])
        hull = Shp.Trapezoid([0.0, self.y_slab], g + self.w_base, self.etch_depth, th)
        if lay == "merged":
            return [hull], [I_LN]
        a, yt = 0.5 * self.w_slot_top, self.y_top                # the ridges' inner top corners (±a, y_top)
        x, y = [0.0, a, -a], [self.y_slot_bottom, yt, yt]
        if notch_cap is not None:
            ac, yc = notch_cap
            x, y = [0.0, a, ac, -ac, -a], [self.y_slot_bottom, yt, yc, yc, yt]
        return [Shp.Polygon.make(np.array([x, y])), hull], [notch_mind, I_LN]

    def _planar_shapes(self, far):
        """(shapes, minds) of the pair with a PLANAR cladding (RibGeometry's rules): ridges, slab,
        then one SiO2 box (substrate + cladding) unless fully clad; air or SiO2 background."""
        if self.etch_depth == 0:
            return RibGeometry.shapes(self, far)
        clad = self.fully_clad or self.t_clad > 0
        shapes, minds = self._ridge_shapes(I_SIO2 if clad else I_AIR)
        if self.t_slab > 0:
            shapes.append(Shp.Cuboid.make([0.0, self.y0 + 0.5 * self.t_slab], [far, self.t_slab]))
            minds.append(I_LN)
        if self.fully_clad:
            minds.append(I_SIO2)
        else:
            y_lo, y_hi = self.y0 - 0.5 * far, self.y_clad_top
            shapes.append(Shp.Cuboid.make([0.0, 0.5 * (y_lo + y_hi)], [far, y_hi - y_lo]))
            minds += [I_SIO2, I_AIR]
        return tuple(shapes), tuple(minds)

    def ln_mask(self, X, Y):
        """Boolean mask of points inside the LN (either ridge or the slab), half-open in y as
        RibGeometry.ln_mask."""
        if self.etch_depth == 0:
            return super().ln_mask(X, Y)
        X, Y = np.asarray(X), np.asarray(Y)
        in_slab = (self.t_slab > 0) & (Y >= self.y0) & (Y < self.y_slab)
        frac = np.clip((Y - self.y_slab) / self.etch_depth, 0.0, 1.0)
        half_w = 0.5 * (self.w_base + (self.w_top - self.w_base) * frac)
        rows = (Y >= self.y_slab) & (Y < self.y_top)
        g = self.t_gap
        return in_slab | (rows & ((np.abs(X + 0.5 * g) <= half_w) | (np.abs(X - 0.5 * g) <= half_w)))

    def _film_outline(self, xa, xb, substrate_line=True):
        """The LN part of ``outline``: the ridge pair (closed when fully etched), the slab top
        beside and between the ridges and (``substrate_line``) the LN / substrate plane."""
        lay = self.ridge_layout
        if lay == "film":
            return super()._film_outline(xa, xb, substrate_line)
        g, hb, ht = self.t_gap, 0.5 * self.w_base, 0.5 * self.w_top
        yb, yt = self.y_slab, self.y_top
        if lay == "merged":
            polys = [([-0.5 * g - hb, -0.5 * g - ht, 0.5 * g + ht, 0.5 * g + hb], [yb, yt, yt, yb])]
        elif lay == "notch":
            polys = [([-0.5 * g - hb, -0.5 * g - ht, -0.5 * g + ht, 0.0, 0.5 * g - ht, 0.5 * g + ht, 0.5 * g + hb],
                      [yb, yt, yt, self.y_slot_bottom, yt, yt, yb])]
        else:
            polys = [([c - hb, c - ht, c + ht, c + hb], [yb, yt, yt, yb]) for c in self.x_ridges]
        lines = []
        for x, y in polys:
            if self.t_slab == 0:
                x, y = x + x[:1], y + y[:1]
            lines.append((np.array(x), np.array(y)))
        if self.t_slab > 0:              # slab top beside (and between) the ridges
            lines.append((np.array([xa, -0.5 * g - hb]), np.array([yb, yb])))
            lines.append((np.array([0.5 * g + hb, xb]), np.array([yb, yb])))
            if lay == "split":
                lines.append((np.array([-0.5 * g + hb, 0.5 * g - hb]), np.array([yb, yb])))
        if substrate_line:
            lines.append((np.array([xa, xb]), np.array([self.y0] * 2)))
        return lines

    def _ln_edges(self, y):
        """x of the LN ridge boundaries crossed by the horizontal line at height ``y``."""
        if self.etch_depth == 0 or not self.y_slab <= y <= self.y_top:
            return []
        h = 0.5 * self.w_base - (y - self.y_slab) * self._cot
        return _union_edges([(c - h, c + h) for c in self.x_ridges])

    def cut_edges(self, y):
        """x of the material boundaries (non-horizontal) crossed by the line at height ``y``
        (plot_index_map's line cut)."""
        return self._ln_edges(y)

    def _slot_y_marks(self):
        """Heights worth marking on a vertical cut through the slot center (x = 0)."""
        return [self.y_slot_bottom] if self.ridge_layout == "notch" else []

    def _slot_text(self):
        g, lay = self.t_gap, self.ridge_layout
        if lay == "film":
            return f"unetched film: no ridges (t_gap = {g:.3f} µm has no effect)"
        txt = f"two ridges at x = ±{0.5 * g:.3f} µm (t_gap = {g:.3f} µm center to center)"
        if lay == "split":
            return txt + (f", slot {self.w_slot_top:.3f} µm wide between the ridge tops and "
                          f"{self.w_slot_base:.3f} µm between their bases")
        if lay == "notch":
            return txt + (f", bases overlapping: V-shaped slot {self.w_slot_top:.3f} µm wide at the top, "
                          f"closing at y = {self.y_slot_bottom:+.3f} µm ({self.y_top - self.y_slot_bottom:.3f} µm deep)")
        return txt + f", tops overlapping: one merged ridge {g + self.w_top:.3f} µm wide at the top (no slot)"

    def describe(self):
        return f"SLOT pair: {self._slot_text()}. Each ridge: {super().describe()}"


@dataclasses.dataclass(frozen=True)
class RibGeometrySlot(_SlotPair, RibGeometry):
    """Two X-cut TFLN rib ridges t_gap apart (center to center) on one film, with RibGeometry's
    slab and PLANAR cladding (module docstring sketch).

    Parameters: those of RibGeometry (w_top, sidewall_deg, etch_depth are each ridge's; slab
    t_slab = t_ln - etch_depth, 0 allowed), plus the required keyword t_gap [µm]. t_clad = 0 is
    air above and in the slot, finite t_clad fills the slot with SiO2 up to t_clad above the
    ridge tops, inf is SiO2 everywhere above. Overlapping ridges are allowed (``ridge_layout``):
    t_gap = 0 is exactly the RibGeometry ridge. ``cutoff_index`` is RibGeometry's (the slab
    beside the pair).
    """

    def shapes(self, far=200.0):
        """(shapes, minds) as in RibGeometry.shapes, with the ridge pair (``_ridge_shapes``)."""
        return self._planar_shapes(far)


@dataclasses.dataclass(frozen=True)
class RibGeometrySlotUndercut(_SlotPair, RibGeometryUndercut):
    """Two fully etched X-cut TFLN ridges t_gap apart (center to center), each on its own SiO2
    pedestal as in RibGeometryUndercut, no cladding (module docstring sketch).

    Parameters: those of RibGeometryUndercut (etch_depth = t_ln, t_clad = 0), plus the required
    keyword t_gap [µm], with two more constraints:
      t_gap > w_base       the LN ridges must not intersect (or touch);
      t_undercut <= (t_gap - w_base)/2 · tan(sidewall) = ``t_undercut_max``: the sloped etch
                           between the ridges is an inverted trapezoid that can at most close into
                           a triangle (V groove) without digging under either ridge (no limit for
                           90° walls). The two pedestals then touch at its tip.
    ``cutoff_index`` is n_SiO2, as for RibGeometryUndercut.
    """

    def __post_init__(self):
        super().__post_init__()
        if self.ridge_layout != "split":                # (t_gap > w_base, and > w_top + _GAP_TOL for 90° walls)
            raise ValueError(f"RibGeometrySlotUndercut needs two separate ridges: t_gap = {self.t_gap} µm "
                             f"(center to center) must exceed the ridge base width w_base = {self.w_base:.6g} µm "
                             f"(by more than {_GAP_TOL:g} µm for vertical walls), or the ridges intersect "
                             "(RibGeometrySlot allows that)")
        lim = self.t_undercut_max
        if self.t_undercut > lim + 1e-9 * max(1.0, lim):
            raise ValueError(f"t_undercut = {self.t_undercut} µm would dig under the ridges: between them the "
                             f"oxide etch closes into a V groove at t_undercut_max = (t_gap - w_base)/2 · "
                             f"tan(sidewall) = {lim:.6g} µm")

    @property
    def t_undercut_max(self):
        """Deepest oxide etch that leaves the groove between the pedestals a (possibly closed)
        inverted trapezoid: (t_gap - w_base)/2 · tan(sidewall) [µm] (inf for vertical walls)."""
        if self.sidewall_deg >= 90:
            return math.inf
        return 0.5 * (self.t_gap - self.w_base) * math.tan(math.radians(self.sidewall_deg))

    @property
    def w_groove_bottom(self):
        """Width of the groove floor between the two pedestals at y_sub [µm] (0: a V groove)."""
        return max(0.0, self.t_gap - self.w_pedestal)

    def shapes(self, far=200.0):
        """(shapes, minds): the two LN ridges, the two SiO2 pedestals, the substrate box and the
        air background, as RibGeometryUndercut.shapes with each ridge and pedestal doubled. The
        pedestals never overlap (t_undercut <= t_undercut_max)."""
        th = math.radians(self.sidewall_deg)
        shapes = [Shp.Trapezoid([c, self.y0], self.w_base, self.t_ln, th) for c in self.x_ridges]
        minds = [I_LN, I_LN]
        if self.t_undercut > 0:
            shapes += [Shp.Trapezoid([c, self.y_sub], self.w_pedestal, self.t_undercut, th) for c in self.x_ridges]
            minds += [I_SIO2, I_SIO2]
        y_lo = self.y_sub - 0.5 * far
        shapes.append(Shp.Cuboid.make([0.0, 0.5 * (y_lo + self.y_sub)], [far, self.y_sub - y_lo]))
        minds += [I_SIO2, I_AIR]
        return tuple(shapes), tuple(minds)

    def outline(self, x_extent):
        """Polylines [(x, y), ...] of the material boundaries inside ``x_extent``."""
        xa, xb = x_extent
        hb, ht, hp, g = 0.5 * self.w_base, 0.5 * self.w_top, 0.5 * self.w_pedestal, self.t_gap
        y0, yt, ys = self.y0, self.y_top, self.y_sub
        lines = [(np.array([c - hb, c - ht, c + ht, c + hb, c - hb]), np.array([y0, yt, yt, y0, y0]))
                 for c in self.x_ridges]                 # LN ridges, closed (base = LN / SiO2)
        if self.t_undercut > 0:                          # pedestal walls, clipped to the window
            for c in self.x_ridges:
                for s in (-1.0, 1.0):
                    seg = _clip_x(c + s * hb, y0, c + s * hp, ys, xa, xb)
                    if seg is not None:
                        lines.append(seg)
        for a, b in ((xa, -0.5 * g - hp), (-0.5 * g + hp, 0.5 * g - hp), (0.5 * g + hp, xb)):
            if a < b:                                    # substrate top / air: beside and between
                lines.append((np.array([a, b]), np.array([ys, ys])))
        return lines

    def cut_edges(self, y):
        if self.t_undercut > 0 and self.y_sub <= y < self.y0:
            hp = 0.5 * self.w_base + (self.y0 - y) * self._cot
            return _union_edges([(c - hp, c + hp) for c in self.x_ridges])
        return self._ln_edges(y)

    def _slot_text(self):
        txt = super()._slot_text()
        if self.t_undercut > 0:
            shape = (f"a trench {self.w_slot_base:.3f} µm wide under the LN, {self.w_groove_bottom:.3f} µm at its floor"
                     if self.w_groove_bottom > _GAP_TOL else "a V groove (closed at its tip)")
            txt += (f"; between the pedestals the oxide etch is {shape} (t_undercut_max = "
                    f"{self.t_undercut_max:.3f} µm)")
        return txt


@dataclasses.dataclass(frozen=True)
class RibGeometrySlotConformalClad(_SlotPair, RibGeometryConformalClad):
    """Two X-cut TFLN rib ridges t_gap apart (center to center) with RibGeometryConformalClad's
    CONFORMAL SiO2 coat, air above (module docstring sketch).

    The coat (t_clad thick, perpendicular to every LN face) also lines the slot: its outer surface
    is the union of the two ridges' mitered outer trapezoids on the flat coat beside them. Where
    the coats on the two inner walls meet, the coat fills the slot below; the air left in the slot
    is an inverted trapezoid down to the coat on the slab (t_gap > w_clad_base), a triangle
    (w_clad_top < t_gap <= w_clad_base), or nothing (t_gap <= w_clad_top). Overlapping LN ridges
    are allowed, as in RibGeometrySlot.

    Parameters: those of RibGeometryConformalClad, plus the required keyword t_gap [µm]. Without a
    shell (t_clad = 0 or inf, or an unetched film) it is the RibGeometrySlot structure with that
    t_clad. ``cutoff_index`` is RibGeometryConformalClad's (the coated slab beside the pair).

    Shapes: the air in the slot is one more convex air piece, listed first. With overlapping LN
    ridges and air in the slot, the SiO2 notch that cuts the V out of their common outline goes on
    from the LN's inner top corners up the coat's miter lines to its inner top corners, so its
    SiO2 / SiO2 seams end at corners (multi pixels there anyway), not on a coat / air surface.
    (While the air slit at the coat top is narrower than a pixel, those corners share pixels
    with the flat coat top, which then gets a few corner-averaged pixels.)
    """

    @property
    def w_slot_coat_top(self):
        """Air gap between the two coats at their top, y_clad_top [µm] (<= 0: the coat closes the slot)."""
        return self.t_gap - self.w_clad_top

    @property
    def slot_air_opening(self):
        """Width of the air left in the coated slot at its widest (the coat top) [µm]; 0 when the
        coat fills the slot (``slot_opening`` is the slot between the LN walls, coat included)."""
        return max(0.0, self.w_slot_coat_top) if self._slot_air() is not None else 0.0

    def _slot_air(self):
        """(2, K) vertices of the air left in the coated slot, or None (no shell / coat fills it)."""
        g = self.t_gap
        if not self.has_shell or g - self.w_clad_top <= _GAP_TOL:
            return None
        yc, yt = self.y_clad_slab, self.y_clad_top
        a_top = 0.5 * (g - self.w_clad_top)
        if g - self.w_clad_base > _GAP_TOL:              # inverted trapezoid down to the coat on the slab
            a_bot = 0.5 * (g - self.w_clad_base)
            return np.array([[-a_bot, a_bot, a_top, -a_top], [yc, yc, yt, yt]])
        y_tip = yc + max(0.0, 0.5 * (self.w_clad_base - g)) * math.tan(math.radians(self.sidewall_deg))
        return np.array([[0.0, a_top, -a_top], [y_tip, yt, yt]])

    @property
    def y_slot_air_bottom(self):
        """Lowest point of the air in the coated slot [µm] (None if the coat fills the slot)."""
        air = self._slot_air()
        return None if air is None else float(air[1].min())

    def shapes(self, far=200.0):
        """(shapes, minds) for ``smoothing_plan``: the air in the slot, the LN ridges (and the SiO2
        notch between overlapping ones), the LN slab, then the air beside and above the coat as in
        RibGeometryConformalClad.shapes (now beside the pair); the background is SiO2."""
        if not self.has_shell:
            return self._planar_shapes(far)
        g = self.t_gap
        hcb, hct = 0.5 * (g + self.w_clad_base), 0.5 * (g + self.w_clad_top)
        yc, yt = self.y_clad_slab, self.y_clad_top
        xf, y_hi = max(0.5 * far, hcb + 1.0), yt + 0.5 * far
        air = self._slot_air()
        shapes, minds = [], []
        if air is not None:
            shapes.append(Shp.Polygon.make(air))
            minds.append(I_AIR)
        # with air in the slot, the SiO2 notch runs on up the coat's miter lines to its inner top
        # corners (±a, y_clad_top): its SiO2 / SiO2 seams then end at corners on both sides
        cap = (0.5 * self.w_slot_coat_top, yt) if air is not None else None
        ln, ln_minds = self._ridge_shapes(I_SIO2, cap)
        shapes += ln
        minds += ln_minds
        if self.t_slab > 0:
            shapes.append(Shp.Cuboid.make([0.0, self.y0 + 0.5 * self.t_slab], [far, self.t_slab]))
            minds.append(I_LN)
        for s in (-1.0, 1.0):            # air beside the coat's outer sloped walls, y_clad_slab .. y_clad_top
            shapes.append(Shp.Polygon.make(np.array([[s * hcb, s * xf, s * xf, s * hct], [yc, yc, yt, yt]])))
        shapes.append(Shp.Cuboid.make([0.0, 0.5 * (yt + y_hi)], [far, y_hi - yt]))   # air above the coat
        minds += [I_AIR, I_AIR, I_AIR, I_SIO2]           # the background = SiO2 (substrate + coat)
        return tuple(shapes), tuple(minds)

    def outline(self, x_extent):
        """Polylines [(x, y), ...] of the material boundaries inside ``x_extent``: the LN pair and
        the coat / air surface, which dips into the slot where air is left there."""
        if not self.has_shell:
            return super().outline(x_extent)
        xa, xb = x_extent
        g = self.t_gap
        hcb, hct = 0.5 * (g + self.w_clad_base), 0.5 * (g + self.w_clad_top)
        yc, yt = self.y_clad_slab, self.y_clad_top
        x, y = [-hcb, -hct], [yc, yt]
        air = self._slot_air()
        if air is not None:              # down the coat's inner walls and back up (air[:, -1] is the top-left)
            x += [air[0, -1]] + [v for v in air[0, :-2]] + [air[0, -2]]
            y += [yt] + [v for v in air[1, :-2]] + [yt]
        x, y = x + [hct, hcb], y + [yt, yc]
        if xa < -hcb:
            x, y = [xa] + x, [yc] + y
        if hcb < xb:
            x, y = x + [xb], y + [yc]
        return self._film_outline(xa, xb, substrate_line=self.t_slab > 0) + [(np.array(x), np.array(y))]

    def cut_edges(self, y):
        e = self._ln_edges(y)
        if self.has_shell and self.y_clad_slab <= y <= self.y_clad_top:
            h = self.shell_half_width(y)
            e = sorted(e + _union_edges([(c - h, c + h) for c in self.x_ridges]))
        return e

    def _slot_y_marks(self):
        air = self.y_slot_air_bottom
        return super()._slot_y_marks() + ([air] if air is not None else [])

    def _slot_text(self):
        txt = super()._slot_text()
        if self.has_shell and self.ridge_layout in ("split", "notch"):
            air = self.y_slot_air_bottom
            txt += ("; the coat fills the slot" if air is None else
                    f"; air in the coated slot {self.w_slot_coat_top:.3f} µm wide at the coat top, down to y = {air:+.3f} µm")
        return txt


_SLOT_OF = {RibGeometry: RibGeometrySlot, RibGeometryUndercut: RibGeometrySlotUndercut,
            RibGeometryConformalClad: RibGeometrySlotConformalClad}


def _flag_set(v):
    """True for a set toggle value. Unset: None, NaN / pd.NA (an empty pandas cell), 0 / False,
    and the strings '', '0', 'false', 'no', 'none', 'nan' (any case). Other strings must read
    as 'true' / 'yes' or as a number (nonzero = set). Bytes are read as text."""
    if isinstance(v, (bytes, bytearray)):
        v = bytes(v).decode()
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "yes"):
            return True
        if s in ("", "false", "no", "none", "nan"):
            return False
        try:
            v = float(s)
        except ValueError:
            raise ValueError(f"cannot read the toggle value {v!r} (true / false / a number)") from None
    try:
        return v is not None and bool(v == v) and bool(v)
    except TypeError:                    # pd.NA: comparisons and bool() raise -> missing = unset
        return False


def make_geometry(**params):
    """RibGeometry, RibGeometryUndercut, RibGeometryConformalClad, the slot version of one of
    them, or RibGeometrySuspended from keyword parameters: a CSV row, a ``--geom`` JSON dict, or a
    result file's stored ``geometry`` (``as_dict()``).

    Toggles: ``suspended`` set (true / nonzero) -> RibGeometrySuspended (air above and below, with
    its defaults for missing parameters); it combines with nothing, so a set conformal_clad, a
    t_undercut > 0 or a t_gap > 0 alongside it raises (unset ones: 0 / None / NaN, are ignored).
    Otherwise: ``conformal_clad`` set (true / nonzero) -> RibGeometryConformalClad, with its
    defaults for missing parameters; a t_undercut alongside it must then be unset (0 / None /
    NaN), as an undercut rib has no cladding. Otherwise ``t_undercut``: missing / None / NaN /
    0 -> RibGeometry; anything else -> RibGeometryUndercut, which raises unless t_clad = 0 and
    etch_depth = t_ln (and t_undercut > 0). Independently, ``t_gap`` (center-to-center distance
    of a ridge pair): missing / None / NaN / 0 -> that single-ridge class; > 0 -> its slot
    version (RibGeometrySlot, RibGeometrySlotUndercut, RibGeometrySlotConformalClad).

    Defaults: without a t_undercut key, missing parameters take RibGeometry's defaults (as
    before). With one (even 0), a missing etch_depth / t_clad takes the undercut rib's (full
    etch, air), so changing t_undercut between > 0 and 0 changes only the oxide etch."""
    gap = params.pop("t_gap", None)
    slot = _flag_set(gap)
    if slot:
        try:
            gap = float(bytes(gap).decode() if isinstance(gap, (bytes, bytearray)) else gap)
        except (TypeError, ValueError):
            raise ValueError(f"t_gap = {gap!r} is not a number") from None
    cls, params = _single_ridge_class(params, gap if slot else None)
    return _SLOT_OF[cls](t_gap=gap, **params) if slot else cls(**params)


def _single_ridge_class(params, t_gap=None):
    """(class, constructor parameters) of the single-ridge geometry ``make_geometry`` builds:
    its suspended / conformal_clad / t_undercut toggles (``params`` without t_gap; modified in
    place). ``t_gap``: the slot pair's t_gap, if one is asked for (a suspended rib refuses it)."""
    if _flag_set(params.pop("suspended", None)):
        others = {k: params.pop(k, None) for k in ("conformal_clad", "t_undercut")}
        bad = [f"{k} = {v!r}" for k, v in others.items() if _flag_set(v)]
        bad += [f"t_gap = {t_gap!r}"] if t_gap is not None else []
        if bad:
            raise ValueError(f"suspended excludes {', '.join(bad)}: a suspended rib (air above and below) combines "
                             "with nothing (no substrate to undercut, no cladding, no slot pair)")
        return RibGeometrySuspended, params
    if _flag_set(params.pop("conformal_clad", None)):
        t_uc = params.pop("t_undercut", None)
        if _flag_set(t_uc):
            raise ValueError(f"conformal_clad and t_undercut = {t_uc} exclude each other: an undercut rib "
                             "has no cladding")
        return RibGeometryConformalClad, params
    if "t_undercut" not in params:
        return RibGeometry, params
    t_uc = params.pop("t_undercut")
    if params.get("etch_depth") is None:
        params["etch_depth"] = params.get("t_ln", RibGeometry.t_ln)
    params.setdefault("t_clad", 0.0)
    if t_uc is None or t_uc != t_uc or t_uc == 0:        # (t_uc != t_uc: NaN, e.g. an empty pandas cell)
        return RibGeometry, params
    params["t_undercut"] = float(t_uc)
    return RibGeometryUndercut, params


# --------------------------------------------------------------------------------------
# Simulation window and smoothed dielectric
# --------------------------------------------------------------------------------------
def make_grid(Lx=6.0, Ly=6.0, dx=0.030, dy=None, odd_x=False):
    """Periodic mpbx window of Lx x Ly µm centered on the origin with pitch ~dx, dy [µm].
    Pixel counts are even integers, except Nx is odd with ``odd_x=True``, which the
    x-mirror parity solve needs: on an even-N axis mpbx's mirror projector zeroes the
    Nyquist plane and the sector solve does not converge (mpbx GOTCHAS #33).
    Pixel centers sit at -L/2 + i·d (the first one ON the left edge).
    So use odd_x=True for x-mirror parity solves, but note that you might lose FFT speed because of the odd Nx, Ny"""
    dy = dx if dy is None else dy
    Nx = 2 * max(1, int(round(Lx / dx / 2)))
    if odd_x:
        Nx = max(1, int(round(Lx / dx)))
        Nx += 1 - Nx % 2
    Ny = 2 * max(1, int(round(Ly / dy / 2)))
    for name, L, N, d in (("x", Lx, Nx, dx), ("y", Ly, Ny, dy)):
        if abs(L / N - d) > 1e-3 * d:
            warnings.warn(f"make_grid: L{name} = {L} µm is not an even multiple of d{name} = {d} µm; "
                          f"using d{name} = {L / N:.6f} µm ({N} px)")
    return grid_2d(float(Lx), float(Ly), Nx, Ny)


def grid_coords(grid):
    """(xs, ys) pixel-center coordinates [µm] as numpy arrays."""
    return np.asarray(grid.xs(), dtype=float), np.asarray(grid.ys(), dtype=float)


def align_to_grid(geom: RibGeometry, grid, frac=0.0, warn=True):
    """Copy of ``geom`` shifted vertically so the LN/substrate interface sits ``frac`` of a
    pixel above a pixel center (frac = 0: ON a pixel center).

    Why: with sub-pixel smoothing the n_eff error is C·dy², but C depends on where the
    horizontal interfaces fall inside their pixels (measured for a 0.4 µm film at
    λ = 1 µm: C ≈ -1.5 (TE) / -2.7 (TM) at frac 0, -0.5 / -0.9 at frac 1/3, +0.7 / +1.3 at
    frac 1/2, µm⁻²). Pitches that move the interfaces to a different frac therefore give
    a zig-zag "convergence". Keep frac fixed, and make the film (and slab) an integer
    number of pixels thick, so the error is one smooth C·dy² term (Richardson-friendly:
    halving dy keeps frac = 0). The same applies to the slab top, to the top surface of
    a finite cladding and to an undercut rib's substrate top; a warning is issued for any
    layer that is not a whole number of pixels."""
    _, ys = grid_coords(grid)
    dy = grid.Ly / grid.Ny
    j = round((geom.y0 - ys[0]) / dy - frac)
    out = geom.replace(y_bot=float(ys[0] + (j + frac) * dy))
    if warn:
        layers = [("t_ln", geom.t_ln), ("t_slab", geom.t_slab)]
        if 0 < geom.t_clad < math.inf:                  # SiO2/air surface above the ridge
            layers.append(("t_clad", geom.t_clad))
        if getattr(geom, "t_undercut", 0) > 0:          # substrate top below the pedestal
            layers.append(("t_undercut", geom.t_undercut))
        for name, t in layers:
            if t > 0 and abs(t / dy - round(t / dy)) > 1e-6:
                warnings.warn(f"{name} = {t} µm is not an integer number of pixels (dy = {dy:.5f} µm): "
                              "its top interface sits at a different sub-pixel position than the bottom one")
    return out


class RibDielectric:
    """Kottke-smoothed permittivity of a ``RibGeometry`` on a ``grid``, evaluated per λ.

    The geometry pass (which pixels straddle which interfaces, normals, fill fractions)
    is computed once (``smoothing_plan``); each wavelength only re-evaluates the material
    dispersion. ``at(lam)`` returns a dict with (numpy arrays):
        eps   (3,3,Nx,Ny)  smoothed ε tensor           einv  (3,3,Nx,Ny) its pointwise inverse
        deps  (3,3,Nx,Ny)  ∂ε/∂ω  [µm]                 d2eps (3,3,Nx,Ny) ∂²ε/∂ω²  [µm²]
        nng   (3,3,Nx,Ny)  ∂(ωε)/∂ω = ε + ω ∂ε/∂ω (energy-density tensor)
    """

    def __init__(self, geom: RibGeometry, grid):
        self.geom, self.grid = geom, grid
        self.shapes, self.minds = geom.shapes()
        self.plan = smoothing_plan(self.shapes, self.minds, grid)
        dy = grid.Ly / grid.Ny
        for name, t in (("slab", geom.t_slab), ("cladding", geom.t_clad),
                        ("undercut (SiO2 pedestal)", getattr(geom, "t_undercut", 0.0))):
            if 0 < t < dy:
                warnings.warn(f"{name} thickness {t:.4f} µm is below the vertical pitch {dy:.4f} µm: "
                              "a layer that holds no pixel corner is invisible to the smoothing "
                              "(mpbx GOTCHAS #26). Refine the grid.")
        if geom.y_sub < geom.y0:                        # undercut rib: is its pedestal inside the window?
            xs, ys = grid_coords(grid)
            if 0.5 * geom.w_footprint >= min(-xs[0], xs[-1]) or geom.y_sub <= ys[0]:
                peds = "pedestals (together" if getattr(geom, "is_slot", False) else "pedestal ("
                warnings.warn(f"the window ({grid.Lx:g} x {grid.Ly:g} µm) cuts off the SiO2 {peds}"
                              f"{geom.w_footprint:.3f} µm wide at y = {geom.y_sub:+.3f} µm): with periodic "
                              "boundaries the solver then sees a different structure. Enlarge the window.")
        # Slot pair on an even-Nx grid: the pixel column on x = 0 is its own mirror image. Where a
        # V tip (notch, or the air left in a coated slot) sits in it, Kottke takes the tip's normal
        # from one wall (mpbx breaks the tie between the two), leaving ε_xy != 0 there; the mirror
        # symmetry requires ε_xy = ε_xz = 0 on x = 0, so ``at`` sets them to 0 on that column (the
        # average of the two walls' tensors). Odd-Nx grids (parity solves) have no such column.
        xs, _ = grid_coords(grid)
        i0 = grid.Nx // 2
        self._mirror_col = (i0 if getattr(geom, "is_slot", False) and grid.Nx % 2 == 0
                            and abs(xs[i0]) <= 1e-9 * grid.Lx else None)
        if getattr(geom, "is_slot", False):             # slot pair: is the slot itself resolved?
            dx = grid.Lx / grid.Nx
            for what, w in (("the slot between the ridges", geom.slot_opening),
                            ("the air left in the coated slot", getattr(geom, "slot_air_opening", 0.0))):
                if 0 < w < dx:
                    warnings.warn(f"{what} is {w:.4f} µm wide at its widest, narrower than the horizontal pitch "
                                  f"dx = {dx:.4f} µm: it holds at most one column of pixel corners, so the "
                                  "smoothing barely sees it (mpbx GOTCHAS #26). Refine the grid.")
        if getattr(geom, "has_shell", False):           # conformal coat: resolved on the sloped walls?
            th = math.radians(geom.sidewall_deg)
            dx = grid.Lx / grid.Nx
            t_px = dx * math.sin(th) + dy * math.cos(th)    # a pixel's extent along the sidewall normal
            if dy <= geom.t_clad < t_px:                # (below dy the warning above already fired)
                warnings.warn(f"the conformal coat (t_clad = {geom.t_clad:.4f} µm) is thinner than a pixel "
                              f"measured along the sidewall normal (dx·sinθ + dy·cosθ = {t_px:.4f} µm): sidewall "
                              "pixels then hold LN and air together. With SiO2 too they get a plain corner "
                              "average instead of Kottke smoothing; without it the coat is invisible there. "
                              "Refine the grid (dx in particular).")
            xs, ys = grid_coords(grid)
            if 0.5 * geom.w_footprint >= min(-xs[0], xs[-1]) or geom.y_clad_top >= ys[-1]:
                warnings.warn(f"the window ({grid.Lx:g} x {grid.Ly:g} µm) cuts off the conformal coat "
                              f"({geom.w_footprint:.3f} µm wide, top at y = {geom.y_clad_top:+.3f} µm): with "
                              "periodic boundaries the solver then sees a different structure. Enlarge the window.")

    def at(self, lam):
        lo, hi = LAM_RANGE
        if not lo - 1e-9 <= lam <= hi + 1e-9:
            warnings.warn(f"λ = {lam} µm is outside the Matsuda model range {LAM_RANGE} µm (extrapolating)")
        om = 1.0 / lam
        mv = np.asarray(mat_vals(MATS, om, self.geom.temp_c))      # every material at the geometry's T
        sm = apply_plan(self.plan, mv)                       # (3,3,3,Nx,Ny): [.., 0]=ε, 1=∂ε/∂ω, 2=∂²ε/∂ω²
        if self._mirror_col is not None:                     # slot pair, even Nx: see __init__
            sm = np.array(sm)
            for a, b in ((0, 1), (1, 0), (0, 2), (2, 0)):
                sm[a, b, :, self._mirror_col, :] = 0.0
        eps = sm[:, :, 0]
        einv = np.asarray(sliceinv_3x3(eps))
        eps, deps, d2eps = (np.asarray(sm[:, :, j]) for j in range(3))
        return dict(lam=lam, omega=om, eps=eps, einv=einv, deps=deps, d2eps=d2eps,
                    nng=eps + om * deps)


# --------------------------------------------------------------------------------------
# Plot: refractive index map with the geometry outline drawn over it
# --------------------------------------------------------------------------------------
_OUTLINE = "#eb6834"      # orange, contrasts with the grey index map


def _pixel_edges(grid):
    xs, ys = grid_coords(grid)
    dx, dy = grid.Lx / grid.Nx, grid.Ly / grid.Ny
    return np.append(xs - dx / 2, xs[-1] + dx / 2), np.append(ys - dy / 2, ys[-1] + dy / 2)


def draw_outline(ax, geom, grid, color=_OUTLINE, lw=1.0, **kw):
    xs, _ = grid_coords(grid)
    for x, y in geom.outline((xs[0], xs[-1])):
        ax.plot(x, y, color=color, lw=lw, **kw)


def plot_index_map(geom: RibGeometry, grid, lam=1.55, diel: RibDielectric | None = None,
                   zoom=None, fname=None):
    """2x2 check figure of the smoothed dielectric at ``lam`` with the geometry outline.

    (a) n_xx = sqrt(ε_xx), the index seen by TE (crystal Z), full window
    (b) n_yy = sqrt(ε_yy), the index seen by TM (crystal X), zoomed on the core region
    (c) zoom on the right sidewall, pixel by pixel: shows the sub-pixel (Kottke) smoothing
        (undercut rib: on the corner where the LN, the SiO2 pedestal and air meet;
        conformal cladding: the sidewall with the coat and its corners; slot pair: the slot
        between the two ridges, with their inner walls, coat or pedestals)
    (d) line cuts through the ridge: horizontal at mid-ridge height and vertical at x = 0
        (undercut rib: also horizontal at mid-pedestal height; conformal cladding: the
        horizontal cut is half way between the coat's surface beside the ridge and the ridge top;
        slot pair: x = 0 is the middle of the slot)
    """

    diel = diel or RibDielectric(geom, grid)
    d = diel.at(lam)
    n_xx = np.sqrt(d["eps"][0, 0])
    n_yy = np.sqrt(d["eps"][1, 1])
    xs, ys = grid_coords(grid)
    xe, ye = _pixel_edges(grid)
    n_e, n_o = ln_indices(lam, geom.temp_c)
    vmin, vmax = 1.0 if not geom.fully_clad else sio2_index(lam, geom.temp_c) - 0.05, n_o + 0.02

    fig = plt.figure(figsize=(12, 10.5), layout="constrained")
    gs = fig.add_gridspec(2, 2)
    # (a) full window: where the waveguide sits in the window
    # (b) core region: TM index map with the outline
    undercut = geom.y_sub < geom.y0                     # RibGeometryUndercut with t_undercut > 0
    shell = getattr(geom, "has_shell", False)           # RibGeometryConformalClad with a SiO2 coat
    slot = getattr(geom, "is_slot", False)              # a slot pair (RibGeometrySlot*)
    open_slot = slot and geom.ridge_layout in ("split", "notch")
    half_x = 0.5 * geom.w_footprint + 0.6
    y_core_top = geom.y_clad_top if shell else geom.y_top
    core = ((max(-half_x, xe[0]), min(half_x, xe[-1])), (max(geom.y_sub - 0.5, ye[0]), min(y_core_top + 0.5, ye[-1])))
    for cell, n, title, lims in (
            (gs[0, 0], n_xx, f"(a) $n_{{xx}}$ (TE, crystal Z), full window: LN n_e = {n_e:.4f}", None),
            (gs[0, 1], n_yy, f"(b) $n_{{yy}}$ (TM, crystal X), core: LN n_o = {n_o:.4f}", core)):
        ax = fig.add_subplot(cell)
        im = ax.pcolormesh(xe, ye, n.T, cmap="Greys", vmin=vmin, vmax=vmax, shading="flat")
        draw_outline(ax, geom, grid)
        ax.set(aspect="equal", xlabel="x [µm]", ylabel="y [µm]", title=title)
        lims = lims or ((xe[0], xe[-1]), (ye[0], ye[-1]))  # never beyond the window (outline overhang)
        ax.set(xlim=lims[0], ylim=lims[1])
        fig.colorbar(im, ax=ax, shrink=0.85, label="index")

    # (c) zoom on the right sidewall, pixel edges visible
    ax = fig.add_subplot(gs[1, 0])
    if zoom is None:
        half = max(0.6 * geom.t_ln, 8 * grid.Lx / grid.Nx)
        if open_slot:                                   # the slot: both inner walls (and coat / pedestals)
            y_lo_z = geom.y_sub if undercut else geom.y_slab
            y_hi_z = geom.y_clad_top if shell else geom.y_top
            xc, yc = 0.0, 0.5 * (y_lo_z + y_hi_z)
            half = max(half, 0.5 * (y_hi_z - y_lo_z) + 0.06, 0.5 * geom.w_slot_top + 0.1)
        else:
            x_off = 0.5 * geom.t_gap if slot else 0.0   # (merged pair: the right wall of the merged ridge)
            if undercut:                                # LN / SiO2 pedestal / air corner
                xc, yc = 0.5 * geom.w_base, geom.y0
            elif shell:                                 # LN sidewall + the coat around it, both corners
                xc, yc = 0.25 * (geom.w_top + geom.w_clad_base), 0.5 * (geom.y_slab + geom.y_clad_top)
            else:
                xc = 0.25 * (geom.w_top + geom.w_base) if geom.etch_depth > 0 else 0.0
                yc = 0.5 * (geom.y0 + geom.y_top)
            xc += x_off
            if shell:
                half = max(half, 0.5 * (geom.y_clad_top - geom.y_slab) + 0.06)
        zoom = ((xc - half, xc + half), (yc - half, yc + half))
    im = ax.pcolormesh(xe, ye, n_xx.T, cmap="Greys", vmin=vmin, vmax=vmax, shading="flat",
                       edgecolors="#c3c2b7", linewidth=0.2)
    draw_outline(ax, geom, grid, lw=1.5)
    ax.set(xlim=zoom[0], ylim=zoom[1], aspect="equal", xlabel="x [µm]", ylabel="y [µm]",
           title=f"(c) {'slot' if open_slot else 'sidewall'} zoom, $n_{{xx}}$ per pixel (dx = {1e3 * grid.Lx / grid.Nx:.1f}, "
                 f"dy = {1e3 * grid.Ly / grid.Ny:.1f} nm)")
    fig.colorbar(im, ax=ax, shrink=0.85, label="index")

    # (d) line cuts, horizontal and vertical, stacked (one x-axis each)
    sub = gs[1, 1].subgridspec(3 if undercut else 2, 1)
    ax_h, ax_v = fig.add_subplot(sub[0]), fig.add_subplot(sub[-1])
    y_mid = 0.5 * (geom.y_slab + geom.y_top) if geom.etch_depth > 0 else 0.5 * (geom.y0 + geom.y_top)
    if shell and geom.y_clad_slab < geom.y_top:         # through the coat's free sidewall (not on its base)
        y_mid = 0.5 * (geom.y_clad_slab + geom.y_top)
    jy = int(np.argmin(np.abs(ys - y_mid)))
    ix = int(np.argmin(np.abs(xs)))
    h_bounds = [-0.5 * geom.w_top, 0.5 * geom.w_top, -0.5 * geom.w_base, 0.5 * geom.w_base] if geom.etch_depth > 0 else []
    if shell and ys[jy] >= geom.y_clad_slab:            # the conformal coat's outer surface
        h_bounds += [-geom.shell_half_width(ys[jy]), geom.shell_half_width(ys[jy])]
    if slot:                                            # the pair's walls (and coat) at the cut's height
        h_bounds = geom.cut_edges(ys[jy])
    cuts = [(ax_h, xs, n_xx[:, jy], n_yy[:, jy], f"x [µm]  (cut at y = {ys[jy]:+.3f} µm)", h_bounds),
            (ax_v, ys, n_xx[ix, :], n_yy[ix, :],
             f"y [µm]  (cut at x = {xs[ix]:+.3f} µm{', through the slot' if open_slot else ''})",
             [geom.y0, geom.y_slab, geom.y_top] +
             ([geom.y_clad_top] if not geom.fully_clad and geom.t_clad > 0 else []) +
             ([geom.y_sub] if undercut else []) + (geom._slot_y_marks() if slot else []))]
    if undercut:                                        # through the pedestal, half way down
        jp = int(np.argmin(np.abs(ys - 0.5 * (geom.y0 + geom.y_sub))))
        hw = 0.5 * (geom.w_base + (geom.w_pedestal - geom.w_base) * (geom.y0 - ys[jp]) / geom.t_undercut)
        cuts.insert(1, (fig.add_subplot(sub[1]), xs, n_xx[:, jp], n_yy[:, jp],
                        f"x [µm]  (cut through the pedestal at y = {ys[jp]:+.3f} µm)",
                        geom.cut_edges(ys[jp]) if slot else [-hw, hw]))
    for a, coord, cut_xx, cut_yy, lab, bounds in cuts:
        a.plot(coord, cut_xx, color="#2a78d6", lw=2, label="$n_{xx}$ (TE)")
        a.plot(coord, cut_yy, color="#eb6834", lw=2, ls="--", label="$n_{yy}$ (TM)")
        for b in bounds:
            if coord[0] <= b <= coord[-1]:             # (a pedestal wider than the window: off the cut)
                a.axvline(b, color="#52514e", lw=0.8, ls=":")
        a.set(xlabel=lab, ylabel="index")
        a.grid(alpha=0.25)
    ax_h.set_title("(d) line cuts; dotted = geometry boundaries")
    ax_h.legend(loc="upper right", fontsize=8, frameon=False)

    import textwrap
    fig.suptitle(f"λ = {lam:.3f} µm   window {grid.Lx:g} × {grid.Ly:g} µm, {grid.Nx} × {grid.Ny} px\n"
                 + textwrap.fill(geom.describe(), 150), fontsize=9)
    if fname:
        fig.savefig(fname, dpi=150)
    return fig
