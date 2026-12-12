"""Fast self-checks of the TFLN mode-solve code (coarse grids, ~5 min on a desktop CPU).

    python run_checks.py

1. material frame: lab x = n_e, lab y/z = n_o; R_XCUT gives the same ε as the mpbx-example Ry
2. geometry: LN area carried by the smoothed ε matches the analytic trapezoid (to < 1 pixel)
3. the jit-compiled Newton driver reproduces mpbjax.modes.solve_k
4. group index vs finite difference  n_g = n_eff - λ dn_eff/dλ  (ε re-evaluated at λ ± δ)
5. fields are normalized to unit power, ∫ Re(E* × H)_z dA = 1
6. ModeSweep HDF5 save / load round trip
7. an unetched film (exact answer: 3-layer slab) at the production pitch/alignment
8. undercut rib (RibGeometryUndercut): make_geometry toggle and its checks, t_undercut = 0 == the
   air-clad rib, ridge / pedestal areas and indices of the smoothed ε, the undercut lowers n_eff
9. conformal cladding (RibGeometryConformalClad): multilayer slab cutoff vs slab_neff, make_geometry
   toggle, t_clad 0 / inf / unetched == RibGeometry, coat area and indices of the smoothed ε, multi
   pixels only at corners, x-mirror symmetry, thin-coat warning, n_eff ordered air < conformal <
   fully clad, HDF5 round trip
10. slot pairs (RibGeometrySlot / SlotUndercut / SlotConformalClad): 21 layouts (separate, overlapping
   or merged ridges; slab / full etch; air / planar / fully clad; trench / V-groove undercut; a coat
   lining or filling the slot; 90° walls) on even and odd Nx: smoothed ε vs an analytic material map,
   x-mirror symmetry, multi pixels only at corners, outline and cut_edges, t_gap = 0 == the single
   ridge, constructor rules, make_geometry toggle, slot warning, plot_index_map, a slot mode's Ex
   peaks in the slot, HDF5 round trip
11. suspended rib (RibGeometrySuspended, air above and below): make_geometry toggle and refusals,
   smoothed ε == the air-clad rib's above the film and air below it, LN area, x-mirror symmetry,
   outline, cutoff vs slab_neff, unetched membrane vs the analytic air | LN | air slab, n_eff below
   the rib on SiO2, TE00 / TM00 guided for partial and full etch, plot_index_map, HDF5 round trip
"""
import os
import sys
import tempfile
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                        # utils/, geometry_gen/ (HERE: tfln_modes, tfln_plots)
sys.path[:0] = [p for p in (ROOT, HERE) if p not in sys.path]
from utils.setup_jax import setup_jax

setup_jax("cpu")

import numpy as np
from mpbjax import modes as Mo

import geometry_gen.tfln_rib as R
import sim_core.tfln_modes as M

ok_all = True


def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")


# 1 -------------------------------------------------------------------------------------
for lam in (0.4, 1.55, 2.0):
    n = R.check_material_frame(lam, verbose=False)
    n_e, n_o = R.ln_indices(lam)
    check(f"material frame at {lam} µm", np.allclose(n, [n_e, n_o, n_o]), f"n_lab = {np.round(n, 6)}")
# Matsuda 2015 Sellmeier written out (the Tidy3D notebook's formula). Disabled: mpbjax's
# MgO_LiNbO3_matsuda is now the VASE-perturbed fit of the Matsuda model (mpbx commit 3ae7168,
# 2026-11-20, "Subbed in the perturbed Matsuda model"), so it no longer equals the literature formula
# (n_e 2.12708 vs 2.12941 at 1.55 µm). Re-enable it if mpbjax is switched back to the original model.
# lam = 1.55
# no = np.sqrt(4.8898 + 0.11738 / (lam ** 2 - 0.04564) - 0.02662 * lam ** 2)
# ne = np.sqrt(4.54514 + 0.096471 / (lam ** 2 - 0.043763) - 0.021502 * lam ** 2)
# check("Matsuda Sellmeier matches mpbjax MgO_LiNbO3_matsuda", np.allclose(R.ln_indices(lam), (ne, no), atol=1e-12),
#       f"(n_e, n_o) = ({ne:.6f}, {no:.6f})")

# 2 -------------------------------------------------------------------------------------
for geom in (R.RibGeometry(), R.RibGeometry(t_ln=0.6, etch_depth=0.3, w_top=1.2, sidewall_deg=65, t_clad=0.0)):
    grid = R.make_grid(6.0, 6.0, 0.025)
    d = R.RibDielectric(geom, grid).at(1.0)
    n_e, n_o = R.ln_indices(1.0)
    eps_bg = R.sio2_index(1.0) ** 2
    # ε_zz is tangential to every interface, so it is the arithmetic (volume) average
    X, Y = np.meshgrid(*R.grid_coords(grid), indexing="ij")
    below = Y < geom.y_slab + 1e-9 if geom.t_slab > 0 else np.ones_like(X, bool)
    win_slab_area = geom.t_slab * grid.Lx
    if geom.fully_clad:
        frac = (d["eps"][2, 2] - eps_bg) / (n_o ** 2 - eps_bg)
        area = frac.sum() * grid.dV
        exact = 0.5 * (geom.w_top + geom.w_base) * geom.etch_depth + win_slab_area
        check("LN area of the smoothed ε (fully clad rib)", abs(area - exact) < 2 * grid.dV,
              f"{area:.6f} vs {exact:.6f} µm² (pixel = {grid.dV:.6f})")
    else:
        # air above, oxide below: count LN as the excess over the local background
        bg = np.where(Y > geom.y0 + 1e-9, 1.0, eps_bg)
        frac = np.clip((d["eps"][2, 2] - bg) / (n_o ** 2 - bg), 0, 1)
        area = frac.sum() * grid.dV
        exact = 0.5 * (geom.w_top + geom.w_base) * geom.etch_depth + win_slab_area
        check("LN area of the smoothed ε (partial etch, air clad)", abs(area - exact) < 0.01 * exact,
              f"{area:.6f} vs {exact:.6f} µm² (interface pixels mix 3 materials, 1% tolerance)")

# 3 -------------------------------------------------------------------------------------
geom = R.RibGeometry()
grid = R.make_grid(6.0, 6.0, 0.075)                     # 80 x 80: coarse, only for these checks
diel = R.RibDielectric(geom, grid)
lam = 1.3
d = diel.at(lam)
om = 1 / lam
k_ref, ev_ref = Mo.solve_k(om, d["einv"], grid, nev=4)
k_new, ev_new, diag = M.solve_k_checked(om, d["einv"], grid, 4)
check("jit Newton driver == mpbjax.modes.solve_k", np.allclose(k_new, k_ref, rtol=0, atol=1e-10),
      f"max |Δneff| = {np.abs(k_new - k_ref).max() / om:.1e}; converged = {all(x['lobpcg_converged'] for x in diag)}")

# 4 -------------------------------------------------------------------------------------
settings = M.SolverSettings(nev=4, label_modes=False, store_fields=True, warm_start=False)
sw0, _ = M.solve_wavelength(diel, lam, settings)
dl = 2e-3
sw_p, _ = M.solve_wavelength(diel, lam + dl, settings)
sw_m, _ = M.solve_wavelength(diel, lam - dl, settings)
for j in range(2):
    ng_fd = sw0.neff[0, j] - lam * (sw_p.neff[0, j] - sw_m.neff[0, j]) / (2 * dl)
    check(f"group index vs finite difference (mode {j})", abs(ng_fd - sw0.ng[0, j]) < 2e-4,
          f"ng = {sw0.ng[0, j]:.6f}, FD = {ng_fd:.6f}")

# 5 -------------------------------------------------------------------------------------
for j in range(2):
    E = sw0.E[0, j].astype(complex)
    k = sw0.neff[0, j] * om
    ev = ev_new[j]
    H = np.asarray(Mo.h_field(k, ev, om, d["einv"], d["nng"], grid))
    E_raw = np.asarray(Mo.e_field(k, ev, d["einv"], d["nng"], grid))
    s = np.vdot(E_raw.ravel(), E.ravel()) / np.vdot(E_raw.ravel(), E_raw.ravel())   # E = s * E_raw
    Hs = H * s
    P = np.real(np.conj(E[0]) * Hs[1] - np.conj(E[1]) * Hs[0]).sum() * grid.dV
    check(f"unit-power normalization (mode {j})", abs(P - 1) < 1e-5, f"∫Sz dA = {P:.7f}")

# 7 -------------------------------------------------------------------------------------
# An unetched film is a 1-D slab with an exact answer (mpbjax.bend.slab_neff): the n_eff
# error at the production vertical pitch (12.5 nm) and alignment (1/3 pixel) should be C·dy²
# with |C| <~ 1 µm⁻² (see README section 3).
from mpbjax.bend import slab_neff
film = R.RibGeometry(etch_depth=0.0)
for lam in (0.4, 1.0, 2.0):
    g_film = R.make_grid(0.5, 6.0, 0.125, 0.0125)          # thin periodic strip: x-invariant
    f_al = R.align_to_grid(film, g_film, frac=1 / 3)
    d_f = R.RibDielectric(f_al, g_film).at(lam)
    km_f, ev_f, _ = M.solve_k_checked(1 / lam, d_f["einv"], g_film, 2, k_tol=1e-10, eig_tol=1e-10)
    n_e, n_o = R.ln_indices(lam)
    n_s = R.sio2_index(lam)
    exact = {"TE": float(slab_neff(n_e, n_s, n_s, film.t_ln, 1 / lam, pol="TE")),
             "TM": float(slab_neff(n_o, n_s, n_s, film.t_ln, 1 / lam, pol="TM"))}
    dyf = g_film.Ly / g_film.Ny
    for k, ev in zip(km_f, ev_f):
        Ef = np.asarray(Mo.e_field(k, ev, d_f["einv"], d_f["nng"], g_film))
        pol = "TE" if (abs(Ef[0]) ** 2).sum() > (abs(Ef[1]) ** 2).sum() else "TM"
        err = k * lam - exact[pol]
        check(f"flat film vs analytic slab, {pol} at {lam} µm", abs(err) < 1.2 * dyf ** 2,
              f"n_eff {k * lam:.6f} vs {exact[pol]:.6f}: error {err:+.1e} = {err / dyf ** 2:+.2f}·dy²")

# 6 -------------------------------------------------------------------------------------
with tempfile.TemporaryDirectory() as tmp:
    path = sw0.save(os.path.join(tmp, "t.h5"))
    back = M.ModeSweep.load(path)
    same = all(np.array_equal(back.data[k], sw0.data[k], equal_nan=True) if back.data[k].dtype.kind == "f"
               else np.array_equal(back.data[k], sw0.data[k]) for k in sw0.data)
    check("HDF5 round trip", same and np.array_equal(back.E, sw0.E) and back.geometry == geom
          and back.grid == grid, f"{os.path.getsize(path) / 1e6:.2f} MB")

# 8 -------------------------------------------------------------------------------------
# Undercut rib (RibGeometryUndercut): the make_geometry toggle and its checks, t_undercut = 0 is
# the air-clad full etch, the smoothed ε has the analytic ridge / pedestal, the undercut lowers n_eff.
uc = R.RibGeometryUndercut(t_ln=0.4, w_top=1.0, sidewall_deg=70, t_undercut=1.0)
kinds = [type(R.make_geometry(**p)).__name__ for p in (
    dict(t_clad=1.35), dict(t_clad=1.35, t_undercut=0), dict(t_clad=0.0, t_undercut=float("nan")),
    dict(t_clad=0.0, t_undercut=1.0))]
check("make_geometry toggle (t_undercut missing / 0 / NaN / > 0)",
      kinds == ["RibGeometry"] * 3 + ["RibGeometryUndercut"] and R.make_geometry(**uc.as_dict()) == uc, str(kinds))
bad = []
for p in (dict(t_clad=1.35), dict(t_clad=np.inf), dict(etch_depth=0.3), dict(t_undercut=-0.1),
          dict(t_undercut=np.inf)):
    try:
        R.make_geometry(**dict(dict(t_ln=0.4, t_clad=0.0, t_undercut=1.0), **p))
        bad.append(p)
    except ValueError:
        pass
check("RibGeometryUndercut rejects a cladding, a slab, t_undercut < 0 / inf", not bad, f"accepted: {bad}")
a, b = (R.make_geometry(t_ln=0.6, w_top=1.0, t_undercut=t) for t in (1.0, 0))
check("t_undercut 1 -> 0 changes only the oxide etch; replace(t_ln=...) keeps the full etch",
      (a.etch_depth, a.t_clad) == (b.etch_depth, b.t_clad) == (0.6, 0.0) and uc.replace(t_ln=0.5).etch_depth == 0.5,
      f"{type(a).__name__} vs {type(b).__name__}: etch {b.etch_depth}, t_clad {b.t_clad}")

grid = R.make_grid(6.0, 6.0, 0.025)
d0 = R.RibDielectric(R.RibGeometryUndercut(t_ln=0.4, w_top=1.0, sidewall_deg=70, t_undercut=0.0), grid).at(1.0)
d1 = R.RibDielectric(R.RibGeometry(t_ln=0.4, etch_depth=0.4, w_top=1.0, sidewall_deg=70, t_clad=0.0), grid).at(1.0)
check("t_undercut = 0 gives exactly the air-clad fully etched rib", np.array_equal(d0["eps"], d1["eps"]))

ga = R.align_to_grid(uc, grid, frac=1 / 3)                # production-like: interfaces 1/3 px off centres
d = R.RibDielectric(ga, grid).at(1.0)
xs, ys = R.grid_coords(grid)
dx, dy = grid.Lx / grid.Nx, grid.Ly / grid.Ny
n_e, n_o = R.ln_indices(1.0)
e_s = R.sio2_index(1.0) ** 2
ezz = d["eps"][2, 2]                    # tangential to every interface: the area-weighted mean
for name, lo, hi, e_in, w_of_y in (
        ("LN ridge", ga.y0, ga.y_top, n_o ** 2,
         lambda y: ga.w_base + (ga.w_top - ga.w_base) * (y - ga.y0) / ga.t_ln),
        ("SiO2 pedestal", ga.y_sub, ga.y0, e_s,
         lambda y: ga.w_base + (ga.w_pedestal - ga.w_base) * (ga.y0 - y) / ga.t_undercut)):
    rows = np.flatnonzero((ys - dy / 2 > lo + 1e-9) & (ys + dy / 2 < hi - 1e-9))   # rows fully inside
    y_a, y_b = ys[rows[0]] - dy / 2, ys[rows[-1]] + dy / 2
    area = ((ezz[:, rows] - 1.0) / (e_in - 1.0)).sum() * dx * dy                   # air around it
    exact = 0.5 * (w_of_y(y_a) + w_of_y(y_b)) * (y_b - y_a)
    check(f"undercut rib: {name} area of the smoothed ε", abs(area - exact) < 1e-3 * dx * dy * len(rows),
          f"{area:.6f} vs {exact:.6f} µm² over {len(rows)} rows")


def n_at(x, y, comp):
    return float(np.sqrt(d["eps"][comp, comp][np.argmin(np.abs(xs - x)), np.argmin(np.abs(ys - y))]))


y_mid_ped = 0.5 * (ga.y0 + ga.y_sub)
pts = {"LN n_xx = n_e": (n_at(0, 0.5 * (ga.y0 + ga.y_top), 0), n_e),
       "LN n_yy = n_o": (n_at(0, 0.5 * (ga.y0 + ga.y_top), 1), n_o),
       "pedestal = n_SiO2": (n_at(0, y_mid_ped, 0), np.sqrt(e_s)),
       "air beside the pedestal": (n_at(0.5 * ga.w_pedestal + 0.3, y_mid_ped, 0), 1.0),
       "air beside the ridge": (n_at(0.5 * ga.w_base + 0.3, 0.5 * (ga.y0 + ga.y_top), 0), 1.0),
       "substrate = n_SiO2": (n_at(2.5, ga.y_sub - 0.3, 0), np.sqrt(e_s))}
check("undercut rib: index at sample points", all(abs(a - b) < 1e-12 for a, b in pts.values()),
      "; ".join(f"{k}: {a:.4f}" for k, (a, b) in pts.items()))

grid = R.make_grid(6.0, 6.0, 0.05)
st = M.SolverSettings(nev=4, label_modes=False, store_fields=True, warm_start=False)
neff = {}
for t_uc in (0.0, 1.0):
    g = R.make_geometry(t_ln=0.4, etch_depth=0.4, w_top=1.0, sidewall_deg=70, t_clad=0.0, t_undercut=t_uc)
    sw_u, _ = M.solve_wavelength(R.RibDielectric(R.align_to_grid(g, grid, frac=1 / 3, warn=False), grid), 1.55, st)
    pick = {p: int(np.flatnonzero((sw_u.te_frac[0] >= 0.5) == (p == "TE"))[0]) for p in ("TE", "TM")}
    neff[t_uc] = {p: float(sw_u.neff[0, j]) for p, j in pick.items()}
    ok = all(sw_u.guided[0, j] and sw_u.converged[0, j] for j in pick.values())
    check(f"{type(g).__name__} t_undercut = {t_uc}: TE00 / TM00 guided + converged at 1.55 µm", ok,
          f"n_eff TE {neff[t_uc]['TE']:.5f}, TM {neff[t_uc]['TM']:.5f} (cutoff {sw_u.n_cutoff[0]:.4f})")
check("the undercut (SiO2 -> air beside the pedestal) lowers n_eff", all(neff[1.0][p] < neff[0.0][p] for p in "TE TM".split()),
      f"Δn_eff TE {neff[1.0]['TE'] - neff[0.0]['TE']:+.5f}, TM {neff[1.0]['TM'] - neff[0.0]['TM']:+.5f}")
with tempfile.TemporaryDirectory() as tmp:
    back = M.ModeSweep.load(sw_u.save(os.path.join(tmp, "u.h5")))
    check("undercut rib: HDF5 round trip keeps the geometry", back.geometry == sw_u.geometry
          and isinstance(back.geometry, R.RibGeometryUndercut), back.geometry.describe()[:60])

# 9 -------------------------------------------------------------------------------------
# Conformal cladding (RibGeometryConformalClad): SiO2 t_clad thick on every LN face, air above.
# Multilayer slab cutoff: one layer == mpbjax slab_neff; the 4-layer stack's limits.
n_s = R.sio2_index(1.55)
n_e, n_o = R.ln_indices(1.55)
errs = [abs(R.layered_slab_neff([n_c], [t], n_s, n_a, 1 / lam, pol=p) - float(slab_neff(n_c, n_s, n_a, t, 1 / lam, pol=p)))
        for lam in (0.6, 1.55, 2.0) for t in (0.1, 0.2, 0.6) for n_a in (1.0, n_s)
        for p, n_c in (("TE", n_e), ("TM", n_o))]
check("layered_slab_neff, one layer == mpbjax slab_neff (TE / TM, air / SiO2 above)", max(errs) < 1e-10,
      f"max |Δ| = {max(errs):.1e} over {len(errs)} cases")
lim = {p: (R.layered_slab_neff([n_c, n_s], [0.2, 0.0], n_s, 1.0, 1 / 1.55, pol=p),
           float(slab_neff(n_c, n_s, 1.0, 0.2, 1 / 1.55, pol=p)),
           R.layered_slab_neff([n_c, n_s], [0.2, 1e3], n_s, 1.0, 1 / 1.55, pol=p),   # (cosh would overflow)
           float(slab_neff(n_c, n_s, n_s, 0.2, 1 / 1.55, pol=p)),
           R.layered_slab_neff([n_c, n_s], [0.2, 0.2], n_s, 1.0, 1 / 1.55, pol=p))
       for p, n_c in (("TE", n_e), ("TM", n_o))}
check("4-layer slab: t_clad 0 -> air-clad slab, 1 mm -> SiO2-clad slab, 0.2 µm in between",
      all(abs(a - b) < 1e-10 and abs(c - d) < 1e-10 and b < e < d for a, b, c, d, e in lim.values()),
      "; ".join(f"{p}: {v[1]:.5f} < {v[4]:.5f} < {v[3]:.5f}" for p, v in lim.items()))

cc = R.RibGeometryConformalClad(t_ln=0.6, etch_depth=0.4, w_top=1.2, sidewall_deg=70, t_clad=0.2)
kinds = [type(R.make_geometry(**p)).__name__ for p in (
    dict(t_clad=0.2, conformal_clad=True), dict(t_clad=0.2, conformal_clad=np.True_),
    dict(t_clad=0.2, conformal_clad=1.0), dict(t_clad=0.2, conformal_clad="true"),
    dict(t_clad=0.2, conformal_clad=False), dict(t_clad=0.2, conformal_clad=float("nan")),
    dict(t_clad=0.2, conformal_clad=None), dict(t_clad=0.2, conformal_clad="False"),
    dict(t_clad=0.2, conformal_clad="0"), dict(t_clad=0.2, conformal_clad=True, t_undercut=0.0))]
rt = R.make_geometry(**cc.as_dict())
via_np = R.make_geometry(t_clad=0.2, conformal_clad=np.True_)
check("make_geometry toggle (true / np.True_ / 1 / 'true' | False / NaN / None / 'False' / '0' | with t_undercut 0)",
      kinds == ["RibGeometryConformalClad"] * 4 + ["RibGeometry"] * 5 + ["RibGeometryConformalClad"]
      and rt == cc and type(rt) is R.RibGeometryConformalClad
      and type(via_np.as_dict()["conformal_clad"]) is bool and R.RibGeometry(t_clad=0.2) != via_np,
      str(kinds))
bad = []
for mk in (lambda: R.make_geometry(t_ln=0.4, t_clad=0.0, conformal_clad=True, t_undercut=1.0),
           lambda: R.RibGeometryConformalClad(conformal_clad=False),
           lambda: R.RibGeometryConformalClad(conformal_clad=float("nan")),
           lambda: R.RibGeometryConformalClad(t_clad=-0.1),
           lambda: R.make_geometry(conformal_clad="maybe")):
    try:
        mk()
        bad.append(mk)
    except ValueError:
        pass
check("RibGeometryConformalClad rejects t_undercut > 0, conformal_clad False / NaN, t_clad < 0, a bad toggle",
      not bad, f"{len(bad)} accepted")

grid = R.make_grid(6.0, 6.0, 0.025)
same = []
for kw in (dict(t_clad=0.0), dict(t_clad=np.inf), dict(etch_depth=0.0, t_clad=0.3)):
    base = dict(t_ln=0.6, etch_depth=0.4, w_top=1.2, sidewall_deg=70)
    base.update(kw)
    dc = R.RibDielectric(R.RibGeometryConformalClad(**base), grid).at(1.0)["eps"]
    dp = R.RibDielectric(R.RibGeometry(**base), grid).at(1.0)["eps"]
    same.append(np.array_equal(dc, dp))
check("conformal t_clad = 0 / inf / unetched film give exactly RibGeometry's ε", all(same), str(same))

for name, gc in (("partial etch", cc), ("full etch", cc.replace(etch_depth=0.6)),
                 ("vertical walls", cc.replace(sidewall_deg=90.0, t_clad=0.15)),
                 ("t_clad > etch depth", cc.replace(t_clad=0.5))):
    ga = R.align_to_grid(gc, grid, frac=1 / 3, warn=False)
    diel_c = R.RibDielectric(ga, grid)
    d = diel_c.at(1.0)
    xs, ys = R.grid_coords(grid)
    dx, dy = grid.Lx / grid.Nx, grid.Ly / grid.Ny
    e_s = R.sio2_index(1.0) ** 2
    n_e1, n_o1 = R.ln_indices(1.0)
    ezz = d["eps"][2, 2]                # tangential to every interface: the area-weighted mean
    # rows strictly between the coat's surface beside the ridge and its top: LN (ridge, up to
    # y_top), SiO2 (coat) and air only; the coat's outer width is linear in y.
    rows = np.flatnonzero((ys - dy / 2 > ga.y_clad_slab + 1e-9) & (ys + dy / 2 < ga.y_clad_top - 1e-9))
    y_a, y_b = ys[rows[0]] - dy / 2, ys[rows[-1]] + dy / 2

    def w_ln(y):
        return np.clip(ga.w_base + (ga.w_top - ga.w_base) * (y - ga.y_slab) / ga.etch_depth, 0, None) * (y < ga.y_top)

    yy = np.linspace(y_a, y_b, 20001)
    w_sh = 2 * ga.shell_half_width(yy)
    exact = np.trapezoid((n_o1 ** 2 - 1) * w_ln(yy) + (e_s - 1) * (w_sh - w_ln(yy)), yy)
    got = ((ezz[:, rows] - 1.0).sum()) * dx * dy
    n_multi = int((np.asarray(diel_c.plan.kind) == 3).sum())
    n_corner = 2 * ((ga.t_slab > 0) + 1)    # ridge-base corners (if a slab) + the coat's two top corners
    check(f"conformal ({name}): ε_zz-weighted LN + coat area over {len(rows)} rows; multi pixels only at corners",
          abs(got - exact) < 2e-3 * exact and n_multi <= n_corner,
          f"{got:.6f} vs {exact:.6f} µm²; {n_multi} multi pixels (<= {n_corner})")

ga = R.align_to_grid(cc, grid, frac=1 / 3, warn=False)
d = R.RibDielectric(ga, grid).at(1.0)
xs, ys = R.grid_coords(grid)
n_e1, n_o1 = R.ln_indices(1.0)
n_s1 = R.sio2_index(1.0)
th = np.radians(ga.sidewall_deg)
y_side = 0.5 * (ga.y_clad_slab + ga.y_top)
x_ln_side = 0.5 * ga.w_base - (y_side - ga.y_slab) / np.tan(th)
pts = {"LN n_xx = n_e": (n_at(0, 0.5 * (ga.y0 + ga.y_top), 0), n_e1),
       "coat on top": (n_at(0, ga.y_top + 0.5 * ga.t_clad, 0), n_s1),
       "coat on the sidewall": (n_at(x_ln_side + 0.5 * ga.t_clad / np.sin(th), y_side, 0), n_s1),
       "coat on the slab": (n_at(2.5, ga.y_slab + 0.5 * ga.t_clad, 0), n_s1),
       "air above the coat": (n_at(0, ga.y_clad_top + 0.2, 0), 1.0),
       "air beside the coat": (n_at(ga.shell_half_width(y_side) + 0.2, y_side, 0), 1.0)}
check("conformal: index at sample points", all(abs(a - b) < 1e-12 for a, b in pts.values()),
      "; ".join(f"{k}: {a:.4f}" for k, (a, b) in pts.items()))
# x-mirror symmetry of the smoothed ε, incl. 90° walls with the corners on the pixel lattice (a
# 45° SiO2 seam through pixel corners used to make it round-off dependent). Mirror of pixel i: N - i.
asym = []
for gc, dd, frac in ((cc, 0.025, 1 / 3), (cc.replace(sidewall_deg=90.0), 0.05, 0.0),
                     (cc.replace(sidewall_deg=90.0, t_clad=0.5), 0.05, 0.0)):
    g_m = R.make_grid(4.0, 4.0, dd)
    e_m = R.RibDielectric(R.align_to_grid(gc, g_m, frac=frac, warn=False), g_m).at(1.0)["eps"]
    mir = (g_m.Nx - np.arange(g_m.Nx)) % g_m.Nx
    asym.append(max(float(np.abs(e_m[i, i] - e_m[i, i][mir]).max()) for i in range(3)))
check("conformal: smoothed ε is x-mirror symmetric (70°; 90° with lattice-aligned corners)",
      max(asym) < 1e-12, f"max |Δε| = {max(asym):.1e}")
# the sidewall-coat resolution warning: t_clad between dy and dx·sinθ + dy·cosθ
g_w = R.make_grid(4.0, 3.0, 0.025, 0.0125)                    # production-like dx > dy
with warnings.catch_warnings(record=True) as w_thin:
    warnings.simplefilter("always")
    R.RibDielectric(cc.replace(t_clad=0.02), g_w)
with warnings.catch_warnings(record=True) as w_ok:
    warnings.simplefilter("always")
    R.RibDielectric(cc.replace(t_clad=0.05), g_w)
check("conformal: warns when the coat is thinner than a pixel along the sidewall normal",
      any("sidewall normal" in str(x.message) for x in w_thin) and not w_ok,
      f"{len(w_thin)} warning(s) at t_clad = 0.02 µm, {len(w_ok)} at 0.05 µm")

grid = R.make_grid(6.0, 6.0, 0.05)
neff = {}
for label, g in (("air", R.RibGeometry(t_ln=0.6, etch_depth=0.4, w_top=1.2, sidewall_deg=70, t_clad=0.0)),
                 ("conformal", cc),
                 ("fully clad", R.RibGeometry(t_ln=0.6, etch_depth=0.4, w_top=1.2, sidewall_deg=70, t_clad=np.inf))):
    sw_c, _ = M.solve_wavelength(R.RibDielectric(R.align_to_grid(g, grid, frac=1 / 3, warn=False), grid), 1.55, st)
    pick = {p: int(np.flatnonzero((sw_c.te_frac[0] >= 0.5) == (p == "TE"))[0]) for p in ("TE", "TM")}
    neff[label] = {p: float(sw_c.neff[0, j]) for p, j in pick.items()}
    if label == "conformal":
        ok = all(sw_c.guided[0, j] and sw_c.converged[0, j] for j in pick.values())
        check("conformal: TE00 / TM00 guided + converged at 1.55 µm", ok,
              f"n_eff TE {neff[label]['TE']:.5f}, TM {neff[label]['TM']:.5f} (cutoff {sw_c.n_cutoff[0]:.4f})")
        with tempfile.TemporaryDirectory() as tmp:
            back = M.ModeSweep.load(sw_c.save(os.path.join(tmp, "c.h5")))
            check("conformal: HDF5 round trip keeps the geometry", back.geometry == sw_c.geometry
                  and isinstance(back.geometry, R.RibGeometryConformalClad), back.geometry.describe()[:60])
check("n_eff: air clad < conformal SiO2 < fully clad (SiO2 replacing air raises it)",
      all(neff["air"][p] < neff["conformal"][p] < neff["fully clad"][p] for p in ("TE", "TM")),
      "; ".join(f"{p}: {neff['air'][p]:.5f} < {neff['conformal'][p]:.5f} < {neff['fully clad'][p]:.5f}"
                for p in ("TE", "TM")))

# 10 ------------------------------------------------------------------------------------
# Slot pairs (RibGeometrySlot, RibGeometrySlotUndercut, RibGeometrySlotConformalClad): two ridges
# t_gap apart, center to center. The smoothed ε is checked against an analytic material map written
# here from the geometry's definition (not from its mpbx shapes).
import json
import math

import matplotlib
matplotlib.use("Agg")                   # (only the plot_index_map smoke test below draws)
import matplotlib.pyplot as plt

I_LN, I_SIO2, I_AIR = 0, 1, 2


def slot_material(g, X, Y):
    """Analytic material (0 LN, 1 SiO2, 2 air) of a slot-pair geometry at points (X, Y)."""
    th = math.radians(g.sidewall_deg)
    cot = 0.0 if g.sidewall_deg >= 90 else 1.0 / math.tan(th)
    c = 0.5 * g.t_gap

    def pair(y_b, h, w_b):              # the two trapezoids (base w_b at y_b, height h) at x = ±c
        hw = 0.5 * w_b - (Y - y_b) * cot
        return (Y >= y_b) & (Y <= y_b + h) & ((np.abs(X - c) <= hw) | (np.abs(X + c) <= hw))

    etch = g.etch_depth
    y0, t_slab = g.y0, g.t_ln - etch
    y_slab = y0 + t_slab
    w_base = g.w_top + 2 * etch * cot
    ln = (Y >= y0) & (Y <= y_slab) & (t_slab > 0)
    if etch > 0:
        ln |= pair(y_slab, etch, w_base)
    if isinstance(g, R.RibGeometrySlotUndercut):
        hp = 0.5 * w_base + (y0 - Y) * cot
        sio2 = (Y <= y0 - g.t_undercut) | ((Y <= y0) & ((np.abs(X - c) <= hp) | (np.abs(X + c) <= hp)))
    elif isinstance(g, R.RibGeometrySlotConformalClad) and etch > 0 and 0 < g.t_clad < np.inf:
        t = g.t_clad
        w_cb = w_base + 2 * t * math.tan(0.5 * th)      # the mitered outer trapezoid of one ridge's coat
        sio2 = (Y <= y_slab + t) | pair(y_slab + t, etch, w_cb)
    elif np.isinf(g.t_clad):
        sio2 = np.ones_like(ln)
    else:
        sio2 = Y <= (y0 + g.t_ln + g.t_clad if g.t_clad > 0 else y0)
    return np.where(ln, I_LN, np.where(sio2, I_SIO2, I_AIR))


def lattice(grid, ss, corners):
    """Sub-pixel points of every pixel, (X, Y) of shape (Nx, Ny, k, k): the (ss+1)² lattice through
    its corners (``corners``), or the ss² sub-pixel centers."""
    xs, ys = R.grid_coords(grid)
    dx, dy = grid.Lx / grid.Nx, grid.Ly / grid.Ny
    o = np.linspace(-0.5, 0.5, ss + 1) if corners else (np.arange(ss) + 0.5) / ss - 0.5
    return np.broadcast_arrays(xs[:, None, None, None] + o[None, None, :, None] * dx,
                               ys[None, :, None, None] + o[None, None, None, :] * dy)


lam_s = 1.55
n_e_s, n_o_s = R.ln_indices(lam_s)
ezz_mat = np.array([n_o_s ** 2, R.sio2_index(lam_s) ** 2, 1.0])         # ε_zz of LN (lab z = crystal Y), SiO2, air
th70 = math.radians(70.0)
wb2, wb4 = 0.4 + 2 * 0.2 / math.tan(th70), 0.4 + 2 * 0.4 / math.tan(th70)   # w_base: etch 0.2 / 0.4, 70°
P2 = dict(t_ln=0.4, etch_depth=0.2, w_top=0.4, sidewall_deg=70.0)       # the example plots' ridges
P4 = dict(t_ln=0.4, etch_depth=0.4, w_top=0.4, sidewall_deg=70.0)
CC = dict(P2, t_clad=0.03)
wcb, wct = wb2 + 0.06 * math.tan(0.5 * th70), 0.4 + 0.06 * math.tan(0.5 * th70)
slot_cases = [
    ("Slot split, slab, planar SiO2", R.RibGeometrySlot(**P2, t_clad=0.4, t_gap=wb2 + 0.2), "split"),
    ("Slot notch, slab, air", R.RibGeometrySlot(**P2, t_clad=0.0, t_gap=0.5 * (0.4 + wb2)), "notch"),
    ("Slot touching bases, slab, air", R.RibGeometrySlot(**P2, t_clad=0.0, t_gap=wb2), "notch"),
    ("Slot merged, slab, fully clad", R.RibGeometrySlot(**P2, t_clad=np.inf, t_gap=0.3), "merged"),
    ("Slot split, full etch, planar SiO2", R.RibGeometrySlot(**P4, t_clad=0.3, t_gap=wb4 + 0.15), "split"),
    ("Slot notch, full etch, air", R.RibGeometrySlot(**P4, t_clad=0.0, t_gap=0.55), "notch"),
    ("Slot notch, full etch, fully clad", R.RibGeometrySlot(**P4, t_clad=np.inf, t_gap=0.55), "notch"),
    ("Slot split, 90° walls, air", R.RibGeometrySlot(t_ln=0.4, etch_depth=0.25, w_top=0.4, sidewall_deg=90.0,
                                                    t_clad=0.0, t_gap=0.613), "split"),
    ("Slot unetched film", R.RibGeometrySlot(t_ln=0.4, etch_depth=0.0, w_top=0.4, t_clad=0.3, t_gap=0.7), "film"),
    ("SlotUndercut trench", R.RibGeometrySlotUndercut(**P4, t_undercut=0.05, t_gap=wb4 + 0.2), "split"),
    ("SlotUndercut V groove (t_undercut_max)",
     R.RibGeometrySlotUndercut(**P4, t_undercut=0.1 * math.tan(th70), t_gap=wb4 + 0.2), "split"),
    ("SlotUndercut 90° walls, deep", R.RibGeometrySlotUndercut(t_ln=0.4, w_top=0.4, sidewall_deg=90.0,
                                                              t_undercut=0.5, t_gap=0.613), "split"),
    ("SlotUndercut t_undercut = 0", R.RibGeometrySlotUndercut(**P4, t_undercut=0.0, t_gap=wb4 + 0.2), "split"),
    ("SlotCC split, slot air trapezoid", R.RibGeometrySlotConformalClad(**CC, t_gap=wb2 + 0.2), "split"),
    ("SlotCC split, slot air triangle", R.RibGeometrySlotConformalClad(**CC, t_gap=0.5 * (wb2 + wcb)), "split"),
    ("SlotCC notch, slot air triangle", R.RibGeometrySlotConformalClad(**CC, t_gap=0.5 * (wct + wb2)), "notch"),
    ("SlotCC notch, coat fills the slot", R.RibGeometrySlotConformalClad(**CC, t_gap=0.5 * (0.4 + wct)), "notch"),
    ("SlotCC split, coat fills the slot", R.RibGeometrySlotConformalClad(**dict(P2, t_clad=0.25),
                                                                         t_gap=wb2 + 0.05), "split"),
    ("SlotCC merged", R.RibGeometrySlotConformalClad(**CC, t_gap=0.3), "merged"),
    ("SlotCC full etch, slot air", R.RibGeometrySlotConformalClad(**P4, t_clad=0.03, t_gap=wb4 + 0.2), "split"),
    ("SlotCC 90° walls", R.RibGeometrySlotConformalClad(t_ln=0.4, etch_depth=0.25, w_top=0.4, sidewall_deg=90.0,
                                                        t_clad=0.03, t_gap=0.613), "split"),
]
layouts = [(name, g.ridge_layout, want) for name, g, want in slot_cases if g.ridge_layout != want]
check("slot pairs: ridge_layout of the test cases (split / notch / merged / film)", not layouts, str(layouts))
cc_air = {name: g._slot_air() is not None for name, g, _ in slot_cases if "SlotCC" in name}
check("SlotCC: air left in the slot exactly where expected",
      cc_air == {"SlotCC split, slot air trapezoid": True, "SlotCC split, slot air triangle": True,
                 "SlotCC notch, slot air triangle": True, "SlotCC notch, coat fills the slot": False,
                 "SlotCC split, coat fills the slot": False, "SlotCC merged": False,
                 "SlotCC full etch, slot air": True, "SlotCC 90° walls": True}, str(cc_air))

# Each case on an even- and an odd-Nx grid (the parity solves need odd Nx), interfaces 1/3 px off
# pixel centers. (90° walls exactly ON a pixel-corner line are classified by round-off, for a single
# RibGeometry as well, so the 90° cases keep their walls off the lattice.)
grids = {"even Nx": R.make_grid(2.4, 1.6, 0.01), "odd Nx": R.make_grid(2.41, 1.6, 0.01, odd_x=True)}
res = []
for name, gc, _ in slot_cases:
    for gname, grid in grids.items():
        ga = R.align_to_grid(gc, grid, frac=1 / 3, warn=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            diel_s = R.RibDielectric(ga, grid)
        eps_s = np.asarray(diel_s.at(lam_s)["eps"])
        ezz_s = eps_s[2, 2]
        xs, ys = R.grid_coords(grid)
        dx, dy = grid.Lx / grid.Nx, grid.Ly / grid.Ny
        # (a) a pixel whose corners and 9x9 sub-lattice are all one material must hold exactly its ε
        m = slot_material(ga, *lattice(grid, 8, True))
        uniform = (m == m[..., :1, :1]).all(axis=(2, 3))
        bad_u = int((np.abs(ezz_s - ezz_mat[m[..., 0, 0]]) > 1e-9)[uniform].sum())
        # (b) ε_zz (tangential to every interface: the area average) integrated vs a 16x16 supersampling
        e_ss = ezz_mat[slot_material(ga, *lattice(grid, 16, False))].mean(axis=(2, 3))
        rel = abs((ezz_s - e_ss).sum()) / (e_ss - 1).sum()
        # (c) x-mirror symmetry; (d) 3-shape ("multi", corner-averaged) pixels only at outline vertices
        mir = (grid.Nx - np.arange(grid.Nx)) % grid.Nx                  # pixel of -x (periodic window)
        sgn = np.array([-1.0, 1.0, 1.0])                                # ε_ij(-x) = s_i s_j ε_ij(x)
        asym = max(float(np.abs(eps_s[i, j] - sgn[i] * sgn[j] * eps_s[i, j][mir]).max())
                   for i in range(3) for j in range(3))
        kind = np.asarray(diel_s.plan.kind).reshape(grid.Nx, grid.Ny)
        iv, jv = np.nonzero(kind == 3)
        lines = ga.outline((xs[0], xs[-1]))
        verts = np.concatenate([np.stack([x, y], 1) for x, y in lines])
        if ga.t_slab == 0 and ga.t_clad > 0 and not getattr(ga, "has_shell", False):   # RibGeometry's reference
            lines = [(x, y) for x, y in lines if not (len(x) == 2 and x[0] == xs[0] and x[1] == xs[-1])]  # line y0
        far = [(xs[i], ys[j]) for i, j in zip(iv, jv)
               if np.min(np.hypot(verts[:, 0] - xs[i], verts[:, 1] - ys[j])) > 1.5 * max(dx, dy)]
        # (e) the outline: vertices and segment midpoints on a material boundary (two materials within 0.1 nm)
        pts = np.concatenate([np.concatenate([np.stack([x, y], 1), 0.5 * (np.stack([x, y], 1)[1:] + np.stack([x, y], 1)[:-1])])
                              for x, y in lines])
        ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        probe = slot_material(ga, pts[:, :1] + 1e-4 * np.cos(ang), pts[:, 1:] + 1e-4 * np.sin(ang))
        off_line = int((probe.min(1) == probe.max(1)).sum())
        # (f) cut_edges: the material changes along horizontal lines at 7 heights
        xf = np.linspace(xs[0], xs[-1], 200001)
        bad_cut = []
        for yc in np.linspace(ga.y_sub - 0.03, (ga.y_clad_top if 0 < ga.t_clad < np.inf else ga.y_top) + 0.03, 7)[1:-1]:
            mm = slot_material(ga, xf, np.full_like(xf, yc))
            got, want = np.array(ga.cut_edges(yc)), xf[np.flatnonzero(mm[1:] != mm[:-1])]
            if len(got) != len(want) or (len(got) and np.abs(got - want).max() > 2 * (xf[1] - xf[0])):
                bad_cut.append((round(float(yc), 4), np.round(got, 4).tolist(), np.round(want, 4).tolist()))
        res.append(dict(name=name, grid=gname, bad_u=bad_u, rel=rel, asym=asym, multi=len(iv), far=far,
                        off_line=off_line, bad_cut=bad_cut))
        print(f"   {name:40s} {gname:7s} non-matching uniform px {bad_u}, ∫ε_zz rel {rel:.1e}, mirror {asym:.1e}, "
              f"multi {len(iv)} ({len(far)} off corners), outline pts off boundary {off_line}, cut mismatches {len(bad_cut)}")
check("slot pairs: every pixel the analytic map holds one material in has exactly its ε (21 cases x even / odd Nx)",
      all(r["bad_u"] == 0 for r in res), str([(r["name"], r["grid"], r["bad_u"]) for r in res if r["bad_u"]]))
check("slot pairs: ∫ε_zz matches a 16x16 supersampling of the analytic geometry (rel < 1e-3)",
      max(r["rel"] for r in res) < 1e-3, f"max rel {max(r['rel'] for r in res):.1e}")
check("slot pairs: smoothed ε is x-mirror symmetric, all tensor components (even and odd Nx)",
      max(r["asym"] for r in res) < 1e-12,
      f"max |Δε| = {max(r['asym'] for r in res):.1e}")
check("slot pairs: multi pixels only at geometry corners (outline vertices)", not any(r["far"] for r in res),
      f"max {max(r['multi'] for r in res)} multi px; off corners: {[(r['name'], r['far']) for r in res if r['far']]}")
check("slot pairs: outline() vertices / midpoints all on material boundaries", not any(r["off_line"] for r in res),
      str([(r["name"], r["off_line"]) for r in res if r["off_line"]]))
check("slot pairs: cut_edges() == the material changes along horizontal cuts", not any(r["bad_cut"] for r in res),
      str([(r["name"], r["bad_cut"][:1]) for r in res if r["bad_cut"]])[:400])

# The single-ridge limits: t_gap = 0 is exactly the parent class's ε; a SlotConformalClad without a
# shell is exactly the RibGeometrySlot with that t_clad.
grid = R.make_grid(2.4, 1.6, 0.01)
same = []
for a, b in ((R.RibGeometrySlot(**P2, t_clad=0.4, t_gap=0.0), R.RibGeometry(**P2, t_clad=0.4)),
             (R.RibGeometrySlot(**P4, t_clad=0.0, t_gap=0.0), R.RibGeometry(**P4, t_clad=0.0)),
             (R.RibGeometrySlot(**P2, t_clad=np.inf, t_gap=0.0), R.RibGeometry(**P2, t_clad=np.inf)),
             (R.RibGeometrySlotConformalClad(**CC, t_gap=0.0), R.RibGeometryConformalClad(**CC)),
             (R.RibGeometrySlotConformalClad(**dict(P2, t_clad=0.0), t_gap=0.8), R.RibGeometrySlot(**P2, t_clad=0.0, t_gap=0.8)),
             (R.RibGeometrySlotConformalClad(**dict(P2, t_clad=np.inf), t_gap=0.8), R.RibGeometrySlot(**P2, t_clad=np.inf, t_gap=0.8))):
    same.append(np.array_equal(R.RibDielectric(a, grid).at(1.0)["eps"], R.RibDielectric(b, grid).at(1.0)["eps"]))
check("slot pairs: t_gap = 0 == the single ridge (Slot, SlotConformalClad); no coat == RibGeometrySlot (bit-exact ε)",
      all(same), str(same))

# Constructor rules and the make_geometry toggle
bad = []
for label, mk in (("t_gap < 0", lambda: R.RibGeometrySlot(t_gap=-0.1)),
                  ("t_gap inf", lambda: R.RibGeometrySlot(t_gap=np.inf)),
                  ("t_gap NaN", lambda: R.RibGeometrySlot(t_gap=np.nan)),
                  ("undercut, bases touch", lambda: R.RibGeometrySlotUndercut(**P4, t_undercut=0.0, t_gap=wb4)),
                  ("undercut, ridges overlap", lambda: R.RibGeometrySlotUndercut(**P4, t_undercut=0.0, t_gap=0.5)),
                  ("undercut, 90° walls 0.5 pm apart", lambda: R.RibGeometrySlotUndercut(
                      t_ln=0.4, w_top=0.4, sidewall_deg=90.0, t_undercut=0.1, t_gap=0.4000005)),
                  ("undercut past the V", lambda: R.RibGeometrySlotUndercut(**P4, t_undercut=0.1 * math.tan(th70) + 1e-6,
                                                                            t_gap=wb4 + 0.2)),
                  ("undercut with a slab", lambda: R.RibGeometrySlotUndercut(**P2, t_undercut=0.01, t_gap=1.0)),
                  ("undercut with a cladding", lambda: R.RibGeometrySlotUndercut(**P4, t_clad=0.1, t_undercut=0.01, t_gap=1.0)),
                  ("coat t_clad < 0", lambda: R.RibGeometrySlotConformalClad(t_clad=-0.1, t_gap=1.0)),
                  ("make_geometry t_gap 'wide'", lambda: R.make_geometry(t_gap="wide"))):
    try:
        mk()
        bad.append(label)
    except ValueError:
        pass
try:
    R.RibGeometrySlot()
    bad.append("t_gap missing")
except TypeError:
    pass
lim = R.RibGeometrySlotUndercut(**P4, t_undercut=0.0, t_gap=wb4 + 0.2).t_undercut_max
ok_lim = (abs(lim - 0.1 * math.tan(th70)) < 1e-12
          and R.RibGeometrySlotUndercut(**P4, t_undercut=lim, t_gap=wb4 + 0.2).w_groove_bottom < 1e-12
          and R.RibGeometrySlotUndercut(t_ln=0.4, w_top=0.4, sidewall_deg=90.0, t_undercut=5.0, t_gap=0.41).t_undercut_max == np.inf)
check("slot pairs reject t_gap < 0 / inf / NaN / missing, intersecting or touching undercut ridges, an undercut past "
      "the V groove, a slab or cladding under an undercut, t_clad < 0; accept t_undercut_max exactly and 90° walls",
      not bad and ok_lim, f"accepted: {bad}; t_undercut_max = {lim:.6f} µm")
base = dict(t_ln=0.4, w_top=0.4, sidewall_deg=70.0)
kinds = [type(R.make_geometry(**dict(base, **p))).__name__ for p in (
    dict(t_gap=0.9), dict(t_gap=0.9, t_clad=0.0, t_undercut=0.05), dict(t_gap=0.9, t_clad=0.05, conformal_clad=True),
    dict(t_gap="0.9"), dict(t_gap=b"0.9"), dict(t_gap=0), dict(t_gap=None), dict(t_gap=float("nan")), dict(t_gap=""),
    dict(t_gap=0.9, t_clad=0.0, t_undercut=0), dict(t_gap=0, t_clad=0.0, t_undercut=0.05))]
want = (["RibGeometrySlot", "RibGeometrySlotUndercut", "RibGeometrySlotConformalClad", "RibGeometrySlot",
         "RibGeometrySlot"] + ["RibGeometry"] * 4 + ["RibGeometrySlot", "RibGeometryUndercut"])
rt_ok = all(type(R.make_geometry(**json.loads(json.dumps(g.as_dict())))) is type(g)
            and R.make_geometry(**json.loads(json.dumps(g.as_dict()))) == g
            for _, g, _ in slot_cases if getattr(g, "t_undercut", 1) > 0)       # (t_undercut = 0: a RibGeometrySlot)
check("make_geometry: t_gap > 0 -> the slot version of the rib / undercut / conformal class (number, string, "
      "bytes), 0 / None / NaN / '' -> single ridge; as_dict -> JSON -> make_geometry round trip of the slot cases",
      kinds == want and rt_ok, str(kinds) if kinds != want else f"round trip {rt_ok}")
u0 = R.RibGeometrySlotUndercut(**P4, t_undercut=0.0, t_gap=wb4 + 0.2)
check("SlotUndercut t_undercut = 0 == the air-clad fully etched RibGeometrySlot (bit-exact ε; make_geometry returns that)",
      np.array_equal(R.RibDielectric(u0, grid).at(1.0)["eps"],
                     R.RibDielectric(R.RibGeometrySlot(**P4, t_clad=0.0, t_gap=wb4 + 0.2), grid).at(1.0)["eps"])
      and type(R.make_geometry(**u0.as_dict())) is R.RibGeometrySlot)
uc_t = R.make_geometry(t_ln=0.4, w_top=0.4, sidewall_deg=70.0, t_undercut=0.05, t_gap=1.0)
check("slot pairs: replace(t_ln=...) keeps the undercut pair fully etched; replace keeps t_gap",
      uc_t.replace(t_ln=0.5).etch_depth == 0.5 and uc_t.replace(w_top=0.3).t_gap == 1.0, uc_t.describe()[:70])

# Resolution warning: a slot (or the air left in a coated slot) narrower than dx
g_w = R.make_grid(2.4, 1.6, 0.01)
msgs = {}
for label, gw in (("5 nm slot", R.RibGeometrySlot(**P2, t_clad=0.0, t_gap=0.405)),
                  ("200 nm slot", R.RibGeometrySlot(**P2, t_clad=0.0, t_gap=wb2 + 0.2)),
                  ("5 nm slot filled by the coat", R.RibGeometrySlotConformalClad(**CC, t_gap=0.405)),
                  ("5 nm air left in a coated slot", R.RibGeometrySlotConformalClad(**CC, t_gap=wct + 0.005))):
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        R.RibDielectric(gw, g_w)
    msgs[label] = sum("narrower than the horizontal pitch" in str(x.message) for x in ws)
check("slot pairs: warn when the slot (or the air left in a coated slot) is narrower than dx",
      msgs == {"5 nm slot": 1, "200 nm slot": 0, "5 nm slot filled by the coat": 1, "5 nm air left in a coated slot": 1},
      str(msgs))

# The check plot runs for every class and layout
n_fig = 0
g_p = R.make_grid(2.4, 1.6, 0.02)
for name, gc, _ in slot_cases:
    fig = R.plot_index_map(R.align_to_grid(gc, g_p, frac=1 / 3, warn=False), g_p, lam=1.55)
    n_fig += len(fig.axes) > 0
    plt.close(fig)
check("plot_index_map draws all 21 slot cases", n_fig == len(slot_cases), f"{n_fig} figures")

# Slot modes: the quasi-TE fundamental of an air-clad pair concentrates Ex in the slot (D_x = ε E_x
# continuous across the inner walls: |Ex|² jumps by ~ε_LN² there); the result file reloads the class.
st_s = M.SolverSettings(nev=4, label_modes=False, store_fields=True, warm_start=False)
g_m = R.make_grid(4.0, 3.0, 0.02)
xs_m, ys_m = R.grid_coords(g_m)
for gs in (R.RibGeometrySlot(**P2, t_clad=0.0, t_gap=wb2 + 0.2),
           R.RibGeometrySlotUndercut(**P4, t_undercut=0.05, t_gap=wb4 + 0.2)):
    ga = R.align_to_grid(gs, g_m, frac=1 / 3, warn=False)
    sw_s, _ = M.solve_wavelength(R.RibDielectric(ga, g_m), 1.55, st_s)
    j = int(np.flatnonzero(sw_s.te_frac[0] >= 0.5)[0])
    Ex2 = np.abs(np.asarray(sw_s.E[0, j])[0]) ** 2
    i_pk, j_pk = np.unravel_index(np.argmax(Ex2), Ex2.shape)
    x_pk, y_pk = xs_m[i_pk], ys_m[j_pk]
    in_slot = abs(x_pk) < 0.5 * ga.w_slot_top and ga.y_slot_bottom - 0.02 <= y_pk <= ga.y_top + 0.02
    check(f"{type(gs).__name__}: quasi-TE fundamental guided + converged, |Ex|² peaks in the slot",
          sw_s.guided[0, j] and sw_s.converged[0, j] and in_slot,
          f"n_eff {sw_s.neff[0, j]:.5f} (cutoff {sw_s.n_cutoff[0]:.4f}); |Ex|² max at ({x_pk:+.3f}, {y_pk:+.3f}) µm")
    with tempfile.TemporaryDirectory() as tmp:
        back = M.ModeSweep.load(sw_s.save(os.path.join(tmp, "s.h5")))
        check(f"{type(gs).__name__}: HDF5 round trip keeps the geometry", back.geometry == sw_s.geometry
              and type(back.geometry) is type(gs), back.geometry.describe()[:70])

# 11 ------------------------------------------------------------------------------------
# Suspended rib (RibGeometrySuspended): RibGeometry's ridge and slab with air above and below.
SP = dict(t_ln=0.4, etch_depth=0.2, w_top=1.0, sidewall_deg=70)
su = R.RibGeometrySuspended(**SP)
susp_cases = (("partial etch", su), ("full etch (free-standing ridge)", su.replace(etch_depth=0.4)),
              ("unetched membrane", su.replace(etch_depth=0.0)))
kinds = [type(R.make_geometry(**p)).__name__ for p in (
    dict(SP, suspended=True), dict(SP, suspended="1"), dict(SP, suspended=np.True_),
    dict(SP, suspended=True, t_undercut=0.0, conformal_clad=0, t_gap=float("nan")),
    dict(SP, suspended=False, t_clad=0.0), dict(SP, suspended=float("nan"), t_clad=0.0), dict(SP, t_clad=0.0))]
rt = R.make_geometry(**su.as_dict())
direct = R.RibGeometrySuspended(**SP, suspended=np.True_)        # (make_geometry drops the passed value)
check("suspended: make_geometry toggle (true / '1' / np.True_ / unset others | False / NaN / missing), round trip,"
      " suspended stored as a JSON bool",
      kinds == ["RibGeometrySuspended"] * 4 + ["RibGeometry"] * 3 and rt == su and type(rt) is R.RibGeometrySuspended
      and type(direct.as_dict()["suspended"]) is bool and json.loads(json.dumps(direct.as_dict()))["suspended"] is True,
      str(kinds))
refusals = {}
for kw, why in ((dict(t_clad=0.2), "t_clad must be 0"), (dict(t_clad=np.inf), "t_clad must be 0"),
                (dict(t_clad=float("nan")), "t_clad must be 0"),
                (dict(t_ln=0.4, etch_depth=0.4, t_undercut=1.0), "t_undercut"), (dict(conformal_clad=True), "conformal_clad"),
                (dict(t_gap=1.5), "t_gap"), (dict(suspended="maybe"), "toggle value"),
                # RibGeometry's own geometry rules apply to the suspended rib too
                (dict(etch_depth=0.5), "etch_depth must be in"), (dict(t_ln=0.0, etch_depth=0.0), "t_ln must be > 0"),
                (dict(sidewall_deg=0.0), "sidewall_deg must be in"), (dict(sidewall_deg=95.0), "sidewall_deg must be in"),
                (dict(w_top=0.0), "w_top must be > 0")):
    try:
        R.make_geometry(**dict(dict(SP, suspended=True), **kw))
        refusals[str(kw)] = "ACCEPTED"
    except ValueError as ex:
        if why not in str(ex):
            refusals[str(kw)] = f"wrong reason: {ex}"
for kw in (dict(suspended=False), dict(t_clad=1.0), dict(etch_depth=0.5), dict(w_top=-1.0)):
    try:
        R.RibGeometrySuspended(**dict(SP, **kw))
        refusals[f"constructor {kw}"] = "ACCEPTED"
    except ValueError:
        pass
check("suspended: refuses t_clad != 0 (0.2 / inf / NaN), an undercut, a conformal coat, a slot pair, a bad toggle, "
      "suspended=False, and RibGeometry's invalid geometries, each for the right reason", not refusals, str(refusals))

# Smoothed ε: above the film's bottom plane it is exactly the air-clad rib's (same shapes there);
# below it, air; no SiO2 anywhere. Plus the LN area, x-mirror symmetry and the outline.
g_su = R.make_grid(5.0, 3.0, 0.025)
xs_u, ys_u = R.grid_coords(g_su)
dyu, dxu = g_su.Ly / g_su.Ny, g_su.Lx / g_su.Nx
n_e1, n_o1 = R.ln_indices(1.0)
mir = (g_su.Nx - np.arange(g_su.Nx)) % g_su.Nx
for name, gc in susp_cases:
    ga = R.align_to_grid(gc, g_su, frac=1 / 3, warn=False)
    e_s = R.RibDielectric(ga, g_su).at(1.0)["eps"]
    e_a = R.RibDielectric(R.RibGeometry(**{k: v for k, v in ga.as_dict().items() if k != "suspended"}), g_su).at(1.0)["eps"]
    above = ys_u - dyu / 2 > ga.y0 + 1e-9
    below = ys_u + dyu / 2 < ga.y0 - 1e-9
    same_above = np.array_equal(e_s[..., above], e_a[..., above])
    air_below = np.array_equal(e_s[..., below], np.broadcast_to(np.eye(3)[:, :, None, None], e_s[..., below].shape))
    area = ((e_s[2, 2] - 1.0) / (n_o1 ** 2 - 1.0)).sum() * dxu * dyu
    exact = 0.5 * (ga.w_top + ga.w_base) * ga.etch_depth + ga.t_slab * g_su.Lx
    sym = max(float(np.abs(e_s[i, i] - e_s[i, i][mir]).max()) for i in range(3))
    lines = ga.outline((xs_u[0], xs_u[-1]))
    y0_line = any(np.allclose(y, ga.y0) and np.ptp(x) > 0.9 * g_su.Lx for x, y in lines)
    check(f"suspended ({name}): ε = air-clad rib's above the film, air below; LN area; mirror symmetry; outline",
          same_above and air_below and abs(area - exact) < 5e-3 * exact and sym < 1e-12 and y0_line == (ga.t_slab > 0),
          f"LN area {area:.6f} vs {exact:.6f} µm²; |Δε| mirror {sym:.1e}; film-bottom line drawn: {y0_line}")

# Guidance cutoff: air, raised for a partial etch to the air | LN | air slab modes
n_e, n_o = R.ln_indices(1.55)
ref = max(1.0, float(slab_neff(n_e, 1.0, 1.0, su.t_slab, 1 / 1.55, pol="TE")),
          float(slab_neff(n_o, 1.0, 1.0, su.t_slab, 1 / 1.55, pol="TM")))
cuts = [gc.cutoff_index(1.55) for _, gc in susp_cases]
# ... and where the membrane's TM mode is the higher one (thick slab, short λ), the TM term sets it
thick = R.RibGeometrySuspended(t_ln=0.6, etch_depth=0.2, w_top=1.2, sidewall_deg=70)       # 0.4 µm membrane
ne6, no6 = R.ln_indices(0.6)
te6, tm6 = (float(slab_neff(n, 1.0, 1.0, thick.t_slab, 1 / 0.6, pol=p)) for n, p in ((ne6, "TE"), (no6, "TM")))
check("suspended: cutoff = air | LN slab | air modes (partial etch; the TM term where it dominates), 1.0 (full "
      "etch, unetched)", abs(cuts[0] - ref) < 1e-12 and cuts[1:] == [1.0, 1.0] and tm6 > te6
      and abs(thick.cutoff_index(0.6) - tm6) < 1e-12,
      f"{[round(c, 5) for c in cuts]} at 1.55 µm; 0.4 µm membrane at 0.6 µm: TE {te6:.5f} < TM {tm6:.5f} = cutoff")

# An unetched suspended membrane is a symmetric air | LN | air slab: exact answer (as section 7)
for lam in (0.6, 1.55):
    g_f = R.make_grid(0.5, 4.0, 0.125, 0.0125)                     # thin periodic strip: x-invariant
    d_f = R.RibDielectric(R.align_to_grid(su.replace(etch_depth=0.0), g_f, frac=1 / 3), g_f).at(lam)
    km_f, ev_f, _ = M.solve_k_checked(1 / lam, d_f["einv"], g_f, 2, k_tol=1e-10, eig_tol=1e-10)
    ne_l, no_l = R.ln_indices(lam)
    exact = {"TE": float(slab_neff(ne_l, 1.0, 1.0, su.t_ln, 1 / lam, pol="TE")),
             "TM": float(slab_neff(no_l, 1.0, 1.0, su.t_ln, 1 / lam, pol="TM"))}
    dyf = g_f.Ly / g_f.Ny
    for k, ev in zip(km_f, ev_f):
        Ef = np.asarray(Mo.e_field(k, ev, d_f["einv"], d_f["nng"], g_f))
        pol = "TE" if (abs(Ef[0]) ** 2).sum() > (abs(Ef[1]) ** 2).sum() else "TM"
        err = k * lam - exact[pol]
        check(f"suspended membrane vs analytic air | LN | air slab, {pol} at {lam} µm", abs(err) < 2.5 * dyf ** 2,
              f"n_eff {k * lam:.6f} vs {exact[pol]:.6f}: error {err:+.1e} = {err / dyf ** 2:+.2f}·dy²")

# Modes: TE00 / TM00 guided + converged for a partial and a full etch, below the same rib on SiO2
# (air replacing the substrate lowers ε), above the cutoff; the result file reloads the class. (The
# partial etch is a thicker rib: on SP's 0.2 µm membrane the TM00 falls below the membrane's TE mode.)
g_m = R.make_grid(4.8, 4.0, 0.04)
for name, gc in (("partial etch", R.RibGeometrySuspended(t_ln=0.6, etch_depth=0.4, w_top=1.2, sidewall_deg=70)),
                 susp_cases[1]):
    nf = {}
    for label, g in (("suspended", gc), ("on SiO2", R.RibGeometry(**{k: v for k, v in gc.as_dict().items()
                                                                     if k != "suspended"}))):
        sw_u, _ = M.solve_wavelength(R.RibDielectric(R.align_to_grid(g, g_m, frac=1 / 3, warn=False), g_m), 1.55, st)
        pick = {p: int(np.flatnonzero((sw_u.te_frac[0] >= 0.5) == (p == "TE"))[0]) for p in ("TE", "TM")}
        nf[label] = {p: float(sw_u.neff[0, j]) for p, j in pick.items()}
        if label == "suspended":
            ok = all(sw_u.guided[0, j] and sw_u.converged[0, j] for j in pick.values())
            cut = sw_u.n_cutoff[0]
            with tempfile.TemporaryDirectory() as tmp:
                back = M.ModeSweep.load(sw_u.save(os.path.join(tmp, "u.h5")))
            rt_ok = back.geometry == sw_u.geometry and type(back.geometry) is R.RibGeometrySuspended
    check(f"suspended ({name}): TE00 / TM00 guided + converged, n_eff below the rib on SiO2, HDF5 round trip",
          ok and rt_ok and all(cut < nf["suspended"][p] < nf["on SiO2"][p] for p in ("TE", "TM")),
          "; ".join(f"{p}: {nf['suspended'][p]:.5f} < {nf['on SiO2'][p]:.5f}" for p in ("TE", "TM")) + f" (cutoff {cut:.4f})")

n_fig = 0
for _, gc in susp_cases:
    fig = R.plot_index_map(R.align_to_grid(gc, g_su, frac=1 / 3, warn=False), g_su, lam=1.55)
    n_fig += len(fig.axes) > 0
    plt.close(fig)
check("suspended: plot_index_map draws all 3 cases", n_fig == 3, f"{n_fig} figures")

print("\nALL CHECKS PASSED" if ok_all else "\nSOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
