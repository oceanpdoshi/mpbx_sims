"""Fast self-checks of the TFLN mode-solve code (coarse grids, ~2-3 min on CPU).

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
# Matsuda 2015 Sellmeier written out (the Tidy3D notebook's formula)
lam = 1.55
no = np.sqrt(4.8898 + 0.11738 / (lam ** 2 - 0.04564) - 0.02662 * lam ** 2)
ne = np.sqrt(4.54514 + 0.096471 / (lam ** 2 - 0.043763) - 0.021502 * lam ** 2)
check("Matsuda Sellmeier matches mpbjax MgO_LiNbO3_matsuda", np.allclose(R.ln_indices(lam), (ne, no), atol=1e-12),
      f"(n_e, n_o) = ({ne:.6f}, {no:.6f})")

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

print("\nALL CHECKS PASSED" if ok_all else "\nSOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
