"""Write a geometry list (CSV) for a multi-geometry sweep: every combination of the lists below.

    .venv/bin/python chunked_sweep/make_geometries.py geometries.csv    (the venv: CHECK_GEOMS needs JAX)

Edit the lists, run, then submit with supercloud/submit_geometry_sweep.sh geometries.csv.
Units: µm and degrees. t_clad: inf = SiO2 everywhere above the film, 0 = air,
0 < t_clad < inf = planar SiO2 whose top is t_clad above the ridge top.
t_undercut picks the rib type: 0 = regular rib on a flat SiO2 substrate; > 0 = undercut rib (the
SiO2 is etched this deep below the LN at the sidewall angle, leaving a pedestal), which has no
cladding and no slab, so it is only made with t_clad = 0 and etch fraction 1.0.
CONFORMAL picks the cladding profile: False = planar (as above); True = a conformal SiO2 coat t_clad
thick on every LN face (top, sidewalls, slab), air above (tfln_rib.RibGeometryConformalClad). A
conformal coat is not combined with an undercut (skipped, with a count printed); with t_clad 0 or
inf, or on an unetched film, it is the planar structure, so that row is written as planar (and
dropped if the planar row is already in the list).
SLOT picks single ridges and / or SLOT PAIRS: two copies of the ridge side by side (any rib type and
cladding above; tfln_rib.RibGeometrySlot / RibGeometrySlotUndercut / RibGeometrySlotConformalClad),
SLOT_GAP apart as SLOT_GAP_REF measures it. The CSV gets their center-to-center distance as a t_gap
column (the jobs' toggle: empty / 0 = one ridge). An undercut pair needs separate ridges and an
undercut no deeper than where the groove between its pedestals closes; other combinations are
skipped, with a count printed.
SUSPENDED picks ribs on the SiO2 substrate and / or SUSPENDED ribs: the same ridge and slab (t_slab = 0
allowed) with air above and below, no substrate (tfln_rib.RibGeometrySuspended; CSV column suspended).
A suspended rib combines with nothing: only T_CLAD = 0, no undercut, no conformal coat and no slot pair;
other suspended combinations are skipped, with a count printed.
TEMP_C sets the temperature [°C] of every material (Matsuda MgO:LN, Malitson SiO2) and combines with
everything: each temperature is its own row (CSV column temp_c, written only if some row is not at 20 °C;
the folder name then ends in _T<temp>C). The default [20.0] gives the CSV and names of before.
CHECK_GEOMS builds every geometry the way the jobs will (no solve) before the CSV is written, so a
geometry that cannot be built stops here instead of in a cluster job.
"""
import csv
import itertools
import math
import os
import re
import numpy as np
import sys

import sweep_config as C
import run_geometry as RG               # (no JAX at import; check_geometries imports it)

T_LN = [0.400]                          # LN film thickness
ETCH_FRACTION = np.arange(0.050, 0.400+0.050/2.0, 0.050)/0.400          # etch depth / t_ln (1.0 = fully etched, no slab)
W_TOP = np.arange(0.3, 2.05, 0.100)     # ridge top width
SIDEWALL_DEG = [70.0]                   # sidewall angle from horizontal (90 = vertical)
# T_CLAD = [1.350]                      # cladding (SiO2 top t_clad above the ridge top)
T_UNDERCUT = [0]                        # RIB TYPE: 0 = regular rib; > 0 = undercut rib, SiO2 etched this deep
                                        # [µm] below the LN (only combined with t_clad 0 and etch fraction
                                        # 1.0; other combinations are skipped, with a count printed).
                                        # e.g. undercut sweep: T_CLAD = [0.0]; T_UNDERCUT = [0.5, 1.0]
CONFORMAL = [False]                     # False = planar (SiO2 top t_clad above the ridge top)
T_CLAD = [0]                            # conformal: coat thickness on every LN face
SLOT = [False]                          # RIDGE COUNT: False = one ridge; True = a SLOT PAIR (two copies of the
                                        # ridge side by side); [False, True] = both (a bare True / False works
                                        # too). e.g. slot sweep: SLOT = [True]; SLOT_GAP = [0.1, 0.15, 0.2]
SLOT_GAP = [0.200]                      # slot pairs only: the gap between the two ridges [µm], measured as
SLOT_GAP_REF = "base"                   # "base" = edge to edge between the ridge BASES (at the slab / substrate,
                                        # the narrowest point for separate ridges); "top" = edge to edge between
                                        # the ridge tops; "center" = center to center (= the CSV's t_gap)
SUSPENDED = [True]                     # SUBSTRATE: False = the rib sits on the SiO2 substrate; True = SUSPENDED rib,
                                        # air above and below the LN (no substrate; etch fraction 1.0 = a free-standing
                                        # ridge). Combines with nothing: only with T_CLAD = 0, T_UNDERCUT = 0, no
                                        # conformal coat and no slot pair (other combinations are skipped, with a count
                                        # printed; with T_CLAD = 0 a CONFORMAL True is no coat, and with etch fraction 0
                                        # a SLOT True is no pair, so those give plain suspended rows, with a note).
                                        # [False, True] = both; a bare True works too. e.g. suspended sweep:
                                        # SUSPENDED = True; T_CLAD = [0.0]
TEMP_C = [20.0]                         # TEMPERATURE [°C] of every material; 20 = the models' reference.
                                        # e.g. temperature sweep: TEMP_C = [20.0, 60.0, 100.0]

CHECK_GEOMS = True                      # before writing the CSV, build every geometry as the jobs will: its
                                        # tfln_rib class (with all of its parameter checks), its mpbx shapes,
                                        # and every chunk's window and grid (sweep_config.CHUNKS). Imports JAX
                                        # (~10 s), solves nothing. Nothing is written if a geometry fails.


# The film interfaces sit at the same sub-pixel position in every chunk only if every film / slab
# thickness is a whole number of pixels (README §2.2). With FIT_DY_TO_FILM (sweep_config.py) the
# pitch is adjusted per geometry so t_ln always is; a slab (partial etch) then still has to be a
# whole number of those pixels. Without it, both must be multiples of DY.
DY = 0.0125


def _as_list(v):
    """A sweep setting as a list: SLOT = True is read as [True], SLOT_GAP = 0.2 as [0.2]."""
    return list(v) if isinstance(v, (list, tuple, np.ndarray)) else [v]


def slot_choices():
    """[(slot?, gap as SLOT_GAP_REF measures it, or None)]: one ridge, and / or one pair per SLOT_GAP."""
    if SLOT_GAP_REF not in RG.GAP_REFS:
        raise SystemExit(f"SLOT_GAP_REF = {SLOT_GAP_REF!r}: expected one of {RG.GAP_REFS}")
    slots = [RG._toggle_requested(s, "SLOT") for s in _as_list(SLOT)]     # (a string 'False' is False)
    if not slots:
        raise SystemExit("SLOT is empty: [False] = single ridges, [True] = slot pairs, [False, True] = both")
    out = [(False, None)] if False in slots else []
    if True in slots:
        gaps = _as_list(SLOT_GAP)
        if not gaps:
            raise SystemExit("SLOT_GAP is empty: slot pairs (True in SLOT) need at least one gap")
        for gap in gaps:
            RG.requested_t_gap(gap, SLOT_GAP_REF, 1.0, 0.0, 90.0)     # the gap's own checks (>= 0, ...)
            out.append((True, round(float(gap), 6)))
    return out


def _template(msg):
    """A warning with its numbers blanked, to count how many geometries share it."""
    return re.sub(r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?", "#", msg)


def check(entries):
    """CHECK_GEOMS: build every geometry (run_geometry.check_geometries) and report. Returns the
    number of geometries that fail."""
    import time
    t0 = time.perf_counter()
    print(f"CHECK_GEOMS: building {len(entries)} geometries as the jobs will (classes, shapes, "
          f"{len(C.CHUNKS)} chunk grids each) ...", flush=True)
    try:
        errors, warns = RG.check_geometries(entries)
    except ImportError as ex:
        raise SystemExit(f"CHECK_GEOMS needs the project venv (JAX + mpbx): {ex}. Run this with .venv/bin/python "
                         "(chunked_sweep/supercloud/setup_env.sh makes it), or set CHECK_GEOMS = False; "
                         "nothing was written.") from None
    print(f"CHECK_GEOMS: {len(entries) - len(errors)}/{len(entries)} geometries OK "
          f"({time.perf_counter() - t0:.1f} s)")
    groups = {}
    for msg, names in warns.items():
        groups.setdefault(_template(msg), []).append((msg, names))
    for tmpl, items in sorted(groups.items(), key=lambda kv: -sum(len(n) for _, n in kv[1])):
        n = len({nm for _, names in items for nm in names})
        msg, names = items[0]
        print(f"  warning in {n} geometr{'y' if n == 1 else 'ies'}, e.g. {names[0]}: {msg}")
    for name, err in errors[:20]:
        print(f"  FAILED {name}: {err}")
    if len(errors) > 20:
        print(f"  ... and {len(errors) - 20} more failures")
    sys.stdout.flush()                            # (before a SystemExit message on stderr)
    return len(errors)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "geometries.csv"
    rows, skipped, skipped_cc, demoted, skipped_slot, film_pairs, skipped_su, su_noop = [], 0, 0, 0, {}, 0, 0, 0
    suspended = [RG._toggle_requested(s, "SUSPENDED") for s in _as_list(SUSPENDED)]   # (a string 'False' is False)
    if not suspended:
        raise SystemExit("SUSPENDED is empty: [False] = on the SiO2 substrate, [True] = suspended, [False, True] = both")
    temps = [RG.requested_temp_c(v) for v in _as_list(TEMP_C)]
    if not temps:
        raise SystemExit("TEMP_C is empty: e.g. [20.0] (the default temperature, °C)")
    for t, ef, w, sw, tc, uc, cf, (slot, gap), su, temp in itertools.product(
            T_LN, ETCH_FRACTION, W_TOP, SIDEWALL_DEG, T_CLAD, T_UNDERCUT, CONFORMAL, slot_choices(),
            sorted(set(suspended)), temps):
        # round to 1 pm / 1e-6 deg: lists built by repeated addition carry float noise
        # (0.40800000000000003), and an unrounded t_ln next to a rounded etch leaves a
        # ~1e-17 µm "slab" that the geometry treats as a real layer
        t, w, sw, tc, uc = (round(float(v), 6) for v in (t, w, sw, tc, uc))
        etch = round(t * ef, 6)
        cf = RG._toggle_requested(cf, "CONFORMAL")
        if uc < 0:
            raise SystemExit(f"T_UNDERCUT: {uc} < 0 (0 = regular rib, > 0 = undercut depth in µm)")
        if su:                                    # a suspended rib combines with nothing (a conformal coat of
            coat = cf and etch > 0 and 0 < tc < math.inf     # 0 / inf, or a pair on an unetched film, is none)
            if tc != 0 or uc > 0 or coat or (slot and etch > 0):
                skipped_su += 1
                continue
            su_noop += cf or slot                 # a coat of 0, or a pair on an unetched film: none at all
            cf, slot = False, False
        if uc > 0 and (tc != 0 or etch != t):     # an undercut rib has no cladding and no slab
            skipped += 1
            continue
        if cf and uc > 0:                         # ... and so no conformal coat either
            skipped_cc += 1
            continue
        if cf and not (etch > 0 and 0 < tc < math.inf):    # a coat of 0 / inf, or on a flat film: planar
            cf, demoted = False, demoted + 1
        if slot and etch == 0:                    # an unetched film has no ridges to pair: the film row
            slot, film_pairs = False, film_pairs + 1
        t_gap = RG.requested_t_gap(gap, SLOT_GAP_REF, w, etch, sw) if slot else 0.0
        if slot:                                  # the pair rules the jobs check (RG._gap_row)
            err = RG._gap_row(dict(t_ln=t, etch_depth=etch, w_top=w, sidewall_deg=sw, t_clad=tc, t_undercut=uc),
                              t_gap)
            if err:
                key = _template(err.split(":")[0]).replace("#", "x")
                skipped_slot.setdefault(key, []).append(f"w_top={w}, gap={gap}, t_undercut={uc}: {err}")
                continue
        dy = t / max(1, round(t / DY)) if C.FIT_DY_TO_FILM else DY     # = run_geometry.film_dy
        # a conformal coat's surfaces (above the ridge, beside it) are horizontal layers at the guide
        for name, th in (("t_ln", t), ("slab", t - etch), ("t_undercut", uc), ("t_clad (conformal)", tc if cf else 0)):
            if th > 0 and abs(th / dy - round(th / dy)) > 1e-6:
                print(f"note: {name} = {th:.4f} µm is not a multiple of dy = {1e3 * dy:.3f} nm "
                      f"(t_ln={t}, etch fraction={ef})")
        row = dict(name="", t_ln=t, etch_depth=etch, w_top=w, sidewall_deg=sw, t_clad=tc, t_undercut=uc,
                   conformal_clad=int(cf), t_gap=t_gap, suspended=int(su), temp_c=temp)
        if row not in rows:                       # (a demoted conformal row can repeat a planar one)
            rows.append(row)
    if skipped:
        print(f"skipped {skipped} combination(s) with t_undercut > 0 and t_clad != 0 or etch fraction != 1 "
              f"(an undercut rib has no cladding and no slab)")
    if skipped_cc:
        print(f"skipped {skipped_cc} conformal combination(s) with t_undercut > 0 (an undercut rib has no cladding)")
    for why, combos in skipped_slot.items():
        print(f"skipped {len(combos)} slot-pair combination(s): {why} (e.g. {combos[0]})")
    if demoted:
        print(f"note: {demoted} conformal combination(s) with t_clad 0 / inf or etch fraction 0 are the planar "
              "structure: written as planar rows (duplicates dropped)")
    if film_pairs:
        print(f"note: {film_pairs} slot-pair combination(s) with etch fraction 0 are an unetched film (no ridges to "
              "pair): written as single-ridge rows (duplicates dropped)")
    if su_noop:
        print(f"note: {su_noop} suspended combination(s) with CONFORMAL (t_clad 0) or SLOT (etch fraction 0) have no coat "
              "or pair: written as plain suspended rows (duplicates dropped)")
    if skipped_su:
        print(f"skipped {skipped_su} suspended combination(s) with t_clad != 0, t_undercut > 0, a conformal coat or a "
              "slot pair (a suspended rib has air above and below and combines with nothing)")
    if not rows:
        raise SystemExit("no geometries (check T_UNDERCUT / CONFORMAL / SLOT / SUSPENDED against T_CLAD / ETCH_FRACTION "
                         "/ SLOT_GAP)")
    n_cc = sum(r["conformal_clad"] for r in rows)
    n_sl = sum(r["t_gap"] > 0 for r in rows)
    n_su = sum(r["suspended"] for r in rows)
    n_tc = sum(r["temp_c"] != RG.TEMP_DEFAULT_C for r in rows)
    for key, n in (("conformal_clad", n_cc), ("t_gap", n_sl), ("suspended", n_su), ("temp_c", n_tc)):
        if not n:                                 # no such row: the CSV format of before
            for r in rows:
                del r[key]
    tmp = f"{out}.part"                           # parsed (and checked) before it becomes `out`
    try:
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            f.write("# made by make_geometries.py; one row per geometry (µm, degrees); t_clad inf = fully clad, 0 = air;"
                    " t_undercut 0 = regular rib, > 0 = undercut rib"
                    + ("; conformal_clad 1 = SiO2 coat t_clad thick on every LN face (air above), 0 = planar t_clad"
                       if n_cc else "")
                    + (f"; t_gap 0 = one ridge, > 0 = slot pair this far apart center to center (made from "
                       f"SLOT_GAP {SLOT_GAP_REF} gaps)" if n_sl else "")
                    + ("; suspended 1 = air above and below the LN (no substrate), 0 = on the SiO2 substrate"
                       if n_su else "")
                    + (f"; temp_c = temperature of every material [°C] (default {RG.TEMP_DEFAULT_C:g})" if n_tc else "")
                    + "\n")
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        entries = RG.read_geometry_csv(tmp)       # exactly what the submit scripts and the jobs read
        if CHECK_GEOMS and check(entries):
            raise SystemExit(f"CHECK_GEOMS: geometries above fail to build; {out} was NOT written. "
                             "Fix the lists (or set CHECK_GEOMS = False to write it anyway).")
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    print(f"{RG.kind_counts([e['geometry'] for e in entries])} -> {out}")


if __name__ == "__main__":
    main()
