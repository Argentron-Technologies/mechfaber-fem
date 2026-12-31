# mechfaber-fem: MechFaber's finite element engine
# Copyright (c) 2026-27 Argentron Technologies Private Limited,
# to the extent copyright applies.
# SPDX-License-Identifier: AGPL-3.0-only
#
# This file is part of mechfaber-fem, which is free software: you can redistribute it
# and/or modify it under the terms of the GNU Affero General Public License, version 3
# only, as published by the Free Software Foundation. It is distributed WITHOUT ANY
# WARRANTY; see the file LICENSE for more details.
#
# Alternatively, this file may be used under the terms of a written commercial licence
# agreement with Argentron Technologies Private Limited. See the file NOTICE.

"""Validation benchmarks: the engine against published and closed-form targets, at three mesh sizes each.

    python -I validation/run.py [--exe artifacts/cargo/release/mechfaber-fem] [--only NAME] [--out validation/out]

Writes results.json and REPORT.md beside the working files. Exit code 1 when a case misses its
acceptance threshold at its finest mesh. Units: mm, N, MPa.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import geom  # noqa: E402

STEEL = {"e_mpa": 210000.0, "nu": 0.3, "density_g_cm3": 7.85, "yield_mpa": 1e6}
OFF = {"verify_stress": False, "verify_mesh": False, "buckling": False, "min_elements": 0, "budget_mb": 6000}


def solve(exe, job, name, out):
    jp, rp = os.path.join(out, name + ".job.json"), os.path.join(out, name + ".res.json")
    json.dump(job, open(jp, "w"))
    t = time.time()
    subprocess.run([exe, jp, rp], check=False, stderr=subprocess.DEVNULL)
    r = json.load(open(rp))
    if not r.get("ok"):
        raise RuntimeError(r.get("error", "no answer"))
    r["wall_s"] = time.time() - t
    return r


def fea(exe, out, name, surface, size, supports, loads, probes, material=STEEL):
    job = dict(OFF, contract=1, op="fea", size_mm=size, material=material, surfaces=[surface], supports=supports, loads=loads, probes=probes)
    return solve(exe, job, f"{name}_{size:g}", out)


def probe(r, name, comp):
    p = r["result"]["probes"][name]
    return p["stress_mpa"][comp] if comp in p["stress_mpa"] else p[comp]


# ---------------------------------------------------------------- the cases
# each returns (title, source, rows); a row: (quantity, target, [(size, value, elements)], accept %)

def le1(exe, out):
    """NAFEMS LE1: elliptic membrane, 10 MPa outward pressure on its outer edge; sigma_yy at D = 92.7 MPa."""
    path = os.path.join(out, "le1.surface.json")
    segs = [geom.line((2000, 0), (3250, 0)), geom.ellipse(3250, 2750, 0, 90), geom.line((0, 2750), (0, 1000)), geom.ellipse(2000, 1000, 90, 0)]
    g = geom.extrude(segs, [0.0, 100.0], path)
    runs = []
    for size in (400, 200, 100):
        r = fea(exe, out, "le1", path, size,
                [{"name": "y0", "faces": [0], "fix": [False, True, False]}, {"name": "x0", "faces": [2], "fix": [True, False, False]},
                 {"name": "z0", "faces": [g["bottom"]], "fix": [False, False, True]}],
                [{"name": "edge", "faces": [1], "pressure_mpa": -10.0}], [{"name": "D", "at": [2000, 0, 100]}])
        runs.append((size, probe(r, "D", "yy"), r["result"]["elements"]))
    return ("LE1 elliptic membrane", "NAFEMS, The Standard NAFEMS Benchmarks, LE1", [("sigma_yy at D (MPa)", 92.7, runs, 2.0)])


def le10(exe, out):
    """NAFEMS LE10: thick elliptic plate under 1 MPa on its top face; sigma_yy at D = -5.38 MPa."""
    path = os.path.join(out, "le10.surface.json")
    segs = [geom.line((2000, 0), (3250, 0)), geom.ellipse(3250, 2750, 0, 90), geom.line((0, 2750), (0, 1000)), geom.ellipse(2000, 1000, 90, 0)]
    g = geom.extrude(segs, [-300.0, 0.0, 300.0], path)
    runs = []
    for size in (400, 250, 150):
        r = fea(exe, out, "le10", path, size,
                [{"name": "y0", "faces": [0, 4], "fix": [False, True, False]}, {"name": "x0", "faces": [2, 6], "fix": [True, False, False]},
                 {"name": "outer", "faces": [1, 5], "fix": [True, True, False]},
                 {"name": "midline", "faces": [1, 5], "box_min": [-1, -1, -0.5], "box_max": [3300, 2800, 0.5], "fix": [False, False, True]}],
                [{"name": "top", "faces": [g["top"]], "pressure_mpa": 1.0}], [{"name": "D", "at": [2000, 0, 300]}])
        runs.append((size, probe(r, "D", "yy"), r["result"]["elements"]))
    return ("LE10 thick plate", "NAFEMS, The Standard NAFEMS Benchmarks, LE10", [("sigma_yy at D (MPa)", -5.38, runs, 2.0)])


def hole(exe, out):
    """A plate with a central hole in tension: Peterson's fit to Howland's solution, d/W = 0.2."""
    path = os.path.join(out, "hole.surface.json")
    segs = [geom.line((10, 0), (50, 0)), geom.line((50, 0), (50, 100)), geom.line((50, 100), (0, 100)), geom.line((0, 100), (0, 10)), geom.arc((0, 0), 10, 90, 0)]
    g = geom.extrude(segs, [0.0, 1.0], path, chordal=0.01)
    dw = 0.2
    ktn = 3.0 - 3.14 * dw + 3.667 * dw ** 2 - 1.527 * dw ** 3
    target = ktn * 100.0 / (1 - dw)
    runs = []
    for size in (4, 2, 1):
        r = fea(exe, out, "hole", path, size,
                [{"name": "y0", "faces": [0], "fix": [False, True, False]}, {"name": "x0", "faces": [3], "fix": [True, False, False]},
                 {"name": "z0", "faces": [g["bottom"]], "fix": [False, False, True]}],
                [{"name": "end", "faces": [2], "pressure_mpa": -100.0}], [{"name": "rim", "at": [10, 0, 1]}])
        runs.append((size, probe(r, "rim", "yy"), r["result"]["elements"]))
    return ("Plate with a hole, Kt", "Peterson's Stress Concentration Factors, chart 4.1 (Howland): Ktn = 3 - 3.14 d/W + 3.667 (d/W)^2 - 1.527 (d/W)^3", [("sigma_yy at the rim (MPa)", target, runs, 3.0)])


def notch(exe, out):
    """A flat bar with opposite semicircular notches in tension: Peterson's fit, 2r/D = 0.2."""
    path = os.path.join(out, "notch.surface.json")
    segs = [geom.line((0, 0), (40, 0)), geom.arc((50, 0), 10, 180, 90), geom.line((50, 10), (50, 100)), geom.line((50, 100), (0, 100)), geom.line((0, 100), (0, 0))]
    g = geom.extrude(segs, [0.0, 1.0], path, chordal=0.01)
    q = 0.2
    ktn = 3.065 - 3.472 * q + 1.009 * q ** 2 + 0.405 * q ** 3
    target = ktn * 100.0 * 50 / 40
    runs = []
    for size in (4, 2, 1):
        r = fea(exe, out, "notch", path, size,
                [{"name": "y0", "faces": [0], "fix": [False, True, False]}, {"name": "x0", "faces": [4], "fix": [True, False, False]},
                 {"name": "z0", "faces": [g["bottom"]], "fix": [False, False, True]}],
                [{"name": "end", "faces": [3], "pressure_mpa": -100.0}], [{"name": "root", "at": [40, 0, 1]}])
        runs.append((size, probe(r, "root", "yy"), r["result"]["elements"]))
    return ("Notched flat bar, Kt", "Peterson's Stress Concentration Factors, chart 2.3: Ktn = 3.065 - 3.472 q + 1.009 q^2 + 0.405 q^3, q = 2r/D", [("sigma_yy at the notch root (MPa)", target, runs, 3.0)])


def lame(exe, out):
    """A thick cylinder under 100 MPa inside, plane strain: Lame's solution."""
    path = os.path.join(out, "lame.surface.json")
    segs = [geom.line((50, 0), (100, 0)), geom.arc((0, 0), 100, 0, 90), geom.line((0, 100), (0, 50)), geom.arc((0, 0), 50, 90, 0)]
    g = geom.extrude(segs, [0.0, 20.0], path, chordal=0.02)
    p, a, b, e, nu = 100.0, 50.0, 100.0, STEEL["e_mpa"], STEEL["nu"]
    aa, bb = p * a * a / (b * b - a * a), p * a * a * b * b / (b * b - a * a)
    ur = (1 + nu) / e * ((1 - 2 * nu) * aa * a + bb / a)
    rows = [("hoop stress at the bore (MPa)", aa + bb / a ** 2, []), ("radial stress at the bore (MPa)", aa - bb / a ** 2, []), ("axial stress at the bore (MPa)", 2 * nu * aa, []),
            ("hoop stress at the outside (MPa)", aa + bb / b ** 2, []), ("radial displacement of the bore (mm)", ur, [])]
    for size in (10, 5, 2.5):
        r = fea(exe, out, "lame", path, size,
                [{"name": "y0", "faces": [0], "fix": [False, True, False]}, {"name": "x0", "faces": [2], "fix": [True, False, False]},
                 {"name": "z0", "faces": [g["bottom"]], "fix": [False, False, True]}, {"name": "z1", "faces": [g["top"]], "fix": [False, False, True]}],
                [{"name": "bore", "faces": [3], "pressure_mpa": 100.0}], [{"name": "in", "at": [50, 0, 10]}, {"name": "out", "at": [100, 0, 10]}])
        ne = r["result"]["elements"]
        for row, v in zip(rows, (probe(r, "in", "yy"), probe(r, "in", "xx"), probe(r, "in", "zz"), probe(r, "out", "yy"), r["result"]["probes"]["in"]["u_mm"][0])):
            row[2].append((size, v, ne))
    return ("Thick cylinder under pressure", "Lame's solution, plane strain (Timoshenko & Goodier, Theory of Elasticity, art. 28)", [(n, t, rr, 2.0) for n, t, rr in rows])


def thermal(exe, out):
    """A steel bar 100 x 20 x 20 mm heated 50 K: free, its end moves alpha dT L; held at both ends, it carries -E alpha dT."""
    path = os.path.join(out, "thermal.surface.json")
    segs = [geom.line((0, 0), (100, 0)), geom.line((100, 0), (100, 20)), geom.line((100, 20), (0, 20)), geom.line((0, 20), (0, 0))]
    g = geom.extrude(segs, [0.0, 20.0], path)
    alpha, dt = 1.2e-5, 50.0
    mat = dict(STEEL, expansion_per_c=alpha)
    hold = [{"name": "x0", "faces": [3], "fix": [True, False, False]}, {"name": "y0", "faces": [0], "fix": [False, True, False]},
            {"name": "z0", "faces": [g["bottom"]], "fix": [False, False, True]}]
    free, held = [], []
    for size in (10, 5, 2.5):
        job = dict(OFF, contract=1, op="fea", size_mm=size, material=mat, surfaces=[path], supports=hold, loads=[], temperature_change_c=dt,
                   probes=[{"name": "end", "at": [100, 10, 10]}, {"name": "mid", "at": [50, 10, 10]}])
        r = solve(exe, job, f"thermal_free_{size:g}", out)
        free.append((size, r["result"]["probes"]["end"]["u_mm"][0], r["result"]["elements"]))
        job["supports"] = hold + [{"name": "x1", "faces": [1], "fix": [True, False, False]}]
        r = solve(exe, job, f"thermal_held_{size:g}", out)
        held.append((size, probe(r, "mid", "xx"), r["result"]["elements"]))
    return ("Bar heated 50 K", "Free thermal expansion and its restraint (Timoshenko & Goodier, Theory of Elasticity, ch. 14)",
            [("free: end displacement (mm)", alpha * dt * 100.0, free, 1.0), ("held at both ends: axial stress (MPa)", -STEEL["e_mpa"] * alpha * dt, held, 1.0)])


CASES = {"le1": le1, "le10": le10, "hole": hole, "notch": notch, "lame": lame, "thermal": thermal}


def main(cases=CASES, here=HERE, program="mechfaber-fem", names="validation/run.py"):
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=os.path.join(os.path.dirname(here), "artifacts", "cargo", "release", program + (".exe" if os.name == "nt" else "")))
    ap.add_argument("--only")
    ap.add_argument("--out", default=os.path.join(here, "out"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    version = subprocess.run([args.exe, "--version"], capture_output=True, text=True).stdout.strip()
    results, failed = [], 0
    for name, fn in cases.items():
        if args.only and args.only != name:
            continue
        t = time.time()
        try:
            title, source, rows = fn(args.exe, args.out)
        except Exception as e:  # a case that cannot run is a failure, and is said
            results.append({"case": name, "error": str(e)})
            failed += 1
            print(f"{name}: COULD NOT RUN: {e}")
            continue
        out_rows = []
        for quantity, target, runs, accept in rows:
            errs = [100 * (v - target) / abs(target) for _, v, _ in runs]
            ok = abs(errs[-1]) <= accept
            failed += 0 if ok else 1
            out_rows.append({"quantity": quantity, "target": target, "accept_pct": accept, "pass": ok,
                             "runs": [{"size_mm": s, "value": v, "elements": ne, "error_pct": er} for (s, v, ne), er in zip(runs, errs)]})
            print(f"{name}: {quantity}: target {target:.4g}; " + "; ".join(f"{s:g} mm {v:.4g} ({er:+.2f}%)" for (s, v, _), er in zip(runs, errs)) + f" -> {'PASS' if ok else 'FAIL'} at {accept}%")
        results.append({"case": name, "title": title, "source": source, "rows": out_rows, "seconds": round(time.time() - t, 1)})
    json.dump({"engine": version, "results": results}, open(os.path.join(args.out, "results.json"), "w"), indent=1)
    if not args.only:
        report(version, results, os.path.join(here, "REPORT.md"), names)
    sys.exit(1 if failed else 0)


def report(version, results, path, names):
    lines = ["# Validation benchmarks", "", f"Engine: `{version}`. Made by `{names}`; every figure below is from that run.", "",
             "Each case is solved at three element sizes. The error is against the published or closed-form target;",
             "a case passes when its finest mesh is within the acceptance threshold. Units: mm, N, MPa.", "",
             "| Case | Quantity | Target | Coarse | Medium | Fine | Fine error | Accept | Result |", "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        if "error" in r:
            lines.append(f"| {r['case']} | could not run: {r['error'][:120]} | | | | | | | **FAIL** |")
            continue
        for row in r["rows"]:
            v = [f"{x['value']:.4g} ({x['error_pct']:+.1f}%)" for x in row["runs"]]
            lines.append(f"| {r['title']} | {row['quantity']} | {row['target']:.4g} | {v[0]} | {v[1]} | {v[2]} | {row['runs'][-1]['error_pct']:+.2f}% | {row['accept_pct']}% | {'pass' if row['pass'] else '**FAIL**'} |")
    lines += ["", "## Meshes and sources", ""]
    for r in results:
        if "error" in r:
            continue
        sizes = ", ".join(f"{x['size_mm']:g} mm: {x['elements']} elements" for x in r["rows"][0]["runs"])
        lines.append(f"- **{r['title']}** ({r['seconds']} s). {r['source']}. {sizes}.")
    open(path, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
