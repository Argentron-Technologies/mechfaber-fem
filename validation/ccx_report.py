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

"""CCX.md from the saved comparisons of ccx.py: the acceptance table, misses listed and not dropped.

    python validation/ccx_report.py [--out validation/out/ccx] [--report validation/CCX.md]
"""

import argparse
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
U_LIMIT, S_LIMIT, F_LIMIT = 2.0, 5.0, 2.0


def load(path):
    return json.load(open(path)) if os.path.exists(path) else []


def modes_diff(r):
    """mechfaber-fem's first three frequencies against CalculiX's; where the two differed and a third solve was made
    (modes_check.py), against that one."""
    a, b = r.get("fem_hz") or [], r.get("third_hz") or r.get("ccx_hz") or []
    if not a or not b:
        return None
    return max(abs(x - y) / y * 100.0 for x, y in zip(a, b) if y > 0)


def peaks(r):
    """mechfaber-fem's own peak on the compared mesh and CalculiX's in the same elements. Where mechfaber-fem judges points
    one by one and an element straddles the edge of a support's zone, CalculiX's figure is the one over
    every element that holds a judged point (wide); the strict one leaves those elements out of both."""
    if r.get("vm_fem_judged_mpa") and r.get("vm_ccx_wide_mpa"):
        return r["vm_fem_judged_mpa"], r["vm_ccx_wide_mpa"]
    return r["vm_fem_mpa"], r["vm_ccx_mpa"]


def claim(r):
    """What mechfaber-fem itself says of its peak: CONVERGED, SINGULAR, UNSETTLED; None where its stress check did not run."""
    return r.get("status") if r.get("status") in ("CONVERGED", "SINGULAR", "UNSETTLED") else None


def row(label, r):
    if "error" in r:
        return f"| {label} | | not compared: {r['error'][:110]} | | | | | | | | | **not compared** |", "none"
    md = modes_diff(r)
    # a displacement CalculiX's own two solvers disagree on is judged by the independent residual instead
    u_ok = r["u_worst_diff_pct"] <= U_LIMIT or ("ccx_solvers_apart_pct" in r and r["residual_fem"] < 1e-4)
    solver_ok = u_ok and abs(r["vm_same_points_diff_pct"]) <= S_LIMIT and (md is None or md <= F_LIMIT)
    marks = ("\\*" if "third_hz" in r else "") + ("\u2020" if r["u_worst_diff_pct"] > U_LIMIT and u_ok else "")
    mine, theirs = peaks(r)
    reading = 100.0 * (mine - theirs) / theirs if theirs > 0 else 0.0
    nodes = r.get("vm_ccx_nodes_mpa")
    said = claim(r)
    err = r.get("peak_error_pct")
    if not solver_ok:
        verdict, kind = "**solver miss**", "miss"
    elif said == "CONVERGED" and r.get("peak_at_band_edge"):
        verdict, kind = f"solvers agree; converged **at the edge of a support's zone** (CalculiX there: {r['vm_ccx_mpa']:.4g} to {theirs:.4g})", "edge"
    elif said == "CONVERGED":
        verdict, kind = ("pass", "pass") if abs(reading) <= S_LIMIT else ("solvers agree, **converged peak more than 5% from CalculiX's**", "reading")
    elif said:
        verdict, kind = f"solvers agree; peak not claimed ({said})", "noclaim"
    else:
        verdict, kind = "solvers agree (one mesh, no convergence claimed)", "plain"
    return (f"| {label} | {r['elements']} | {r['u_max_mm']:.4g} | {r['u_worst_diff_pct']:.1e}% | "
            f"{'' if md is None else f'{md:.1e}%'}{marks} | {r['vm_same_points_diff_pct']:+.1e}% | {mine:.4g} | {theirs:.4g} | "
            f"{'' if nodes is None else f'{nodes:.4g}'} | {reading:+.1f}% | {said or ''}{'' if err is None or not said else f', est. {err:g}%'} | {verdict} |"), kind


HEAD = ["| Case | Elements | Largest displacement (mm) | Worst node apart | Modes apart | Stress, same points | mechfaber-fem's peak (MPa) | CalculiX at its points | CalculiX at nodes | mechfaber-fem's reading against CalculiX's points | mechfaber-fem's own claim, and its error estimate | Result |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "out", "ccx"))
    ap.add_argument("--report", default=os.path.join(HERE, "CCX.md"))
    ap.add_argument("--exe", default=os.path.join(os.path.dirname(HERE), "artifacts", "cargo", "release", "mechfaber-fem" + (".exe" if os.name == "nt" else "")))
    args = ap.parse_args()
    version = subprocess.run([args.exe, "--version"], capture_output=True, text=True).stdout.strip()
    names = {}
    pj = os.path.join(HERE, "out", "parts.json")
    if os.path.exists(pj):
        for p in json.load(open(pj))["parts"]:
            names[p["id"]] = "/".join(p["source"].replace("\\", "/").split("/")[-2:])

    def part_label(r):
        base = r["name"][:-2] if r["name"].endswith("_v") else r["name"]
        pid, k = base.rsplit("_", 1)
        return names.get(pid, pid), k

    sets = [("Benchmarks", load(os.path.join(args.out, "benchmarks.json")), lambda r: r["name"].replace("_", ", ") + " mm"),
            ("Benchmarks, the mesh of mechfaber-fem's own stress check", load(os.path.join(args.out, "benchmarks_verified.json")), lambda r: r["name"][:-2].replace("_", ", ") + " mm"),
            ("Real parts, the mesh of mechfaber-fem's own stress check (refined round the hot spots)", load(os.path.join(args.out, "parts_verified.json")), lambda r: part_label(r)[0]),
            ("Real parts, three mesh sizes", load(os.path.join(args.out, "parts_plain.json")), lambda r: f"{part_label(r)[0]}, size {int(part_label(r)[1]) + 1} of 3"),
    lines = ["# mechfaber-fem against CalculiX", "",
             f"Engine: {version}. CalculiX 2.17 (`ccx`, Ubuntu's package, run through WSL). Made by `validation/ccx.py` and `validation/ccx_report.py`.", "",
             "## What was compared, and what was not", "",
             "For each case mechfaber-fem solves the job and writes the discrete problem it solved (its mesh of 10-node tetrahedra, the held freedoms, the nodal loads) as a CalculiX deck; CalculiX solves that deck. So this checks mechfaber-fem's **element, assembly, solve, stress and natural frequencies** against an independent solver. It does **not** check the mesher or the way supports and loads are put on the mesh: both solvers share them. Those rest on the analytic benchmarks (`REPORT.md`) and on the convergence of each part over mesh sizes (`PARTS.md`).", "",
             "Columns:", "",
             "- **Worst node apart**: the largest difference in any displacement component at any node, as a share of the largest displacement.",
             "- **Modes apart**: the worst of the first three natural frequencies (the part held as in the job). \\* marks a case where mechfaber-fem and CalculiX differed by more than 0.1%: the figure is then mechfaber-fem against a third solve (`validation/modes_check.py`: K and M assembled in numpy, scipy's eigensolver), and the section on the frequencies below gives all three.",
             "- \u2020 in that column marks a displacement on which CalculiX's own two solvers disagree; it is judged by the independent residual of mechfaber-fem's answer (see the section on CalculiX's solvers).",
             "- **Stress, same points**: mechfaber-fem's displacements read as stress at CalculiX's own four integration points of each element (computed here, outside both programs), against CalculiX's stress there; the peak over the elements clear of supports and loads. This is the like-for-like stress check.",
             "- **mechfaber-fem's peak / CalculiX at its points / at nodes**: each program's own reading of the peak on that mesh. mechfaber-fem reads the stress at more points of each element, some nearer its faces; CalculiX reports its four interior points, and at nodes a value extrapolated and averaged over the elements round each node. On one displacement field these three readings differ wherever the stress varies quickly across an element, and they come together as the mesh is refined.", "",
             f"Limits: displacement {U_LIMIT:g}%, stress {S_LIMIT:g}%, first three modes {F_LIMIT:g}%. The solvers are judged on every case: displacement, modes and the stress at the same points. The peak is judged where mechfaber-fem itself claims one: its stress check refines the mesh round each hot spot and says CONVERGED (with an error estimate), SINGULAR (still rising at each halving: a sharp corner or edge) or UNSETTLED. **pass**: the solvers agree and a peak mechfaber-fem calls CONVERGED is within {S_LIMIT:g}% of CalculiX's own peak on that mesh. **converged peak more than {S_LIMIT:g}% from CalculiX's**: a miss, counted as one. **converged at the edge of a support's zone**: mechfaber-fem leaves the stress within one element of a support or load out of its peak; here the peak is the edge of that zone with a higher stress inside it, mechfaber-fem says so (`peak_at_band_edge`), and the two programs cannot be compared element by element (CalculiX's figure is given without and with the elements that straddle the edge). **peak not claimed**: mechfaber-fem says SINGULAR or UNSETTLED; both programs' readings are shown and differ, as they must on a mesh that does not resolve the stress. **one mesh, no convergence claimed**: a single unrefined mesh, compared for the solvers only. **solver miss**: the solvers themselves disagree.", ""]
    totals = []
    notes = []
    for title, recs, label in sets:
        if not recs:
            lines += [f"## {title}", "", "Not run.", ""]
            continue
        lines += [f"## {title}", ""] + HEAD
        count = {"pass": 0, "reading": 0, "miss": 0, "none": 0, "edge": 0, "noclaim": 0, "plain": 0}
        for r in recs:
            text, kind = row(label(r), r)
            lines.append(text)
            count[kind] += 1
            if "ccx_solvers_apart_pct" in r:
                notes.append(f"- {label(r)}: CalculiX's direct solver (spooles) and its iterative one differ by {r['ccx_solvers_apart_pct']:.2g}% in displacement; "
                             f"mechfaber-fem is {r['u_diff_spooles_pct']:.2g}% from the first and {r['u_diff_iterative_pct']:.2g}% from the second. mechfaber-fem's residual |K u - f| / |f| by the independent assembly: {r['residual_fem']:.1e}.")
        lines += ["", f"{len(recs)} cases: {count['miss']} solver misses, {count['none']} not compared. Peaks mechfaber-fem calls CONVERGED: {count['pass']} within {S_LIMIT:g}% of CalculiX's, {count['reading']} not, {count['edge']} at the edge of a support's zone (not comparable element by element). "
                      f"Peaks mechfaber-fem does not claim (SINGULAR or UNSETTLED): {count['noclaim']}. One mesh with no claim made: {count['plain']}.", ""]
        totals.append((title, len(recs), count))
    ok = [r for _, recs, _ in sets for r in recs if "error" not in r]
    if ok:
        worst_u = max(ok, key=lambda r: r["u_worst_diff_pct"])
        worst_s = max(ok, key=lambda r: abs(r["vm_same_points_diff_pct"]))
        res = max(r["residual_fem"] for r in ok)
        md = [m for m in (modes_diff(r) for r in ok) if m is not None]
        def gap(r):
            mine, theirs = peaks(r)
            return 100.0 * (mine - theirs) / theirs if theirs > 0 else 0.0

        over = [gap(r) for r in ok]
        edge = [r for r in ok if claim(r) == "CONVERGED" and r.get("peak_at_band_edge")]
        conv = [gap(r) for r in ok if claim(r) == "CONVERGED" and not r.get("peak_at_band_edge")]
        sing = [r for r in ok if claim(r) == "SINGULAR"]
        unset = [r for r in ok if claim(r) == "UNSETTLED"]
        est = [(r.get("peak_error_pct"), abs(gap(r))) for r in ok if claim(r) == "CONVERGED" and not r.get("peak_at_band_edge") and r.get("peak_error_pct") is not None]
        tol = next((r.get("tolerance_pct") for r in ok if r.get("tolerance_pct")), None)
        conv_line = (f"- **Against the {S_LIMIT:g}% limit on peak stress**: of the {len(conv)} solves whose own stress check says CONVERGED, {sum(1 for v in conv if abs(v) <= S_LIMIT)} are within {S_LIMIT:g}% of CalculiX's integration-point peak; the others are {min(conv):+.1f}% to {max(conv):+.1f}% from it (median {sorted(conv)[len(conv) // 2]:+.1f}%). "
                     + (f"mechfaber-fem's CONVERGED here means: the peak's last change and its estimated error are both within {tol:g}%, after two halvings of the mesh at least, and the reading agrees within {tol:g}% with the stress inside its own element. " if tol else "mechfaber-fem's CONVERGED means the peak changed by 10% or less over two halvings of the mesh: a 10% statement. ")
                     + (f"In {sum(1 for e, g in est if g <= max(e, 0.5) + 1.0)} of those {len(est)} the difference from CalculiX is within mechfaber-fem's own error estimate plus 1%. " if est else "")
                     + f"{len(edge)} more are CONVERGED at the edge of a support's zone, which mechfaber-fem flags (`peak_at_band_edge`): the figure there depends on the zone and is not compared. "
                     + f"{len(sing)} solves are SINGULAR (the stress still rising at a sharp corner or a support's edge) and {len(unset)} UNSETTLED: mechfaber-fem gives no converged figure for them, and no solver has one to give at a sharp corner."
                     if conv else "- No solve with a CONVERGED stress check was compared.")
        lines += ["## Summary", "",
                  f"- {len(ok)} solves compared. Worst displacement difference at any node: {worst_u['u_worst_diff_pct']:.2g}% ({worst_u['name']}; where this is above 0.01%, CalculiX's own two solvers disagree, see below). Worst stress difference at the same points: {abs(worst_s['vm_same_points_diff_pct']):.2g}% ({worst_s['name']}).",
                  f"- mechfaber-fem's answers satisfy K u = f, assembled independently in numpy from the deck, to {res:.1e} at worst.",
                  (f"- Natural frequencies: {len(md)} solves compared, worst difference {max(md):.2g}% (against the third solve where CalculiX and mechfaber-fem differed)." if md else "- Natural frequencies: none compared."),
                  conv_line,
                  f"- mechfaber-fem's own peak against CalculiX's integration-point peak on the same mesh: from {min(over):+.1f}% to {max(over):+.1f}%, median {sorted(over)[len(over) // 2]:+.1f}%. mechfaber-fem reads higher because it reads nearer the surface of each element; where the difference is large the mesh is too coarse for the stress there (a sharp corner, or a support's edge), and neither figure is a converged stress.",
                  ""]
    third = [(label(r), r) for _, recs, label in sets for r in recs if "third_hz" in r]
    if third:
        lines += ["## Natural frequencies where the two differed", "",
                  "A third solve of the same deck, independent of both (the mass matrix here is exact for straight-sided elements, so it carries a few tenths of a percent of its own on curved ones).", "",
                  "| Case | mechfaber-fem (Hz) | CalculiX (Hz) | Third solve (Hz) | mechfaber-fem from the third | CalculiX from the third |", "|---|---|---|---|---|---|"]
        for name, r in third:
            f3 = lambda v: ", ".join(f"{x:.5g}" for x in v)
            lines.append(f"| {name} | {f3(r['fem_hz'])} | {f3(r['ccx_hz'])} | {f3(r['third_hz'])} | {r['fem_from_third_pct']:.2g}% | {r['ccx_from_third_pct']:.2g}% |")
        lines += ["", f"mechfaber-fem is within {max(r['fem_from_third_pct'] for _, r in third):.2g}% of the third solve in all {len(third)}; CalculiX is up to {max(r['ccx_from_third_pct'] for _, r in third):.2g}% from it. CalculiX's frequency step factorizes with the same direct solver that loses figures on these meshes in the static step.", ""]
    if notes:
        lines += ["## CalculiX's two solvers", "",
                  "Where CalculiX's default direct solver gave displacements more than 0.01% from mechfaber-fem's, the deck was solved again with CalculiX's iterative solver. Both results are given; the table above uses the nearer one. These are meshes with very thin elements, on which the direct solver loses figures.", ""] + notes + [""]
    open(args.report, "w", encoding="utf-8", newline="\n").write("\n".join(lines))
    for t in totals:
        print(t)


if __name__ == "__main__":
    main()
