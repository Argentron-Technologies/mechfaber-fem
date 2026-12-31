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

"""mechfaber-fem's own linear solver against FieldCraft's (`fieldcraft-solver::solve_static`) on the same problems.

    python -I validation/engines.py [--exe ...] [--jobs "validation/out/parts/*_[012].job.json" ...] [--report validation/ENGINES.md]

Each job is solved twice, each in its own process (so each one's peak memory is its own): once by
mechfaber-fem's solver, once with `"solver": "fieldcraft"`, which builds the same mesh, loads and supports
as a FieldCraft model and calls its static solve. Mesh, loads, supports and the stress read
afterwards are the same code in both; only the solve differs. Reported: wall time, the solve's
own time, peak memory, and how far apart the answers are.
"""

import argparse
import glob
import json
import os
import statistics
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def run(exe, job, out, tag, timeout):
    jp, rp = os.path.join(out, tag + ".job.json"), os.path.join(out, tag + ".res.json")
    json.dump(job, open(jp, "w"))
    if os.path.exists(rp):
        os.replace(rp, rp + ".old")
    t = time.time()
    try:
        subprocess.run([exe, jp, rp], check=False, stderr=subprocess.DEVNULL, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"error": f"not finished in {timeout} s", "wall_s": timeout}
    wall = time.time() - t
    try:
        a = json.load(open(rp))
    except (OSError, ValueError):
        return {"error": "no answer (it stopped)", "wall_s": wall}
    if not a.get("ok"):
        return {"error": str(a.get("error"))[:200], "wall_s": wall, "peak_mb": a.get("peak_mb")}
    r = a["result"]
    tm = r.get("timings_ms") or {}
    solve_ms = tm.get("fieldcraft_solve") if "fieldcraft_solve" in tm else tm.get("solve", tm.get("factor", 0) + tm.get("solve", 0))
    return {"wall_s": wall, "peak_mb": a.get("peak_mb"), "elements": r.get("elements"), "dofs": r.get("dofs"),
            "u": r.get("max_displacement_mm"), "ld": r.get("load_displacement_mm"), "vm": r.get("max_von_mises_mpa"), "solve_ms": solve_ms, "timings": tm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=os.path.join(os.path.dirname(HERE), "artifacts", "cargo", "release", "mechfaber-fem" + (".exe" if os.name == "nt" else "")))
    ap.add_argument("--jobs", nargs="+", default=[os.path.join(HERE, "out", "parts", "*_[012].job.json")])
    ap.add_argument("--out", default=os.path.join(HERE, "out", "engines"))
    ap.add_argument("--report", default=os.path.join(HERE, "ENGINES.md"))
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=1800)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    version = subprocess.run([args.exe, "--version"], capture_output=True, text=True).stdout.strip()
    paths = sorted({p for pat in args.jobs for p in glob.glob(pat)})
    rows = []
    for jp in paths:
        name = os.path.basename(jp)[: -len(".job.json")]
        job = json.load(open(jp))
        job.update(verify_stress=False, verify_mesh=False, buckling=False, modes=0, threads=args.threads)
        job.pop("export_inp", None)
        a = run(args.exe, dict(job), args.out, name + ".mechfaber-fem", args.timeout)
        b = run(args.exe, dict(job, solver="fieldcraft"), args.out, name + ".fc", args.timeout)
        row = {"name": name, "mechfaber-fem": a, "fieldcraft": b}
        if "error" not in a and "error" not in b:
            row["u_diff_pct"] = 100 * abs(a["u"] - b["u"]) / max(abs(a["u"]), 1e-30)
            row["vm_diff_pct"] = 100 * abs(a["vm"] - b["vm"]) / max(abs(a["vm"]), 1e-30)
        rows.append(row)
        f = lambda r, k, fmt: (fmt.format(r[k]) if r.get(k) is not None else "-")
        print(f"{name}: {a.get('elements', '-')} el | mechfaber-fem {f(a, 'wall_s', '{:.1f}')} s {f(a, 'peak_mb', '{:.0f}')} MB | fieldcraft {f(b, 'wall_s', '{:.1f}')} s {f(b, 'peak_mb', '{:.0f}')} MB"
              + (f" | u apart {row['u_diff_pct']:.1e}% vM apart {row['vm_diff_pct']:.1e}%" if "u_diff_pct" in row else f" | {a.get('error', '')} {b.get('error', '')}"), flush=True)
    json.dump(rows, open(os.path.join(args.out, "engines.json"), "w"), indent=1)
    ok = [r for r in rows if "u_diff_pct" in r]
    lines = ["# mechfaber-fem's solver against FieldCraft's", "",
             f"Engine: {version}. Made by `validation/engines.py`. Each problem solved twice, each in its own process: mechfaber-fem's own linear solve, then FieldCraft's "
             "`solve_static` on the same mesh, loads and supports (the job's `\"solver\": \"fieldcraft\"`). Everything else (meshing, loads, the stress read after) is the same code; "
             "the wall time and the peak memory are the whole process's, so the difference between the two is the solve's. Static only: no modes, buckling or stress check.", "",
             "| Case | Elements | DOFs | mechfaber-fem: wall s / solve s / peak MB | FieldCraft: wall s / solve s / peak MB | time ratio | memory ratio | displacement apart | von Mises apart |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        a, b = r["mechfaber-fem"], r["fieldcraft"]
        if "u_diff_pct" not in r:
            lines.append(f"| {r['name']} | {a.get('elements', '')} | | {a.get('error', '')} | {b.get('error', '')} | | | | |")
            continue
        lines.append(f"| {r['name']} | {a['elements']} | {a['dofs']} | {a['wall_s']:.1f} / {(a['solve_ms'] or 0) / 1e3:.2f} / {a['peak_mb']:.0f} | {b['wall_s']:.1f} / {(b['solve_ms'] or 0) / 1e3:.2f} / {b['peak_mb']:.0f} | "
                     f"{b['wall_s'] / a['wall_s']:.2f}x | {b['peak_mb'] / a['peak_mb']:.2f}x | {r['u_diff_pct']:.1e}% | {r['vm_diff_pct']:.1e}% |")
    if ok:
        gm = lambda v: statistics.geometric_mean(v)
        lines += ["", f"{len(ok)} of {len(rows)} solved by both. FieldCraft against mechfaber-fem, geometric mean: wall time {gm([r['fieldcraft']['wall_s'] / r['mechfaber-fem']['wall_s'] for r in ok]):.2f}x, "
                  f"solve time {gm([max(r['fieldcraft']['solve_ms'] or 1, 1) / max(r['mechfaber-fem']['solve_ms'] or 1, 1) for r in ok]):.2f}x, peak memory {gm([r['fieldcraft']['peak_mb'] / r['mechfaber-fem']['peak_mb'] for r in ok]):.2f}x. "
                  f"Largest difference in the answers: displacement {max(r['u_diff_pct'] for r in ok):.1e}%, von Mises {max(r['vm_diff_pct'] for r in ok):.1e}%."]
    open(args.report, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    print("report:", args.report)


if __name__ == "__main__":
    main()
