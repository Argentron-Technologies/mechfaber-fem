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

"""The same problems, solved by CalculiX.

For each job (a `*.job.json` of the benchmark or real-part runs) mechfaber-fem solves it and writes the
discrete problem it solved (`export_inp`: its mesh, held freedoms and nodal loads) as a CalculiX
deck; CalculiX (`ccx`, here through WSL) solves that deck; and the two answers are set side by
side: the displacement at every node, and the peak von Mises stress over the elements clear of
supports and loads.

What this checks: the element, the assembly, the solve and the stress, against an independent
solver. What it does not: the mesh and the way supports and loads are put on it, which both
solvers share. With --verified the deck is the finest mesh mechfaber-fem's own stress check reached, so
CalculiX's peak on it is a converged reference for the figure mechfaber-fem reports.

    python validation/ccx.py --jobs "validation/out/hole_*.job.json" [--verified] [--report CCX.md]
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def wsl_path(p):
    p = os.path.abspath(p).replace("\\", "/")
    return "/mnt/" + p[0].lower() + p[2:]


def run_ccx(folder, name, threads, timeout):
    cmd = f"cd '{wsl_path(folder)}' && OMP_NUM_THREADS={threads} ccx '{name}' > '{name}.log' 2>&1"
    env = dict(os.environ, MSYS_NO_PATHCONV="1")
    t = time.time()
    try:
        subprocess.run(["wsl", "--", "bash", "-c", cmd], check=False, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return None, f"CalculiX did not finish in {timeout} s"
    dat = os.path.join(folder, name + ".dat")
    if not os.path.exists(dat) or os.path.getsize(dat) == 0:
        tail = ""
        log = os.path.join(folder, name + ".log")
        if os.path.exists(log):
            tail = " | ".join(open(log, errors="replace").read().strip().splitlines()[-3:])
        return None, "CalculiX wrote no results: " + tail[:200]
    return time.time() - t, None


def read_dat(path, nodes, elements):
    """The displacements (nodes x 3) and each element's highest von Mises over its integration points."""
    u = np.zeros((nodes, 3))
    vm = np.zeros(elements)
    mode = None
    with open(path, errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("displacements"):
                mode = "u"
                continue
            if s.startswith("stresses"):
                mode = "s"
                continue
            p = s.split()
            try:
                if mode == "u" and len(p) == 4:
                    u[int(p[0]) - 1] = [float(p[1]), float(p[2]), float(p[3])]
                elif mode == "s" and len(p) == 8:
                    xx, yy, zz, xy, xz, yz = (float(v) for v in p[2:])
                    v = (0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) + 3.0 * (xy * xy + xz * xz + yz * yz)) ** 0.5
                    e = int(p[0]) - 1
                    if v > vm[e]:
                        vm[e] = v
            except ValueError:
                mode = None
    return u, vm


def read_dat_mean(path, elements):
    """Each element's mean von Mises over its integration points (CalculiX's C3D10: four, of equal weight)."""
    s, n = np.zeros(elements), np.zeros(elements)
    mode = None
    with open(path, errors="replace") as f:
        for line in f:
            t = line.strip()
            if t.startswith("stresses"):
                mode = "s"
                continue
            if t.startswith("displacements"):
                mode = None
                continue
            p = t.split()
            if mode == "s" and len(p) == 8:
                try:
                    xx, yy, zz, xy, xz, yz = (float(v) for v in p[2:])
                except ValueError:
                    continue
                e = int(p[0]) - 1
                s[e] += (0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) + 3.0 * (xy * xy + xz * xz + yz * yz)) ** 0.5
                n[e] += 1
    return np.where(n > 0, s / np.maximum(n, 1), 0.0)


def critical_distance(x, tets, mean_vm, keep, at, r):
    """CalculiX's volume-weighted mean von Mises over the elements whose centroid lies within r of at."""
    c = x[tets[:, :4]]
    vol = np.abs(np.einsum("ei,ei->e", np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), c[:, 3] - c[:, 0])) / 6
    cen = c.mean(axis=1)
    inside = keep & (np.linalg.norm(cen - np.asarray(at), axis=1) <= r)
    return float((vol[inside] * mean_vm[inside]).sum() / vol[inside].sum()) if inside.any() else None


def read_frequencies(path):
    """The natural frequencies (Hz) of a deck's frequency step, from CalculiX's eigenvalue table."""
    out, on = [], False
    with open(path, errors="replace") as f:
        for line in f:
            if "E I G E N V A L U E   O U T P U T" in line:
                on = True
                continue
            if on:
                p = line.split()
                if len(p) == 5 and p[0].isdigit():
                    out.append(float(p[3]))
                elif out:
                    break
    return out


def read_frd_stress(path, nodes):
    """CalculiX's stress at the nodes (extrapolated from the integration points and averaged), as von Mises."""
    vm = np.zeros(nodes)
    on = False
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith(" -4  STRESS"):
                on = True
            elif on and line.startswith(" -3"):
                break
            elif on and line.startswith(" -1"):
                k = int(line[3:13]) - 1
                xx, yy, zz, xy, yz, zx = (float(line[13 + 12 * i:25 + 12 * i]) for i in range(6))
                vm[k] = (0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) + 3.0 * (xy * xy + yz * yz + zx * zx)) ** 0.5
    return vm


def read_inp(path):
    nodes, tets, fixed, loads, mat = [], [], [], {}, None
    mode = None
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s.startswith("*"):
                mode = s.split(",")[0].upper()
                continue
            p = s.split(",")
            if mode == "*NODE":
                nodes.append([float(v) for v in p[1:4]])
            elif mode == "*ELEMENT":
                tets.append([int(v) - 1 for v in p[1:11]])
            elif mode == "*BOUNDARY":
                fixed.append(3 * (int(p[0]) - 1) + int(p[1]) - 1)
            elif mode == "*ELASTIC":
                mat = (float(p[0]), float(p[1]))
            elif mode == "*CLOAD":
                loads[3 * (int(p[0]) - 1) + int(p[1]) - 1] = float(p[2])
    return np.array(nodes), np.array(tets), np.array(fixed, dtype=int), loads, mat


EDGES = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]
A4, B4 = 0.5854101966249685, 0.1381966011250105


def residual(x, tets, fixed, loads, mat, u):
    """|K u - f| / |f| over the free freedoms and the loads' work u.f, K u assembled here: a third,
    independent reading of the deck (straight from the element's definition, the 4-point rule),
    which says whose answer solves it."""
    e, nu = mat
    lam, mu = e * nu / ((1 + nu) * (1 - 2 * nu)), e / (2 * (1 + nu))
    n = 3 * len(x)
    out = np.zeros((len(x), 3))
    elvm = np.zeros(len(tets))
    for start in range(0, len(tets), 100000):
        tt = tets[start:start + 100000]
        xe, ue = x[tt], u.reshape(-1, 3)[tt]
        for q in range(4):
            lq = [B4] * 4
            lq[q] = A4
            d = np.zeros((10, 4))
            for i in range(4):
                d[i, i] = 4 * lq[i] - 1
            for k, (i, j) in enumerate(EDGES):
                d[4 + k, i] = 4 * lq[j]
                d[4 + k, j] = 4 * lq[i]
            dl = d[:, 1:] - d[:, [0]]
            jac = np.einsum("eak,aj->ekj", xe, dl)
            det = np.linalg.det(jac)
            g = np.einsum("aj,ejk->eak", dl, np.linalg.inv(jac))
            gu = np.einsum("eai,eak->eik", ue, g)
            tr = np.trace(gu, axis1=1, axis2=2)
            sig = mu * (gu + gu.transpose(0, 2, 1)) + lam * tr[:, None, None] * np.eye(3)
            np.add.at(out, tt, np.einsum("eik,eak->eai", sig, g) * (np.abs(det) / 24.0)[:, None, None])
            dev = sig - (tr * (3 * lam + 2 * mu) / 3.0)[:, None, None] * np.eye(3)
            elvm[start:start + 100000] = np.maximum(elvm[start:start + 100000], np.sqrt(1.5 * np.einsum("eij,eij->e", dev, dev)))
    f = np.zeros(n)
    for k, v in loads.items():
        f[k] = v
    free = np.ones(n, dtype=bool)
    free[fixed] = False
    return float(np.linalg.norm((out.reshape(-1) - f)[free]) / max(np.linalg.norm(f[free]), 1e-300)), float(u.reshape(-1) @ f), elvm


def one(exe, jp, out, verified, threads, timeout):
    name = os.path.basename(jp)[: -len(".job.json")] + ("_v" if verified else "")
    job = json.load(open(jp))
    inp = os.path.join(out, name + ".inp")
    for stale in (inp, inp[:-4] + ".dat", inp[:-4] + ".fem.json"):
        if os.path.exists(stale):
            os.replace(stale, stale + ".old")
    job.update(export_inp=inp.replace("\\", "/"), verify_stress=verified, verify_mesh=False, buckling=False)
    if job.get("op") == "fea":
        job["modes"] = 0 if verified else 3
    jq, rq = os.path.join(out, name + ".job.json"), os.path.join(out, name + ".res.json")
    json.dump(job, open(jq, "w"))
    rec = {"name": name, "verified": verified}
    t = time.time()
    subprocess.run([exe, jq, rq], check=False, stderr=subprocess.DEVNULL)
    rec["fem_s"] = round(time.time() - t, 1)
    try:
        a = json.load(open(rq))
    except (OSError, ValueError):
        a = {"ok": False, "error": "mechfaber-fem wrote no answer"}
    if not a.get("ok"):
        rec["error"] = "mechfaber-fem: " + str(a.get("error", ""))[:200]
        return rec
    res = a["result"]
    rec["fem_reported_mpa"] = res.get("max_von_mises_mpa", res.get("peak_mpa"))
    chk = res.get("stress_check") or res
    for k in ("tolerance_pct", "peak_error_pct", "peak_at_band_edge"):
        rec[k] = chk.get(k)
    rec["degenerate"] = (res.get("degenerate_elements") or {}).get("count", (res.get("coarse", {}).get("mesh") or {}).get("degenerate_elements"))
    rec["cleaned"] = (res.get("input") or {}).get("cleaned")
    rec["fem_hz"] = [f for f in (res.get("frequencies_hz") or []) if isinstance(f, (int, float))][:3]
    rec["status"] = chk.get("status")
    side = json.load(open(inp[:-4] + ".fem.json"))
    nodes, elements = side["nodes"], side["elements"]
    rec.update(nodes=nodes, elements=elements)
    took, err = run_ccx(out, name, threads, timeout)
    if err:
        rec["error"] = err
        return rec
    rec["ccx_s"] = round(took, 1)
    u, vm = read_dat(inp[:-4] + ".dat", nodes, elements)
    rec["ccx_hz"] = read_frequencies(inp[:-4] + ".dat")[:3]
    uf = np.array(side["u"]).reshape(nodes, 3)
    x, tets, fixed, loads, mat = read_inp(inp)
    # (the third value: mechfaber-fem's displacements read as stress at CalculiX's own integration points)
    rec["residual_fem"], rec["work_fem"], same = residual(x, tets, fixed, loads, mat, uf)
    rec["residual_ccx"], rec["work_ccx"], _ = residual(x, tets, fixed, loads, mat, u)
    rec["ccx_solver"] = "spooles"
    if np.abs(u - uf).max() > 1e-4 * np.abs(uf).max():
        # CalculiX's direct solver loses figures on a mesh with very thin elements: its iterative one, then
        text = open(inp).read().replace("*STATIC\n", "*STATIC, SOLVER=ITERATIVE CHOLESKY\n")
        open(os.path.join(out, name + "_it.inp"), "w").write(text)
        took2, err2 = run_ccx(out, name + "_it", threads, timeout)
        if not err2:
            u2, vm2 = read_dat(os.path.join(out, name + "_it.dat"), nodes, elements)
            r2, w2, _ = residual(x, tets, fixed, loads, mat, u2)
            rec["residual_ccx_spooles"] = rec["residual_ccx"]
            top = np.abs(uf).max()
            # CalculiX's two solvers against each other, and each against mechfaber-fem: said, not hidden
            rec["ccx_solvers_apart_pct"] = float(100.0 * np.abs(u2 - u).max() / top)
            rec["u_diff_spooles_pct"] = float(100.0 * np.abs(u - uf).max() / top)
            rec["u_diff_iterative_pct"] = float(100.0 * np.abs(u2 - uf).max() / top)
            if rec["u_diff_iterative_pct"] < rec["u_diff_spooles_pct"]:
                u, vm = u2, vm2
                rec.update(residual_ccx=r2, work_ccx=w2, ccx_solver="iterative Cholesky", ccx_s=round(took + took2, 1))
                inp = os.path.join(out, name + "_it.inp")
    rec["work_diff_pct"] = 100.0 * (rec["work_fem"] - rec["work_ccx"]) / rec["work_ccx"] if rec["work_ccx"] else 0.0
    scale = np.abs(uf).max()
    rec["u_max_mm"] = float(np.linalg.norm(uf, axis=1).max())
    rec["u_ccx_max_mm"] = float(np.linalg.norm(u, axis=1).max())
    rec["u_worst_diff_pct"] = float(100.0 * np.abs(u - uf).max() / scale) if scale > 0 else 0.0
    clear = ~np.array(side["el_near_bc"], dtype=bool)
    vf = np.array(side["el_vm"])
    rec["masked"] = bool(clear.any())
    if not clear.any():
        # a thin body held over a whole face: every element is by a support, and all are compared
        clear = np.ones(elements, dtype=bool)
    judged = np.array(side.get("el_vm_judged") or [], dtype=float)
    if judged.size == elements and (judged > 0).any():
        # mechfaber-fem's own peak on this mesh (its judged points), and CalculiX's in every element that holds one:
        # where an element straddles the edge of a support's zone the two differ from the strict figures
        rec["vm_fem_judged_mpa"] = float(judged.max())
        rec["vm_ccx_wide_mpa"] = float(vm[judged > 0].max())
    if clear.any():
        rec["vm_fem_mpa"] = float(vf[clear].max())
        rec["vm_ccx_mpa"] = float(vm[clear].max())
        rec["vm_diff_pct"] = 100.0 * (rec["vm_fem_mpa"] - rec["vm_ccx_mpa"]) / rec["vm_ccx_mpa"] if rec["vm_ccx_mpa"] > 0 else 0.0
        # element by element, among those that matter (above a tenth of the peak)
        big = clear & (vm > 0.1 * rec["vm_ccx_mpa"])
        rec["vm_worst_element_pct"] = float(100.0 * np.abs(vf[big] - vm[big]).max() / rec["vm_ccx_mpa"]) if big.any() else 0.0
        # the same points in both: mechfaber-fem's displacements read where CalculiX reads its stress
        rec["vm_same_points_mpa"] = float(same[clear].max())
        rec["vm_same_points_diff_pct"] = 100.0 * (rec["vm_same_points_mpa"] - rec["vm_ccx_mpa"]) / rec["vm_ccx_mpa"] if rec["vm_ccx_mpa"] > 0 else 0.0
        rec["vm_same_points_worst_element_pct"] = float(100.0 * np.abs(same[big] - vm[big]).max() / rec["vm_ccx_mpa"]) if big.any() else 0.0
        # the critical-distance stress round each refined spot, CalculiX's (element means, the elements whose
        # centroid is within the radius) beside mechfaber-fem's own (integration points within it)
        spots = (chk.get("spots") or []) if isinstance(chk, dict) else []
        if any(isinstance(sp.get("critical_distance"), dict) for sp in spots):
            dat = inp[:-4] + ".dat"
            if rec.get("u_diff_iterative_pct") is not None and rec["u_diff_iterative_pct"] < rec.get("u_diff_spooles_pct", 1e9):
                dat = os.path.join(out, name + "_it.dat")
            mv = read_dat_mean(dat, elements)
            rec["critical_distance"] = []
            for sp in spots:
                cd = sp.get("critical_distance")
                if not isinstance(cd, dict):
                    continue
                theirs = critical_distance(x, tets, mv, clear, sp["at_mm"], cd["radius_mm"])
                rec["critical_distance"].append({"at_mm": sp["at_mm"], "state": sp.get("state"), "fem_mpa": cd["mpa"], "fem_state": cd["state"], "ccx_mpa": theirs,
                                                 "diff_pct": None if not theirs else 100.0 * (cd["mpa"] - theirs) / theirs})
        rec["judged"] = chk.get("judged") if isinstance(chk, dict) else None
        # CalculiX's own reading at the nodes (extrapolated, averaged): over the nodes clear of supports and loads
        frd = inp[:-4] + ".frd"
        if os.path.exists(frd):
            nv = read_frd_stress(frd, nodes)
            near_nodes = np.zeros(nodes, dtype=bool)
            if rec["masked"]:
                near_nodes[np.unique(tets[~clear])] = True
            if (~near_nodes).any():
                rec["vm_ccx_nodes_mpa"] = float(nv[~near_nodes].max())
    else:
        rec["error"] = "no element clear of the supports and loads"
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=os.path.join(os.path.dirname(HERE), "artifacts", "cargo", "release", "mechfaber-fem" + (".exe" if os.name == "nt" else "")))
    ap.add_argument("--jobs", nargs="+", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "out", "ccx"))
    ap.add_argument("--verified", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--save", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    paths = sorted(p for pat in args.jobs for p in glob.glob(pat))
    done = []
    for jp in paths:
        rec = one(os.path.abspath(args.exe), jp, args.out, args.verified, args.threads, args.timeout)
        done.append(rec)
        if "error" in rec:
            print(f"{rec['name']}: {rec['error']}", flush=True)
        else:
            print(f"{rec['name']}: {rec['elements']} el | u {rec['u_max_mm']:.5g} mm, worst node {rec['u_worst_diff_pct']:.2g}%, work {rec['work_diff_pct']:+.2g}% | "
                  f"residual mechfaber-fem {rec['residual_fem']:.1e} ccx {rec['residual_ccx']:.1e} ({rec['ccx_solver']}) | "
                  f"vM mechfaber-fem {rec['vm_fem_mpa']:.5g} ccx points {rec['vm_ccx_mpa']:.5g} nodes {rec.get('vm_ccx_nodes_mpa', 0):.5g}, same points {rec['vm_same_points_diff_pct']:+.2g}% | "
                  f"mechfaber-fem {rec['fem_s']} s, ccx {rec['ccx_s']} s", flush=True)
        if args.save:
            json.dump(done, open(args.save, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
