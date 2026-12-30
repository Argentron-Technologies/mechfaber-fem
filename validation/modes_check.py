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

"""A third reading of the natural frequencies, where mechfaber-fem and CalculiX differ: K and M assembled here
from the deck (the element's definition; the mass exact for a straight-sided element) and solved by
scipy's shift-invert Lanczos with a sparse LU factorization.

    python validation/modes_check.py validation/out/ccx/parts_plain.json [--limit 60000]
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ccx  # noqa: E402


def reference_mass():
    """The 10 x 10 integral of N_a N_b over a tetrahedron of volume 1 (barycentric monomials, exactly)."""
    pairs = [(i, i) for i in range(4)] + [tuple(sorted(e)) for e in ccx.EDGES]   # the quadratic monomials L_i L_j
    index = {p: k for k, p in enumerate(pairs)}
    shape = np.zeros((10, 10))
    for i in range(4):                       # corner: L_i (2 L_i - 1) = L_i^2 - sum_{k != i} L_i L_k
        shape[i, index[(i, i)]] = 1.0
        for k in range(4):
            if k != i:
                shape[i, index[tuple(sorted((i, k)))]] -= 1.0
    for q, e in enumerate(ccx.EDGES):        # mid-edge: 4 L_i L_j
        shape[4 + q, index[tuple(sorted(e))]] = 4.0
    gram = np.zeros((10, 10))
    for a, pa in enumerate(pairs):
        for b, pb in enumerate(pairs):
            ex = [0, 0, 0, 0]
            for i in pa + pb:
                ex[i] += 1
            gram[a, b] = 6.0 * math.prod(math.factorial(v) for v in ex) / math.factorial(7)
    return shape @ gram @ shape.T


def frequencies(inp, count=3):
    x, tets, fixed, _, mat = ccx.read_inp(inp)
    rho = None
    lines = open(inp).read().splitlines()
    for k, line in enumerate(lines):
        if line.strip().upper().startswith("*DENSITY"):
            rho = float(lines[k + 1].split(",")[0])
    e, nu = mat
    lam, mu = e * nu / ((1 + nu) * (1 - 2 * nu)), e / (2 * (1 + nu))
    ne = len(tets)
    xe = x[tets]
    ke = np.zeros((ne, 10, 3, 10, 3))
    for q in range(4):
        lq = [ccx.B4] * 4
        lq[q] = ccx.A4
        d = np.zeros((10, 4))
        for i in range(4):
            d[i, i] = 4 * lq[i] - 1
        for k, (i, j) in enumerate(ccx.EDGES):
            d[4 + k, i] = 4 * lq[j]
            d[4 + k, j] = 4 * lq[i]
        dl = d[:, 1:] - d[:, [0]]
        jac = np.einsum("eak,aj->ekj", xe, dl)
        w = np.abs(np.linalg.det(jac)) / 24.0
        g = np.einsum("aj,ejk->eak", dl, np.linalg.inv(jac))
        ke += lam * np.einsum("e,eai,ebj->eaibj", w, g, g)
        ke += mu * np.einsum("e,eaj,ebi->eaibj", w, g, g)
        dots = np.einsum("e,eak,ebk->eab", w, g, g)
        for i in range(3):
            ke[:, :, i, :, i] += mu * dots
    c = xe[:, :4]
    vol = np.abs(np.einsum("ei,ei->e", np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), c[:, 3] - c[:, 0])) / 6.0
    m10 = reference_mass()
    me = np.zeros((ne, 10, 3, 10, 3))
    for i in range(3):
        me[:, :, i, :, i] = rho * vol[:, None, None] * m10[None]
    dofs = (3 * tets[:, :, None] + np.arange(3)[None, None, :]).reshape(ne, 30)
    rows = np.repeat(dofs, 30, axis=1).reshape(-1)
    cols = np.tile(dofs, (1, 30)).reshape(-1)
    n = 3 * len(x)
    kmat = sp.csc_matrix((ke.reshape(-1), (rows, cols)), shape=(n, n))
    mmat = sp.csc_matrix((me.reshape(-1), (rows, cols)), shape=(n, n))
    free = np.ones(n, dtype=bool)
    free[fixed] = False
    idx = np.where(free)[0]
    kf, mf = kmat[idx][:, idx], mmat[idx][:, idx]
    vals = spla.eigsh(kf, k=count, M=mf, sigma=0.0, which="LM", return_eigenvectors=False)
    return sorted(float(math.sqrt(max(v, 0.0)) / (2 * math.pi)) for v in vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("saved")
    ap.add_argument("--limit", type=int, default=60000)
    args = ap.parse_args()
    folder = os.path.dirname(os.path.abspath(args.saved))
    recs = json.load(open(args.saved))
    for r in recs:
        a, b = r.get("fem_hz") or [], r.get("ccx_hz") or []
        if not a or not b or max(abs(p - q) / q for p, q in zip(a, b)) <= 0.001 or r["elements"] > args.limit:
            continue
        third = frequencies(os.path.join(folder, r["name"] + ".inp"))
        r["third_hz"] = third
        r["fem_from_third_pct"] = max(abs(p - q) / q * 100 for p, q in zip(a, third))
        r["ccx_from_third_pct"] = max(abs(p - q) / q * 100 for p, q in zip(b, third))
        print(r["name"], "mechfaber-fem", a, "| CalculiX", [round(v, 2) for v in b], "| here", [round(v, 2) for v in third],
              f"| mechfaber-fem {r['fem_from_third_pct']:.2g}% off, CalculiX {r['ccx_from_third_pct']:.2g}% off", flush=True)
    json.dump(recs, open(args.saved, "w"), indent=1)


if __name__ == "__main__":
    main()
