# mechfaber-femx: MechFaber's finite element engine
# Copyright (c) 2026-27 Argentron Technologies Private Limited,
# to the extent copyright applies.
# SPDX-License-Identifier: AGPL-3.0-only
#
# This file is part of mechfaber-femx, which is free software: you can redistribute it
# and/or modify it under the terms of the GNU Affero General Public License, version 3
# only, as published by the Free Software Foundation. It is distributed WITHOUT ANY
# WARRANTY; see the file LICENSE for more details.
#
# Alternatively, this file may be used under the terms of a written commercial licence
# agreement with Argentron Technologies Private Limited. See the file NOTICE.

"""Test solids as FEA surface files: a plane outline of lines, arcs and ellipse arcs, extruded.

An outline is a closed counter-clockwise loop of segments; each segment becomes one B-rep face per
layer (a plane, a cylinder, or freeform for an ellipse), then the bottom and the top. Face indices:
segment s of layer k is `s + k * len(segments)`; bottom is `layers * len(segments)`, top one more.
"""
import json
import math


def line(p, q):
    return {"kind": "line", "pts": [p, q]}


def arc(c, r, a0, a1, n=48):
    """From angle a0 to a1 (degrees) about c; a1 < a0 runs clockwise."""
    pts = [(c[0] + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)), c[1] + r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]
    return {"kind": "arc", "pts": pts, "c": c, "r": r}


def ellipse(a, b, a0, a1, n=96):
    """A piece of (x/a)^2 + (y/b)^2 = 1 from parameter angle a0 to a1 (degrees)."""
    pts = [(a * math.cos(math.radians(a0 + (a1 - a0) * i / n)), b * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]
    return {"kind": "ellipse", "pts": pts}


def _ears(poly):
    """Ear clipping of a simple counter-clockwise polygon: triangles as index triples."""
    idx = list(range(len(poly)))
    out = []

    def area2(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def inside(p, a, b, c):
        return area2(a, b, p) > 1e-12 and area2(b, c, p) > 1e-12 and area2(c, a, p) > 1e-12

    guard = 0
    while len(idx) > 3 and guard < 100000:
        guard += 1
        best = None
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = poly[i0], poly[i1], poly[i2]
            if area2(a, b, c) <= 1e-12:
                continue
            if any(inside(poly[j], a, b, c) for j in idx if j not in (i0, i1, i2)):
                continue
            # the best-shaped ear, so that the caps are not all slivers
            e = [math.dist(a, b), math.dist(b, c), math.dist(c, a)]
            q = area2(a, b, c) / (max(e) ** 2)
            if best is None or q > best[0]:
                best = (q, k, (i0, i1, i2))
        if best is None:
            raise ValueError("the outline is not a simple counter-clockwise polygon")
        out.append(best[2])
        idx.pop(best[1])
    out.append(tuple(idx))
    return out


def extrude(segments, zs, path, chordal=None):
    """Write the surface file; returns {'faces': n, 'bottom': i, 'top': j, 'volume': v}."""
    ring, seg_of = [], []
    for s, seg in enumerate(segments):
        for p in seg["pts"][:-1]:
            ring.append((float(p[0]), float(p[1])))
            seg_of.append(s)
    n, ns, nl = len(ring), len(segments), len(zs) - 1
    for s, seg in enumerate(segments):
        nxt = segments[(s + 1) % ns]["pts"][0]
        if math.dist(seg["pts"][-1], nxt) > 1e-9:
            raise ValueError(f"segment {s} does not end where the next begins")
    positions = [[x, y, z] for z in zs for (x, y) in ring]
    tris, tri_face = [], []
    for k in range(nl):
        for i in range(n):
            j = (i + 1) % n
            b0, b1, t0, t1 = k * n + i, k * n + j, (k + 1) * n + i, (k + 1) * n + j
            tris += [[b0, b1, t1], [b0, t1, t0]]
            tri_face += [seg_of[i] + k * ns] * 2
    caps = _ears(ring)
    bottom, top = nl * ns, nl * ns + 1
    for a, b, c in caps:
        tris.append([a, c, b])
        tri_face.append(bottom)
        tris.append([nl * n + a, nl * n + b, nl * n + c])
        tri_face.append(top)
    faces = []
    for k in range(nl):
        for seg in segments:
            p, q = seg["pts"][0], seg["pts"][-1]
            if seg["kind"] == "line":
                d = (q[0] - p[0], q[1] - p[1])
                l = math.hypot(*d)
                faces.append({"surface": "plane", "normal": [d[1] / l, -d[0] / l, 0.0], "point": [p[0], p[1], zs[k]]})
            elif seg["kind"] == "arc":
                faces.append({"surface": "cylinder", "origin": [seg["c"][0], seg["c"][1], zs[0]], "axis": [0.0, 0.0, 1.0], "radius": seg["r"]})
            else:
                faces.append({"surface": "freeform"})
    faces.append({"surface": "plane", "normal": [0.0, 0.0, -1.0], "point": [ring[0][0], ring[0][1], zs[0]]})
    faces.append({"surface": "plane", "normal": [0.0, 0.0, 1.0], "point": [ring[0][0], ring[0][1], zs[-1]]})
    area = 0.5 * sum(ring[i][0] * ring[(i + 1) % n][1] - ring[(i + 1) % n][0] * ring[i][1] for i in range(n))
    surface = {"format": "mechfaber-fea-surface", "version": 1, "units": "mm", "positions": positions, "triangles": tris, "tri_face": tri_face,
               "weld_distance": 1e-6 * max(abs(v) for p in positions for v in p), "faces": faces, "volume_mm3": area * (zs[-1] - zs[0])}
    if chordal:
        surface["chordal_mm"] = chordal
    json.dump(surface, open(path, "w"))
    return {"faces": len(faces), "bottom": bottom, "top": top, "segments": ns, "volume": area * (zs[-1] - zs[0])}
