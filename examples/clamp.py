# mechfaber-fem: MechFaber's finite element engine
# Copyright (c) 2026-27 Argentron Technologies Private Limited, to the extent copyright applies.
#
# SPDX-License-Identifier: AGPL-3.0-only
#
# This file is part of mechfaber-fem, which is free software: you can redistribute it
# and/or modify it under the terms of the GNU Affero General Public License, version 3
# only, as published by the Free Software Foundation. It is distributed WITHOUT ANY
# WARRANTY; see the file LICENSE for more details.
#
# Alternatively, this file may be used under the terms of a written commercial licence
# agreement with Argentron Technologies Private Limited. See the file NOTICE.

"""A steel C-clamp frame pulled open by 2 kN, against curved-beam theory.

    python examples/clamp.py [--exe artifacts/cargo/release/mechfaber-fem] [--out a folder]
"""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "validation"))
import geom  # noqa: E402  (writes the part's surface file)

INNER, OUTER, ARM, THICK = 25.0, 50.0, 45.0, 14.0  # mm
FORCE = 2000.0  # N, up on the end of the upper arm; the end of the lower arm is held


def job(folder, **more):
    """Write the part's surface into the folder; return the job for it."""
    outline = [
        geom.line((0, -OUTER), (ARM, -OUTER)), geom.line((ARM, -OUTER), (ARM, -INNER)), geom.line((ARM, -INNER), (0, -INNER)),
        geom.arc((0, 0), INNER, 270, 90),
        geom.line((0, INNER), (ARM, INNER)), geom.line((ARM, INNER), (ARM, OUTER)), geom.line((ARM, OUTER), (0, OUTER)),
        geom.arc((0, 0), OUTER, 90, 270),
    ]
    geom.extrude(outline, [0.0, THICK], os.path.join(folder, "clamp.surface.json"))
    return {
        "contract": 1, "op": "fea",
        "surfaces": ["clamp.surface.json"], "size_mm": 4,
        "material": {"e_mpa": 210000, "nu": 0.3, "density_g_cm3": 7.85, "yield_mpa": 355},
        "supports": [{"name": "lower arm", "faces": [1]}],
        "loads": [{"name": "upper arm", "faces": [5], "force_n": [0, FORCE, 0]}],
        "probes": [{"name": "inside", "at": [-INNER, 0, THICK / 2]}],
        **more,
    }


def theory():
    """Winkler's curved beam: the stress at the inside of the bend, MPa."""
    h = OUTER - INNER
    area, middle = h * THICK, (INNER + OUTER) / 2
    neutral = h / math.log(OUTER / INNER)
    moment = FORCE * (ARM + middle)
    return FORCE / area + moment * (neutral - INNER) / (area * (middle - neutral) * INNER)


def solve(exe, folder, **more):
    said, answer = os.path.join(folder, "clamp.json"), os.path.join(folder, "clamp.result.json")
    with open(said, "w", encoding="utf-8") as f:
        json.dump(job(folder, **more), f, indent=1)
    subprocess.run([os.path.abspath(exe), said, answer], cwd=folder, check=False)
    with open(answer, encoding="utf-8") as f:
        reply = json.load(f)
    if not reply["ok"]:
        sys.exit(reply["error"])
    return reply["result"]


def main():
    program = "mechfaber-fem.exe" if os.name == "nt" else "mechfaber-fem"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", default=os.path.join(ROOT, "artifacts", "cargo", "release", program))
    ap.add_argument("--out", help="keep the job, the surface and the result in this folder")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as scratch:
        folder = os.path.abspath(args.out or scratch)
        os.makedirs(folder, exist_ok=True)
        result = solve(args.exe, folder)
    stress, hand = result["probes"]["inside"]["stress_mpa"]["yy"], theory()
    print(f"stress inside the bend: {stress:.1f} MPa, curved-beam theory {hand:.1f} MPa ({100 * (stress / hand - 1):+.1f}%)")
    print(f"the arm's end moves {result['max_displacement_mm']:.3f} mm; {result['elements']} elements")
    if abs(stress / hand - 1) > 0.05:
        sys.exit("more than 5% from theory")


if __name__ == "__main__":
    main()
