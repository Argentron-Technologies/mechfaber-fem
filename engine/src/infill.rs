// mechfaber-fem: MechFaber's finite element engine
// Copyright (c) 2026-27 Argentron Technologies Private Limited,
// to the extent copyright applies.
// SPDX-License-Identifier: AGPL-3.0-only
//
// This file is part of mechfaber-fem, which is free software: you can redistribute it
// and/or modify it under the terms of the GNU Affero General Public License, version 3
// only, as published by the Free Software Foundation. It is distributed WITHOUT ANY
// WARRANTY; see the file LICENSE for more details.
//
// Alternatively, this file may be used under the terms of a written commercial licence
// agreement with Argentron Technologies Private Limited. See the file NOTICE.

//! A printed part is a solid SHELL (perimeters and top/bottom skin, shell_mm thick) round a
//! sparse CORE (infill) - the earlier solver's infill.cpp. Whether a point is in the shell is its
//! distance to the part's surface: the boundary triangles of the mesh (their corners), hashed in
//! a grid of cells at least shell_mm across, so a query looks at its own cell and the 26 round it.

use std::collections::HashMap;

use serde_json::Value;

use crate::quad::P;

#[derive(Clone, Copy, Debug)]
pub struct Infill {
    pub on: bool,
    pub fraction: f64,
    pub shell_mm: f64,
    pub stiffness_exponent: f64,
    pub strength_exponent: f64,
    /// The core's stiffness and strength as shares of the solid's, as measured: they stand before the powers.
    pub measured: [Option<f64>; 2],
}

impl Infill {
    pub fn of(j: &Value) -> Infill {
        Infill::from(j.get("material").and_then(|m| m.get("infill")))
    }

    /// From a material's own `infill`.
    pub fn from(f: Option<&Value>) -> Infill {
        let mut i = Infill { on: false, fraction: 1.0, shell_mm: 1.2, stiffness_exponent: 1.5, strength_exponent: 1.5, measured: [None; 2] };
        let Some(f) = f.filter(|f| f.is_object()) else { return i };
        let mut frac = f.get("fraction").and_then(Value::as_f64).unwrap_or(1.0);
        if frac > 1.0 {
            frac /= 100.0; // a percent
        }
        i.fraction = frac.clamp(0.0, 1.0);
        i.shell_mm = f.get("shell_mm").and_then(Value::as_f64).unwrap_or(1.2);
        i.stiffness_exponent = f.get("stiffness_exponent").and_then(Value::as_f64).unwrap_or(1.5);
        i.strength_exponent = f.get("strength_exponent").and_then(Value::as_f64).unwrap_or(1.5);
        i.measured = ["stiffness_ratio", "strength_ratio"].map(|k| f.get(k).and_then(Value::as_f64).filter(|v| *v > 0.0 && *v <= 1.0));
        i.on = i.fraction < 1.0 && i.shell_mm > 0.0;
        i
    }
    pub fn stiffness_ratio(&self) -> f64 {
        if self.on { self.measured[0].unwrap_or(self.fraction.powf(self.stiffness_exponent)) } else { 1.0 }
    }
    pub fn strength_ratio(&self) -> f64 {
        if self.on { self.measured[1].unwrap_or(self.fraction.powf(self.strength_exponent)) } else { 1.0 }
    }
}

fn sq(v: f64) -> f64 {
    v * v
}

/// Squared distance from p to triangle abc (Ericson, Real-Time Collision Detection 5.1.5).
pub fn tri_dist2(p: P, a: P, b: P, c: P) -> f64 {
    let dot = |u: P, v: P| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let sub = |u: P, v: P| [u[0] - v[0], u[1] - v[1], u[2] - v[2]];
    let d2 = |q: P| sq(p[0] - q[0]) + sq(p[1] - q[1]) + sq(p[2] - q[2]);
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let (d1, d2v) = (dot(ab, ap), dot(ac, ap));
    if d1 <= 0.0 && d2v <= 0.0 {
        return d2(a);
    }
    let bp = sub(p, b);
    let (d3, d4) = (dot(ab, bp), dot(ac, bp));
    if d3 >= 0.0 && d4 <= d3 {
        return d2(b);
    }
    let vc = d1 * d4 - d3 * d2v;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return d2([a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]]);
    }
    let cp = sub(p, c);
    let (d5, d6) = (dot(ab, cp), dot(ac, cp));
    if d6 >= 0.0 && d5 <= d6 {
        return d2(c);
    }
    let vb = d5 * d2v - d1 * d6;
    if vb <= 0.0 && d2v >= 0.0 && d6 <= 0.0 {
        let w = d2v / (d2v - d6);
        return d2([a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return d2([b[0] + w * (c[0] - b[0]), b[1] + w * (c[1] - b[1]), b[2] + w * (c[2] - b[2])]);
    }
    let denom = 1.0 / (va + vb + vc);
    let (v, w) = (vb * denom, vc * denom);
    d2([a[0] + ab[0] * v + ac[0] * w, a[1] + ab[1] * v + ac[1] * w, a[2] + ab[2] * v + ac[2] * w])
}

/// The part's surface, for "is this point within `depth` of it".
pub struct Skin {
    depth: f64,
    cell: f64,
    lo: P,
    tri: Vec<[P; 3]>,
    cells: HashMap<(i64, i64, i64), Vec<u32>>,
}

impl Skin {
    /// `tris`: the boundary faces' corners.
    pub fn new(points: &[P], tris: impl Iterator<Item = [u32; 3]>, depth: f64) -> Skin {
        let cell = depth.max(0.5);
        let mut lo = [f64::INFINITY; 3];
        for p in points {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
            }
        }
        let mut s = Skin { depth, cell, lo, tri: Vec::new(), cells: HashMap::new() };
        for t in tris {
            let v = t.map(|i| points[i as usize]);
            let id = s.tri.len() as u32;
            let mut tlo = [f64::INFINITY; 3];
            let mut thi = [f64::NEG_INFINITY; 3];
            for p in &v {
                for k in 0..3 {
                    tlo[k] = tlo[k].min(p[k]);
                    thi[k] = thi[k].max(p[k]);
                }
            }
            s.tri.push(v);
            let (c0, c1) = (s.cell_of(tlo), s.cell_of(thi));
            for i in c0.0..=c1.0 {
                for j in c0.1..=c1.1 {
                    for k in c0.2..=c1.2 {
                        s.cells.entry((i, j, k)).or_default().push(id);
                    }
                }
            }
        }
        s
    }

    fn cell_of(&self, x: P) -> (i64, i64, i64) {
        let f = |q: usize| ((x[q] - self.lo[q]) / self.cell).floor() as i64;
        (f(0), f(1), f(2))
    }

    /// The nearest point of the surface to one within the depth, or less than a depth past it.
    pub fn nearest(&self, x: P) -> Option<P> {
        let c = self.cell_of(x);
        let mut best: Option<(f64, P)> = None;
        for i in c.0 - 1..=c.0 + 1 {
            for j in c.1 - 1..=c.1 + 1 {
                for k in c.2 - 1..=c.2 + 1 {
                    for &t in self.cells.get(&(i, j, k)).into_iter().flatten() {
                        let tr = &self.tri[t as usize];
                        let q = crate::vector::closest_on_triangle(x, tr[0], tr[1], tr[2]);
                        let d = (0..3).map(|k| (x[k] - q[k]).powi(2)).sum::<f64>();
                        if best.is_none_or(|b| d < b.0) {
                            best = Some((d, q));
                        }
                    }
                }
            }
        }
        best.map(|b| b.1)
    }

    pub fn within(&self, x: P) -> bool {
        let c = self.cell_of(x);
        let d2max = self.depth * self.depth;
        for i in c.0 - 1..=c.0 + 1 {
            for j in c.1 - 1..=c.1 + 1 {
                for k in c.2 - 1..=c.2 + 1 {
                    if let Some(ids) = self.cells.get(&(i, j, k)) {
                        for &t in ids {
                            let tr = &self.tri[t as usize];
                            if tri_dist2(x, tr[0], tr[1], tr[2]) <= d2max {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        false
    }
}
