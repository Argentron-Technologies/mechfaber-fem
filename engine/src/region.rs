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

//! Regions of the job file, read and tested exactly as the earlier solver does (gmsh.cpp's Region):
//! `{"box_min": [..], "box_max": [..]}` or `{"near": [..], "radius_mm": r}` (r 5 by default; the
//! box wins when both are given), with an optional `name`; anything else is an empty region that
//! selects nothing. Cylinders are internal: the band round a bolt's or pin's bore.

use fieldcraft_mesh::size::Region as MeshRegion;
use serde_json::Value;

use crate::quad::P;

#[derive(Clone, Debug)]
pub struct Region {
    pub name: String,
    pub is_box: bool,
    pub empty: bool,
    pub is_cyl: bool,
    pub lo: P,
    pub hi: P,
    pub c: P,
    pub r: f64,
    /// A cylinder: its axis through `c`, and half its length.
    pub ax: P,
    pub half: f64,
    /// `"faces"`: the B-rep faces it lies on (their triangles in the FEA surface), within
    /// `face_tol` of them. With a box or a point beside it, the part of those faces inside.
    pub faces: Option<std::sync::Arc<Vec<[P; 3]>>>,
    /// The triangles of the faces beside them: a point nearer one of these is on that face.
    pub others: Option<std::sync::Arc<Vec<[P; 3]>>>,
    pub face_tol: f64,
}

fn norm(a: P) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

/// the earlier solver's `fmt`: a number as `%g` would print it (6 significant figures).
pub fn fmt(x: f64) -> String {
    if x == 0.0 {
        return "0".into();
    }
    let e = x.abs().log10().floor() as i32;
    if !(-5..6).contains(&e) {
        let s = format!("{:.5e}", x);
        let (m, ex) = s.split_once('e').unwrap_or((&s, "0"));
        let m = m.trim_end_matches('0').trim_end_matches('.');
        let ev: i32 = ex.parse().unwrap_or(0);
        return format!("{m}e{}{:02}", if ev < 0 { '-' } else { '+' }, ev.abs());
    }
    let decimals = (5 - e).max(0) as usize;
    let s = format!("{:.*}", decimals, x);
    if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s }
}

impl Region {
    pub fn parse(j: &Value, default_name: &str) -> Region {
        let name = j.get("name").and_then(Value::as_str).unwrap_or(default_name).to_string();
        let arr = |k: &str| -> Option<P> {
            let a = j.get(k)?.as_array()?;
            if a.len() != 3 {
                return None;
            }
            Some([a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?])
        };
        let mut r = Region { name, is_box: false, empty: false, is_cyl: false, lo: [0.0; 3], hi: [0.0; 3], c: [0.0; 3], r: 5.0, ax: [0.0, 0.0, 1.0], half: 0.0, faces: None, others: None, face_tol: 0.0 };
        if let (Some(lo), Some(hi)) = (arr("box_min"), arr("box_max")) {
            r.is_box = true;
            r.lo = lo;
            r.hi = hi;
        } else if let Some(c) = arr("near") {
            r.c = c;
            let rr = j.get("radius_mm").and_then(Value::as_f64).unwrap_or(0.0);
            r.r = if rr > 0.0 { rr } else { 5.0 };
        } else {
            r.empty = true;
        }
        r
    }

    pub fn cylinder(name: &str, c: P, ax: P, r: f64, half: f64) -> Region {
        Region { name: name.into(), is_box: false, empty: false, is_cyl: true, lo: [0.0; 3], hi: [0.0; 3], c, r, ax, half, faces: None, others: None, face_tol: 0.0 }
    }

    fn cyl_parts(&self, x: P) -> (f64, f64) {
        let d = [x[0] - self.c[0], x[1] - self.c[1], x[2] - self.c[2]];
        let axial = d[0] * self.ax[0] + d[1] * self.ax[1] + d[2] * self.ax[2];
        let q = [d[0] - axial * self.ax[0], d[1] - axial * self.ax[1], d[2] - axial * self.ax[2]];
        (norm(q), axial)
    }

    /// The region narrowed to the B-rep faces its `"faces"` names: `[3, 7]` (of the first
    /// solid) or `[[solid, face], ...]`. Alone, it is those faces whole; with a box or a point
    /// it is the part of them inside. A face that does not exist is said.
    pub fn on_faces(mut self, j: &Value, surfaces: &[crate::surface::FeaSurface]) -> Result<Region, String> {
        let Some(list) = j.get("faces").and_then(Value::as_array) else { return Ok(self) };
        let mut tris = Vec::new();
        let mut tol = 0.0f64;
        let mut chosen: Vec<(usize, u32)> = Vec::new();
        for v in list {
            let (s, f) = match v {
                Value::Number(n) => (0usize, n.as_u64().ok_or("faces: an index is a whole number")? as u32),
                Value::Array(a) if a.len() == 2 => (a[0].as_u64().ok_or("faces: [solid, face]")? as usize, a[1].as_u64().ok_or("faces: [solid, face]")? as u32),
                _ => return Err(format!("region '{}': faces is a list of face indices, or of [solid, face]", self.name)),
            };
            let surf = surfaces.get(s).ok_or_else(|| format!("region '{}': there is no solid {s}", self.name))?;
            let before = tris.len();
            for (t, tri) in surf.triangles.iter().enumerate() {
                if surf.tri_face[t] == f {
                    tris.push(tri.map(|k| surf.positions[k as usize]));
                }
            }
            if tris.len() == before {
                return Err(format!("region '{}': solid {s} has no face {f}", self.name));
            }
            // how far the mesh's nodes on this face can lie from its triangles. A plane's and a
            // freeform face's triangles ARE the face; a curved analytic face's nodes are on the
            // exact surface, a chord's sag away: measured where the surface is known, the
            // tessellation's stated tolerance otherwise. (A wide tolerance would take in a
            // strip of the faces beside this one.)
            use fieldcraft_mesh::tet::geometry::AnalyticSurface as A;
            let diag = (0..3).map(|k| (surf.bounds.1[k] - surf.bounds.0[k]).powi(2)).sum::<f64>().sqrt();
            let exact = 1e-7 * diag.max(1e-3);
            let mids = || tris[before..].iter().flat_map(|t| [(0, 1), (1, 2), (2, 0)].map(|(a, b)| [0, 1, 2].map(|k| 0.5 * (t[a][k] + t[b][k]))));
            let own = match surf.analytic.get(f as usize).and_then(|a| a.as_ref()) {
                Some(A::Plane { .. }) => exact,
                // the mesher smooths a freeform face inside its tessellation's tolerance
                None => 2.0 * surf.chordal,
                Some(A::Cylinder { origin, axis, radius }) => {
                    let al = norm(*axis).max(1e-300);
                    let sag = mids()
                        .map(|p| {
                            let d = [p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]];
                            let ax = (d[0] * axis[0] + d[1] * axis[1] + d[2] * axis[2]) / al;
                            ((norm(d).powi(2) - ax * ax).max(0.0).sqrt() - radius).abs()
                        })
                        .fold(0.0, f64::max);
                    1.5 * sag + exact
                }
                Some(A::Sphere { center, radius }) => 1.5 * mids().map(|p| (norm([p[0] - center[0], p[1] - center[1], p[2] - center[2]]) - radius).abs()).fold(0.0, f64::max) + exact,
                Some(_) => 2.0 * surf.chordal,
            };
            tol = tol.max(own);
            chosen.push((s, f));
        }
        if self.empty {
            // the faces whole: a box round them, for what asks the region's size and place
            let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
            for p in tris.iter().flatten() {
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k] - tol);
                    hi[k] = hi[k].max(p[k] + tol);
                }
            }
            self.is_box = true;
            self.lo = lo;
            self.hi = hi;
            self.empty = false;
        }
        // the faces beside these, as far as the tolerance reaches: a point within it of a chosen
        // face but nearer a neighbour is the neighbour's (else a wide tolerance would take in a
        // strip of every face round the chosen ones)
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for p in tris.iter().flatten() {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k] - 2.0 * tol);
                hi[k] = hi[k].max(p[k] + 2.0 * tol);
            }
        }
        let mut others = Vec::new();
        let mut solids: Vec<usize> = chosen.iter().map(|c| c.0).collect();
        solids.sort_unstable();
        solids.dedup();
        for s in solids {
            let surf = &surfaces[s];
            for (t, tri) in surf.triangles.iter().enumerate() {
                if chosen.contains(&(s, surf.tri_face[t])) {
                    continue;
                }
                let c = tri.map(|k| surf.positions[k as usize]);
                let apart = (0..3).any(|k| c.iter().all(|p| p[k] < lo[k]) || c.iter().all(|p| p[k] > hi[k]));
                if !apart {
                    others.push(c);
                }
            }
        }
        self.faces = Some(std::sync::Arc::new(tris));
        self.others = Some(std::sync::Arc::new(others));
        self.face_tol = tol;
        Ok(self)
    }

    pub fn contains(&self, x: P) -> bool {
        if self.empty {
            return false;
        }
        if let Some(tris) = &self.faces {
            let inside = if self.is_box { (0..3).all(|k| x[k] >= self.lo[k] && x[k] <= self.hi[k]) } else { norm([x[0] - self.c[0], x[1] - self.c[1], x[2] - self.c[2]]) <= self.r };
            if !inside {
                return false;
            }
            let to = |t: &[P; 3]| {
                let q = crate::vector::closest_on_triangle(x, t[0], t[1], t[2]);
                norm([x[0] - q[0], x[1] - q[1], x[2] - q[2]])
            };
            let own = tris.iter().map(to).fold(f64::INFINITY, f64::min);
            if own > self.face_tol {
                return false;
            }
            // on the edge it shares with a neighbour it is on both (the distances tie)
            let tie = 1e-6 * self.face_tol + 1e-12;
            return !self.others.as_ref().is_some_and(|o| o.iter().any(|t| to(t) < own - tie));
        }
        if self.is_cyl {
            let (rad, axl) = self.cyl_parts(x);
            return rad <= self.r && axl.abs() <= self.half;
        }
        if self.is_box {
            (0..3).all(|k| x[k] >= self.lo[k] && x[k] <= self.hi[k])
        } else {
            norm([x[0] - self.c[0], x[1] - self.c[1], x[2] - self.c[2]]) <= self.r
        }
    }

    pub fn distance(&self, x: P) -> f64 {
        if self.empty {
            return 1e300;
        }
        if self.is_cyl {
            let (rad, axl) = self.cyl_parts(x);
            let a = (rad - self.r).max(0.0);
            let b = (axl.abs() - self.half).max(0.0);
            return (a * a + b * b).sqrt();
        }
        if self.is_box {
            let mut d2 = 0.0;
            for k in 0..3 {
                let d = (self.lo[k] - x[k]).max(0.0).max(x[k] - self.hi[k]);
                d2 += d * d;
            }
            d2.sqrt()
        } else {
            (norm([x[0] - self.c[0], x[1] - self.c[1], x[2] - self.c[2]]) - self.r).max(0.0)
        }
    }

    /// the earlier solver's patch size: a sphere's or cylinder's radius, half a box's middle extent.
    pub fn patch_size(&self) -> f64 {
        if self.empty {
            return 0.0;
        }
        if !self.is_box {
            return self.r;
        }
        let mut e = [self.hi[0] - self.lo[0], self.hi[1] - self.lo[1], self.hi[2] - self.lo[2]];
        e.sort_by(f64::total_cmp);
        0.5 * e[1]
    }

    pub fn where_(&self) -> String {
        if self.empty {
            return "nothing".into();
        }
        if self.is_box {
            format!("box [{}, {}, {}]..[{}, {}, {}]", fmt(self.lo[0]), fmt(self.lo[1]), fmt(self.lo[2]), fmt(self.hi[0]), fmt(self.hi[1]), fmt(self.hi[2]))
        } else {
            format!("within {} mm of [{}, {}, {}]", fmt(self.r), fmt(self.c[0]), fmt(self.c[1]), fmt(self.c[2]))
        }
    }

    pub fn mesh_region(&self) -> MeshRegion {
        if self.is_box { MeshRegion::Box { lo: self.lo, hi: self.hi } } else { MeshRegion::Sphere { center: self.c, radius: self.r } }
    }
}
