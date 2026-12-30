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

//! The FEA surface file: a solid as the host's kernel (solidcore)
//! tessellates it, which is all the engine needs of the geometry. The engine never links the
//! kernel.
//!
//! ```json
//! { "format": "mechfaber-fea-surface", "version": 1, "units": "mm",
//!   "positions": [[x, y, z], ...],          // the tessellation's points
//!   "triangles": [[a, b, c], ...],          // 0-based, counter-clockwise seen from outside
//!   "tri_face":  [f, ...],                  // the B-rep face each triangle lies on (0-based)
//!   "weld_distance": 2e-6,                  // copies of a point closer than this are one point
//!   "faces": [                              // per B-rep face: the surface it lies on
//!     {"surface": "plane",    "normal": [..], "point": [..]},
//!     {"surface": "cylinder", "origin": [..], "axis": [..], "radius": r},
//!     {"surface": "cone",     "apex": [..],   "axis": [..], "half_angle": rad},   // axis into the cone
//!     {"surface": "sphere",   "center": [..], "radius": r},
//!     {"surface": "torus",    "center": [..], "axis": [..], "major": R, "minor": r},
//!     {"surface": "freeform"} ],            // NURBS and the rest: the tessellation stands for it
//!   "chordal_mm": 0.05,                    // optional: the tessellation's chordal tolerance
//!   "volume_mm3": v }                       // optional: the exact volume, reported back
//! ```
//!
//! Exact surfaces put the quadratic elements' mid-edge nodes on the true geometry; a freeform
//! face's are put on its tessellation.
//!
//! **How fine the host should tessellate:** a chordal tolerance of about 0.3 mm (no more than
//! 3e-3 of the part's diagonal for small parts), whatever the element size. The mesher keeps
//! every tessellation point, so a finer tessellation only makes a denser, slower mesh with worse
//! elements: on a printed thigh at 3 mm elements, 0.15 mm gave twice the unknowns, 2.8x the
//! meshing time and slivers, for the same answer; 0.3 mm gave no slivers and the volume closer to
//! exact (the mid-edge nodes lie on the exact faces either way).

use fieldcraft_mesh::tet::geometry::AnalyticSurface;
use serde_json::Value;

use crate::quad::P;

pub struct FeaSurface {
    pub positions: Vec<P>,
    pub triangles: Vec<[u32; 3]>,
    pub tri_face: Vec<u32>,
    pub weld_distance: f64,
    pub analytic: Vec<Option<AnalyticSurface>>,
    pub volume: Option<f64>,
    pub bounds: (P, P),
    /// The tessellation's chordal tolerance (mm): `chordal_mm`, else 1e-3 of the diagonal.
    pub chordal: f64,
    /// The size-independent meshing work, made once ([`crate::mesh::prepare`]).
    pub prepared: std::sync::OnceLock<Result<std::sync::Arc<crate::mesh::Prepared>, String>>,
}

fn v3(v: Option<&Value>, what: &str) -> Result<P, String> {
    let a = v.and_then(Value::as_array).ok_or_else(|| format!("{what}: expected [x, y, z]"))?;
    if a.len() != 3 {
        return Err(format!("{what}: expected [x, y, z]"));
    }
    let f = |i: usize| a[i].as_f64().ok_or_else(|| format!("{what}: not a number"));
    Ok([f(0)?, f(1)?, f(2)?])
}

fn num(v: Option<&Value>, what: &str) -> Result<f64, String> {
    v.and_then(Value::as_f64).ok_or_else(|| format!("{what}: expected a number"))
}

fn face(j: &Value, i: usize) -> Result<Option<AnalyticSurface>, String> {
    let at = |k: &str| format!("faces[{i}].{k}");
    let kind = j.get("surface").and_then(Value::as_str).unwrap_or("freeform");
    Ok(match kind {
        "plane" => Some(AnalyticSurface::Plane { normal: v3(j.get("normal"), &at("normal"))?, point: v3(j.get("point"), &at("point"))? }),
        "cylinder" => Some(AnalyticSurface::Cylinder {
            origin: v3(j.get("origin"), &at("origin"))?,
            axis: v3(j.get("axis"), &at("axis"))?,
            radius: num(j.get("radius"), &at("radius"))?,
        }),
        "cone" => Some(AnalyticSurface::Cone {
            apex: v3(j.get("apex"), &at("apex"))?,
            axis: v3(j.get("axis"), &at("axis"))?,
            half_angle: num(j.get("half_angle"), &at("half_angle"))?,
        }),
        "sphere" => Some(AnalyticSurface::Sphere { center: v3(j.get("center"), &at("center"))?, radius: num(j.get("radius"), &at("radius"))? }),
        "torus" => Some(AnalyticSurface::Torus {
            center: v3(j.get("center"), &at("center"))?,
            axis: v3(j.get("axis"), &at("axis"))?,
            major: num(j.get("major"), &at("major"))?,
            minor: num(j.get("minor"), &at("minor"))?,
        }),
        "freeform" => None,
        other => return Err(format!("faces[{i}]: unknown surface '{other}'")),
    })
}

pub fn read(path: &str) -> Result<FeaSurface, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read the FEA surface '{path}': {e}"))?;
    let j: Value = serde_json::from_str(&text).map_err(|e| format!("'{path}' is not an FEA surface file: {e}"))?;
    if j.get("format").and_then(Value::as_str) != Some("mechfaber-fea-surface") {
        return Err(format!("'{path}' is not an FEA surface file (format)"));
    }
    if j.get("version").and_then(Value::as_i64) != Some(1) {
        return Err(format!("'{path}': FEA surface version must be 1"));
    }
    let arr = |k: &str| j.get(k).and_then(Value::as_array).ok_or_else(|| format!("'{path}': '{k}' missing"));
    let positions: Vec<P> = arr("positions")?.iter().enumerate().map(|(i, p)| v3(Some(p), &format!("positions[{i}]"))).collect::<Result<_, _>>()?;
    let triangles: Vec<[u32; 3]> = arr("triangles")?
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let a = t.as_array().filter(|a| a.len() == 3).ok_or_else(|| format!("triangles[{i}]: expected [a, b, c]"))?;
            let n = |k: usize| a[k].as_u64().filter(|v| (*v as usize) < positions.len()).map(|v| v as u32).ok_or_else(|| format!("triangles[{i}]: bad index"));
            Ok::<_, String>([n(0)?, n(1)?, n(2)?])
        })
        .collect::<Result<_, _>>()?;
    let tri_face: Vec<u32> = arr("tri_face")?.iter().map(|v| v.as_u64().map(|v| v as u32).ok_or_else(|| "tri_face: bad tag".to_string())).collect::<Result<_, _>>()?;
    if tri_face.len() != triangles.len() {
        return Err(format!("'{path}': {} face tags for {} triangles", tri_face.len(), triangles.len()));
    }
    let analytic: Vec<Option<AnalyticSurface>> = arr("faces")?.iter().enumerate().map(|(i, f)| face(f, i)).collect::<Result<_, _>>()?;
    if let Some(m) = tri_face.iter().max() {
        if *m as usize >= analytic.len() {
            return Err(format!("'{path}': triangle on face {m}, but {} faces", analytic.len()));
        }
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in &positions {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let diag = ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2)).sqrt();
    let chordal = j.get("chordal_mm").and_then(Value::as_f64).filter(|c| *c > 0.0).unwrap_or(1e-3 * diag);
    Ok(FeaSurface {
        chordal,
        prepared: std::sync::OnceLock::new(),
        positions,
        triangles,
        tri_face,
        weld_distance: j.get("weld_distance").and_then(Value::as_f64).unwrap_or(0.0),
        analytic,
        volume: j.get("volume_mm3").and_then(Value::as_f64),
        bounds: (lo, hi),
    })
}

/// A part for the tests, of this engine and of those built on it.
#[doc(hidden)]
pub mod fixture {
    use serde_json::json;

    use super::FeaSurface;

    /// A bar 100 x 10 x 10: face 0 at x = 0, 1 at x = 100, 2 y = 0, 3 y = 10, 4 z = 0, 5 z = 10.
    pub fn bar() -> FeaSurface {
        let mut pts = Vec::new();
        for v in 0..8 {
            pts.push(json!([(v & 1) * 100, ((v >> 1) & 1) * 10, ((v >> 2) & 1) * 10]));
        }
        let plane = |n: [i32; 3], p: [i32; 3]| json!({"surface": "plane", "normal": n, "point": p});
        let j = json!({"format": "mechfaber-fea-surface", "version": 1, "units": "mm", "positions": pts,
            "triangles": [[0,4,6],[0,6,2],[1,3,7],[1,7,5],[0,1,5],[0,5,4],[2,7,3],[2,6,7],[0,3,1],[0,2,3],[4,5,7],[4,7,6]],
            "tri_face": [0,0,1,1,2,2,3,3,4,4,5,5], "weld_distance": 2e-6, "chordal_mm": 0.01, "volume_mm3": 10000,
            "faces": [plane([-1,0,0],[0,0,0]), plane([1,0,0],[100,0,0]), plane([0,-1,0],[0,0,0]), plane([0,1,0],[0,10,0]), plane([0,0,-1],[0,0,0]), plane([0,0,1],[0,0,10])]});
        let p = std::env::temp_dir().join(format!("mechfaber-fem-zones-{}-{:?}.json", std::process::id(), std::thread::current().id()));
        std::fs::write(&p, j.to_string()).unwrap();
        let s = super::read(&p.to_string_lossy()).unwrap();
        let _ = std::fs::remove_file(&p);
        s
    }
}
