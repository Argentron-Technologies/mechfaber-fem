// mechfaber-femx: MechFaber's finite element engine
// Copyright (c) 2026-27 Argentron Technologies Private Limited,
// to the extent copyright applies.
// SPDX-License-Identifier: AGPL-3.0-only
//
// This file is part of mechfaber-femx, which is free software: you can redistribute it
// and/or modify it under the terms of the GNU Affero General Public License, version 3
// only, as published by the Free Software Foundation. It is distributed WITHOUT ANY
// WARRANTY; see the file LICENSE for more details.
//
// Alternatively, this file may be used under the terms of a written commercial licence
// agreement with Argentron Technologies Private Limited. See the file NOTICE.

//! A wrench spread over faces as a rigid spider spreads it (RBE3): the resultant and the moment
//! exact, the traction linear over the faces.

use crate::quad::{self, P};
use crate::vector::{cross, dot, solve_dense, sub, unit};

/// Faces as a rigid spider (RBE3) sees them: sample points with their weights, the
/// centroid, and the polar tensor that turns a moment into a linear traction.
pub struct Spider {
    pub pts: Vec<(P, f64, usize, [f64; 6])>, // position, weight, boundary face, shape values
    pub wsum: f64,
    pub c: P,
    pub jm: [f64; 15],
}

impl Spider {
    pub fn new(faces: &[usize], m: &crate::mesh::TetMesh, tri: &[([f64; 3], f64)]) -> Spider {
        let x = &m.x;
        let mut pts = Vec::new();
        for &f in faces {
            let face = &m.bfaces[f];
            let xf: [P; 6] = face.map(|k| x[k as usize]);
            for (lb, w) in tri {
                let (sh, q, a2) = quad::tri6_at(&xf, *lb);
                pts.push((q, 0.5 * a2 * w, f, sh));
            }
        }
        Spider::over(pts)
    }

    /// Over points already found (position, weight, face, shape values).
    pub fn over(pts: Vec<(P, f64, usize, [f64; 6])>) -> Spider {
        let wsum: f64 = pts.iter().map(|q| q.1).sum();
        let mut c = [0.0; 3];
        for q in &pts {
            for k in 0..3 {
                c[k] += q.1 * q.0[k] / wsum;
            }
        }
        let mut jm = [0.0; 15];
        for q in &pts {
            let r = sub(q.0, c);
            let rr = dot(r, r);
            for a in 0..3 {
                for b in 0..3 {
                    jm[a * 3 + b] += q.1 * (if a == b { rr } else { 0.0 } - r[a] * r[b]);
                }
            }
        }
        Spider { pts, wsum, c, jm }
    }

    /// The outward normal of boundary face `fi` (its corners').
    pub fn normal_of(&self, fi: usize, m: &crate::mesh::TetMesh) -> P {
        let f = &m.bfaces[fi];
        let (a, b, c) = (m.x[f[0] as usize], m.x[f[1] as usize], m.x[f[2] as usize]);
        unit(cross(sub(b, a), sub(c, a)))
    }

    /// Add the nodal loads of the wrench (f, mo) at `anchor` to b. `who`: what the faces belong to, for the refusal.
    pub fn load(&self, who: &str, anchor: P, f: P, mo: P, m: &crate::mesh::TetMesh, b: &mut [f64]) -> Result<(), String> {
        // the moment about the faces' centroid, and the rotation that carries it
        let ac = cross(sub(anchor, self.c), f);
        let mut th = [mo[0] + ac[0], mo[1] + ac[1], mo[2] + ac[2]];
        let mut jj = self.jm;
        if th != [0.0; 3] && !solve_dense(&mut jj, &mut th, 3) {
            return Err(format!("{who}: its faces cannot carry a moment (they lie on a line)"));
        }
        for (q, w, fi, sh) in &self.pts {
            let tr = cross(th, sub(*q, self.c));
            let t = [f[0] / self.wsum + tr[0], f[1] / self.wsum + tr[1], f[2] / self.wsum + tr[2]];
            let face = &m.bfaces[*fi];
            for a in 0..6 {
                for k in 0..3 {
                    b[3 * face[a] as usize + k] += sh[a] * w * t[k];
                }
            }
        }
        Ok(())
    }
}
