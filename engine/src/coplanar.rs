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

//! Cancelling the overlap of faces that lie in one plane facing opposite ways.
//!
//! Two bodies fused face to face whose touching faces are not the same shape (two bosses of
//! different bores meeting end to end: annular end caps of different radii, seen on a wrist part;
//! a servo body on a flange) leave both faces in the united solid's skin. Where they overlap
//! there is material on both sides: it is an internal wall, and an edge where the two faces and
//! the walls beside them meet is shared by four triangles, so the surface bounds no volume.
//! gmsh's boolean fragments remove such a wall; here the overlap is cut out of both faces:
//!
//! 1. Triangles are grouped by plane (direction to 1e-3, offset within a tolerance); a plane with
//!    triangles facing both ways is looked at.
//! 2. In the plane's 2D coordinates each triangle that overlaps a triangle facing the other way
//!    with area loses the overlap: it is clipped against every such triangle (a convex polygon
//!    minus a triangle is up to three convex pieces, Sutherland-Hodgman against each edge's
//!    half-plane), and what is left is put back as triangles with its face tag and winding.
//! 3. The new corners are joined to the surface around them by splitting the edges they lie on
//!    ([`crate::join::stitch`], at a small tolerance).
//!
//! Only planes with an overlap are touched; the caller checks the result bounds a volume and keeps
//! its volume (an internal wall encloses none, so cutting it out must not change it).

use std::collections::BTreeMap;

use crate::join::Soup;

type P2 = [f64; 2];

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn area2(p: &[P2]) -> f64 {
    let mut a = 0.0;
    for i in 0..p.len() {
        let (x, y) = (p[i], p[(i + 1) % p.len()]);
        a += x[0] * y[1] - x[1] * y[0];
    }
    a
}
/// Signed distance of `p` from the line a→b, positive on the left.
fn side(a: P2, b: P2, p: P2) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let l = (dx * dx + dy * dy).sqrt();
    if l == 0.0 { 0.0 } else { (dx * (p[1] - a[1]) - dy * (p[0] - a[0])) / l }
}

/// `poly` (convex) cut to the side of a→b where `sign * side >= 0` (points within `eps` of the
/// line count as on it).
fn clip(poly: &[P2], a: P2, b: P2, sign: f64, eps: f64) -> Vec<P2> {
    let mut out = Vec::with_capacity(poly.len() + 2);
    for i in 0..poly.len() {
        let (p, q) = (poly[i], poly[(i + 1) % poly.len()]);
        let (hp, hq) = (sign * side(a, b, p), sign * side(a, b, q));
        if hp >= -eps {
            out.push(p);
        }
        if (hp > eps && hq < -eps) || (hp < -eps && hq > eps) {
            let t = hp / (hp - hq);
            out.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
        }
    }
    out
}

/// `poly` without the points that repeat or lie on the line through their neighbours.
fn tidy(mut poly: Vec<P2>, eps: f64) -> Vec<P2> {
    loop {
        let n = poly.len();
        if n < 3 {
            return poly;
        }
        let drop = (0..n).find(|&i| {
            let (a, p, b) = (poly[(i + n - 1) % n], poly[i], poly[(i + 1) % n]);
            let d = ((p[0] - a[0]).powi(2) + (p[1] - a[1]).powi(2)).sqrt();
            d <= eps || side(a, b, p).abs() <= eps
        });
        match drop {
            Some(i) => {
                poly.remove(i);
            }
            None => return poly,
        }
    }
}

/// A face pair overlaps for real when the area it shares is at least this share of the smaller.
const REAL_OVERLAP: f64 = 0.05;

/// The area convex `poly` and triangle `t` (both counterclockwise) have in common.
fn common_area(poly: &[P2], t: &[P2; 3]) -> f64 {
    let mut r = poly.to_vec();
    for i in 0..3 {
        r = clip(&r, t[i], t[(i + 1) % 3], 1.0, 0.0);
        if r.len() < 3 {
            return 0.0;
        }
    }
    area2(&r).max(0.0) / 2.0
}

/// Whether convex `poly` and triangle `t` overlap with more than a sliver of area.
fn overlaps(poly: &[P2], t: &[P2; 3], eps: f64) -> bool {
    common_area(poly, t) > eps * eps
}

/// Convex `poly` minus triangle `t` (counterclockwise): up to three convex pieces.
fn minus(poly: Vec<P2>, t: &[P2; 3], eps: f64) -> Vec<Vec<P2>> {
    let mut out = Vec::new();
    let mut rest = poly;
    for i in 0..3 {
        let (a, b) = (t[i], t[(i + 1) % 3]);
        let outside = tidy(clip(&rest, a, b, -1.0, eps), eps);
        if outside.len() >= 3 && area2(&outside) > eps * eps {
            out.push(outside);
        }
        rest = clip(&rest, a, b, 1.0, eps);
        if rest.len() < 3 {
            break;
        }
    }
    out
}

/// Cuts out, from both, the overlap of triangles lying in one plane facing opposite ways. Returns
/// how many planes had one.
pub fn cancel_coplanar_overlaps(s: &mut Soup) -> Result<usize, String> {
    let n = s.triangles.len();
    let lo = s.positions.iter().fold([f64::INFINITY; 3], |m, p| [m[0].min(p[0]), m[1].min(p[1]), m[2].min(p[2])]);
    let hi = s.positions.iter().fold([f64::NEG_INFINITY; 3], |m, p| [m[0].max(p[0]), m[1].max(p[1]), m[2].max(p[2])]);
    let diag = dot3(sub3(hi, lo), sub3(hi, lo)).sqrt();
    if !(diag > 0.0) {
        return Ok(0);
    }
    // how close to a plane a corner must be to lie in it, and the clipping tolerance
    let tol = (s.weld_distance * 5.0).max(1e-7 * diag);
    let eps = tol;
    // each triangle's canonical plane: the normal turned so its largest component is positive
    let mut planes: BTreeMap<[i64; 3], Vec<(f64, usize, bool)>> = BTreeMap::new();
    for t in 0..n {
        let [a, b, c] = s.triangles[t].map(|v| s.positions[v as usize]);
        let x = cross3(sub3(b, a), sub3(c, a));
        let l = dot3(x, x).sqrt();
        if !(l > 0.0) {
            continue;
        }
        let mut nn = x.map(|c| c / l);
        let k = (0..3).max_by(|&i, &j| nn[i].abs().total_cmp(&nn[j].abs())).unwrap_or(0);
        let up = nn[k] > 0.0;
        if !up {
            nn = nn.map(|c| -c);
        }
        let d = dot3(nn, a);
        planes.entry(nn.map(|c| (c * 1e3).round() as i64)).or_default().push((d, t, up));
    }
    let mut replaced: BTreeMap<usize, Vec<[[f64; 3]; 3]>> = BTreeMap::new();
    let mut count = 0usize;
    for (key, mut tris) in planes {
        if !(tris.iter().any(|x| x.2) && tris.iter().any(|x| !x.2)) {
            continue;
        }
        tris.sort_by(|x, y| x.0.total_cmp(&y.0));
        // clusters of nearby offsets
        let mut start = 0;
        while start < tris.len() {
            let mut end = start + 1;
            while end < tris.len() && tris[end].0 - tris[end - 1].0 <= tol {
                end += 1;
            }
            let group = &tris[start..end];
            start = end;
            if !(group.iter().any(|x| x.2) && group.iter().any(|x| !x.2)) {
                continue;
            }
            // the plane's 2D frame: u × v = normal
            let nk = key.map(|c| c as f64 / 1e3);
            let mut nn = [0.0; 3];
            for &(_, t, up) in group {
                let [a, b, c] = s.triangles[t].map(|v| s.positions[v as usize]);
                let x = cross3(sub3(b, a), sub3(c, a));
                let sgn = if up { 1.0 } else { -1.0 };
                for k in 0..3 {
                    nn[k] += sgn * x[k];
                }
            }
            let l = dot3(nn, nn).sqrt();
            let nn = if l > 0.0 { nn.map(|c| c / l) } else { nk };
            let helper = if nn[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            let u = {
                let x = cross3(helper, nn);
                let l = dot3(x, x).sqrt();
                x.map(|c| c / l)
            };
            let v = cross3(nn, u);
            let d = group.iter().map(|x| x.0).sum::<f64>() / group.len() as f64;
            // every corner within tol of the plane, or the triangle is not in it
            let flat: Vec<(usize, bool, [P2; 3])> = group
                .iter()
                .filter(|&&(_, t, _)| s.triangles[t].iter().all(|&w| (dot3(nn, s.positions[w as usize]) - d).abs() <= tol))
                .map(|&(_, t, up)| {
                    let mut q = s.triangles[t].map(|w| {
                        let p = s.positions[w as usize];
                        [dot3(p, u), dot3(p, v)]
                    });
                    if !up {
                        q.swap(1, 2); // counterclockwise in the frame
                    }
                    (t, up, q)
                })
                .collect();
            let bbox = |q: &[P2; 3]| {
                let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
                for p in q {
                    b = [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])];
                }
                b
            };
            let boxes: Vec<[f64; 4]> = flat.iter().map(|x| bbox(&x.2)).collect();
            let mut any = false;
            // overlapping pairs (facing up, facing down) and the area they share
            let mut pairs: Vec<(usize, usize)> = Vec::new();
            let mut shared: BTreeMap<(u32, u32), f64> = BTreeMap::new();
            let mut face_area: BTreeMap<u32, f64> = BTreeMap::new();
            for i in 0..flat.len() {
                *face_area.entry(s.tri_face[flat[i].0]).or_default() += area2(&flat[i].2) / 2.0;
                if !flat[i].1 {
                    continue;
                }
                for j in 0..flat.len() {
                    if flat[j].1
                        || !(boxes[j][0] < boxes[i][2] - eps && boxes[i][0] < boxes[j][2] - eps && boxes[j][1] < boxes[i][3] - eps && boxes[i][1] < boxes[j][3] - eps)
                    {
                        continue;
                    }
                    let a = common_area(&flat[i].2, &flat[j].2);
                    if a > eps * eps {
                        pairs.push((i, j));
                        *shared.entry((s.tri_face[flat[i].0], s.tri_face[flat[j].0])).or_default() += a;
                    }
                }
            }
            // two faces overlap for real when they share a twentieth of the smaller one; less is
            // where two tessellations of one curved edge cross (chord slivers), left alone
            let real = |i: usize, j: usize| {
                let (f, g) = (s.tri_face[flat[i].0], s.tri_face[flat[j].0]);
                let a = shared.get(&(f, g)).copied().unwrap_or(0.0);
                a > REAL_OVERLAP * face_area[&f].min(face_area[&g])
            };
            let mut against_of: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for &(i, j) in &pairs {
                if real(i, j) {
                    against_of.entry(i).or_default().push(j);
                    against_of.entry(j).or_default().push(i);
                }
            }
            for (&i, against) in &against_of {
                let (t, up, q) = flat[i];
                let against = against.clone();
                if against.is_empty() {
                    continue;
                }
                any = true;
                if std::env::var_os("MECHFABER_FEM_DEBUG").is_some() {
                    eprintln!("  cut tri {t} face {} up={up} against {:?}", s.tri_face[t], against.iter().map(|&j| (flat[j].0, s.tri_face[flat[j].0])).collect::<Vec<_>>());
                }
                let mut pieces = vec![q.to_vec()];
                for &j in &against {
                    pieces = pieces.into_iter().flat_map(|p| if overlaps(&p, &flat[j].2, eps) { minus(p, &flat[j].2, eps) } else { vec![p] }).collect();
                }
                let lift = |p: P2| [p[0] * u[0] + p[1] * v[0] + d * nn[0], p[0] * u[1] + p[1] * v[1] + d * nn[1], p[0] * u[2] + p[1] * v[2] + d * nn[2]];
                let mut out = Vec::new();
                for p in pieces {
                    let p = tidy(p, eps);
                    for k in 1..p.len().saturating_sub(1) {
                        let (a, b, c) = (lift(p[0]), lift(p[k]), lift(p[k + 1]));
                        out.push(if up { [a, b, c] } else { [a, c, b] });
                    }
                }
                replaced.insert(t, out);
            }
            if any {
                count += 1;
            }
            if std::env::var_os("MECHFABER_FEM_DEBUG").is_some() {
                eprintln!("coplanar plane n={nn:?} d={d:.4}: {} triangles ({} up), {} cut so far, any={any}", flat.len(), flat.iter().filter(|x| x.1).count(), replaced.len());
            }
        }
    }
    if replaced.is_empty() {
        return Ok(0);
    }
    // put the pieces in, reusing a triangle's own corners where a piece's corner is one of them
    let mut tris = Vec::with_capacity(n);
    let mut tags = Vec::with_capacity(n);
    for t in 0..n {
        let Some(pieces) = replaced.get(&t) else {
            tris.push(s.triangles[t]);
            tags.push(s.tri_face[t]);
            continue;
        };
        let own = s.triangles[t];
        for piece in pieces {
            let idx = piece.map(|p| {
                own.iter().copied().find(|&w| {
                    let q = s.positions[w as usize];
                    dot3(sub3(p, q), sub3(p, q)) <= eps * eps
                })
                .unwrap_or_else(|| {
                    s.positions.push(p);
                    (s.positions.len() - 1) as u32
                })
            });
            if idx[0] != idx[1] && idx[1] != idx[2] && idx[0] != idx[2] {
                tris.push(idx);
                tags.push(s.tri_face[t]);
            }
        }
    }
    s.triangles = tris;
    s.tri_face = tags;
    // the new corners joined to the edges they lie on
    let joined = crate::join::stitch::stitch(s, (eps * 4.0).max(1e-5 * diag))?;
    *s = joined;
    Ok(count)
}
