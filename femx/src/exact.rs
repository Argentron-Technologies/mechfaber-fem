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

//! A tessellation brought closer to the exact faces it stands for, where the elements are small beside its
//! facets.
//!
//! A mesh takes its shape from the surface given. A fillet of 2.5 mm given in facets 20 degrees apart is
//! 0.04 mm off itself between their edges: nothing to elements of a millimetre, but elements of 0.1 mm
//! follow the facets, and every edge between two of them is then a sharp inside corner whose stress rises
//! with each finer mesh. The surface vertices cannot be put right afterwards either, so far off beside
//! their elements. So the edges further off their face or curve than `tol` are split first, at the face's
//! or the curve's own point.
//!
//! A free-form face comes with no exact surface, only with its triangles, whose corners lie on it. Its
//! edges are bent through the normals at their ends (A. Vlachos et al., *Curved PN triangles*, I3D 2001),
//! and its curves through their tangents: on a cylinder in facets of 20 degrees, that leaves 2 % of what
//! the facets were off.

use std::collections::{HashMap, HashSet};

use fieldcraft_mesh::surface::BoundarySurface;
use fieldcraft_mesh::tet::geometry::{AnalyticSurface, BoundaryGeometry, Tessellation};

use crate::quad::P;

/// Each round halves an edge, and so quarters how far it is off.
const ROUNDS: usize = 8;
/// The least cosine between a triangle and the one it was made from (45 degrees).
const TURN: f64 = 0.7;

fn normal(c: [P; 3]) -> P {
    let (u, v) = ([0, 1, 2].map(|k| c[1][k] - c[0][k]), [0, 1, 2].map(|k| c[2][k] - c[0][k]));
    [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
}

fn dot(a: P, b: P) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn dist2(a: P, b: P) -> f64 {
    let d = [0, 1, 2].map(|k| a[k] - b[k]);
    dot(d, d)
}

fn key(a: u32, b: u32) -> (u32, u32) {
    (a.min(b), a.max(b))
}

fn unit(a: P) -> P {
    let l = dot(a, a).sqrt();
    if l > 0.0 { a.map(|v| v / l) } else { a }
}

/// The bends of free-form faces and of the curves round them, as their own points tell them.
struct Bent {
    /// By point and face.
    normals: HashMap<(u32, u32), P>,
    /// By point and curve (the faces beside it); the way along it is an edge's to say.
    tangents: HashMap<(u32, [u32; 2]), P>,
}

/// The least cosine between the triangles beside a curve that a smooth surface has there (15 degrees), and
/// the least between the two ends of an edge that is bent (45 degrees).
const SMOOTH: f64 = 0.966;
const BEND: f64 = 0.7;

impl Bent {
    fn new(given: &BoundarySurface, curves: &HashMap<(u32, u32), [u32; 2]>, free: &dyn Fn(u32) -> bool) -> Bent {
        let (x, tris, tags) = (given.points(), given.triangles(), given.tri_face());
        let normals_of: Vec<P> = tris.iter().map(|t| unit(normal(t.map(|v| x[v as usize])))).collect();
        // the faces that go on smoothly into one another at a point
        let mut into: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        for e in given.feature_edges() {
            let [s, t] = e.triangles.map(|t| t as usize);
            if tags[s] != tags[t] && dot(normals_of[s], normals_of[t]) > SMOOTH {
                for v in e.vertices {
                    into.entry((v, tags[s])).or_default().push(tags[t]);
                    into.entry((v, tags[t])).or_default().push(tags[s]);
                }
            }
        }
        let mut sums: HashMap<(u32, u32), P> = HashMap::new();
        for ((t, &f), n) in tris.iter().zip(tags).zip(&normals_of) {
            for i in 0..3 {
                let at = |k: usize| x[t[k % 3] as usize];
                let (u, v) = ([0, 1, 2].map(|k| at(i + 1)[k] - at(i)[k]), [0, 1, 2].map(|k| at(i + 2)[k] - at(i)[k]));
                let angle = dot(unit(u), unit(v)).clamp(-1.0, 1.0).acos();
                let mut add = |f: u32| {
                    let s = sums.entry((t[i], f)).or_insert([0.0; 3]);
                    (0..3).for_each(|k| s[k] += angle * n[k]);
                };
                if free(f) {
                    add(f);
                }
                let mut others = into.get(&(t[i], f)).cloned().unwrap_or_default();
                others.sort_unstable();
                others.dedup();
                others.into_iter().filter(|g| free(*g)).for_each(&mut add);
            }
        }
        let normals = sums.into_iter().map(|(k, n)| (k, unit(n))).collect();
        // a curve's tangent at a point it passes through, not at one it ends in or turns sharply at
        let mut along: HashMap<(u32, [u32; 2]), Vec<u32>> = HashMap::new();
        for (&(a, b), &g) in curves {
            along.entry((a, g)).or_default().push(b);
            along.entry((b, g)).or_default().push(a);
        }
        let mut tangents = HashMap::new();
        for ((v, g), mut to) in along {
            let [a, b] = to[..] else { continue };
            to.sort_unstable();
            let step = |w: u32| [0, 1, 2].map(|k| x[w as usize][k] - x[v as usize][k]);
            let (p, q) = (step(a), step(b));
            if -dot(unit(p), unit(q)) > BEND {
                // (the circle's through the three points)
                let (lp, lq) = (dot(p, p), dot(q, q));
                tangents.insert((v, g), unit([0, 1, 2].map(|k| q[k] / lq - p[k] / lp)));
            }
        }
        Bent { normals, tangents }
    }

    /// Where the face goes through the middle of the edge from `a` to `b`, and its normal there.
    fn on_face(&self, f: u32, e: (u32, u32), a: P, b: P) -> Option<(P, P)> {
        let (n, m) = (*self.normals.get(&(e.0, f))?, *self.normals.get(&(e.1, f))?);
        if dot(n, m) < BEND {
            return None;
        }
        let d = [0, 1, 2].map(|k| b[k] - a[k]);
        let (u, v) = (dot(d, n), -dot(d, m));
        let at = [0, 1, 2].map(|k| 0.5 * (a[k] + b[k]) - (u * n[k] + v * m[k]) / 8.0);
        let s = [0, 1, 2].map(|k| n[k] + m[k]);
        let c = 1.5 * dot(d, s) / dot(d, d).max(1e-300);
        Some((at, unit([0, 1, 2].map(|k| s[k] - c * d[k]))))
    }

    /// The same for a curve, and its tangent there.
    fn on_curve(&self, g: [u32; 2], e: (u32, u32), a: P, b: P) -> Option<(P, P)> {
        let d = [0, 1, 2].map(|k| b[k] - a[k]);
        let (l, w) = (dot(d, d).sqrt(), unit(d));
        let end = |v: u32| self.tangents.get(&(v, g)).map(|t| if dot(*t, w) < 0.0 { t.map(|x| -x) } else { *t });
        let mirrored = |t: P| { let c = 2.0 * dot(t, w); [0, 1, 2].map(|k| c * w[k] - t[k]) };
        // (at its end a curve goes on as it bends in its last edge)
        let (s, t) = match (end(e.0), end(e.1)) {
            (Some(s), Some(t)) => (s, t),
            (Some(s), None) => (s, mirrored(s)),
            (None, Some(t)) => (mirrored(t), t),
            _ => return None,
        };
        if dot(s, t) < BEND {
            return None;
        }
        Some(([0, 1, 2].map(|k| 0.5 * (a[k] + b[k]) + l * (s[k] - t[k]) / 8.0), unit([0, 1, 2].map(|k| 1.5 * d[k] - 0.25 * l * (s[k] + t[k])))))
    }
}

/// Triangle `c` with the points `m` put in on its edges (`m[i]` on the edge from corner i to the next).
fn parts(c: [u32; 3], m: [Option<u32>; 3], x: &[P]) -> Vec<[u32; 3]> {
    let at = |v: u32| x[v as usize];
    match m.iter().flatten().count() {
        0 => vec![c],
        1 => {
            let i = m.iter().position(Option::is_some).unwrap_or(0);
            let (a, b, o, p) = (c[i], c[(i + 1) % 3], c[(i + 2) % 3], m[i].unwrap_or(c[i]));
            vec![[a, p, o], [p, b, o]]
        }
        2 => {
            // (a the corner between the two split edges)
            let i = m.iter().position(Option::is_none).unwrap_or(0);
            let (b, d, a) = (c[i], c[(i + 1) % 3], c[(i + 2) % 3]);
            let (q, p) = (m[(i + 1) % 3].unwrap_or(a), m[(i + 2) % 3].unwrap_or(a));
            // the four sided rest b, d, q, p across its shorter diagonal
            let mut out = vec![[a, p, q]];
            out.extend(if dist2(at(b), at(q)) <= dist2(at(d), at(p)) { [[b, d, q], [b, q, p]] } else { [[b, d, p], [d, q, p]] });
            out
        }
        _ => {
            let [p, q, r] = m.map(|v| v.unwrap_or(c[0]));
            vec![[c[0], p, r], [p, c[1], q], [r, q, c[2]], [p, q, r]]
        }
    }
}

/// The longest edge on a round face, in tolerances: a mesh is held to the surface at the surface's own points,
/// and on facets much longer than its elements it could lie off them between two points unnoticed.
const LONG: f64 = 200.0;

/// The share of the tolerance a free-form face has. The mesh's own nodes are put on an exact face in the end,
/// but on a free-form one they stay on these facets, and a crease of 4 degrees between two of them adds a
/// tenth to the stress read there; this leaves about one degree.
const FREE: f64 = 1.0 / 16.0;

/// `given` with its edges split until none is further than `tol` off its exact face or curve; the faces
/// `frozen` keep their triangles. `None` where nothing was that far off.
pub fn closer(given: &BoundarySurface, analytic: &[Option<AnalyticSurface>], tol: &dyn Fn(P) -> f64, frozen: &[u32]) -> Option<(Vec<P>, Vec<[u32; 3]>, Vec<u32>)> {
    let geometry = Tessellation::new(given, analytic.to_vec());
    let exact = |f: u32| analytic.get(f as usize).is_some_and(|a| a.as_ref().is_some_and(|a| !matches!(a, AnalyticSurface::Plane { .. })));
    let (mut x, mut tris, mut tags) = (given.points().to_vec(), given.triangles().to_vec(), given.tri_face().to_vec());
    let free = |f: u32| analytic.get(f as usize).is_none_or(Option::is_none);
    let mut curves: HashMap<(u32, u32), [u32; 2]> = HashMap::new();
    for e in given.feature_edges() {
        let f = e.triangles.map(|t| tags[t as usize]);
        curves.insert(key(e.vertices[0], e.vertices[1]), [f[0].min(f[1]), f[0].max(f[1])]);
    }
    let still: HashSet<u32> = tris.iter().zip(&tags).filter(|(_, f)| frozen.contains(f)).flat_map(|(t, _)| *t).collect();
    let mut bent = Bent::new(given, &curves, &free);
    // an edge a split of which turned a triangle over is left as it is
    let mut refused: HashSet<(u32, u32)> = HashSet::new();
    let mut any = false;
    for _ in 0..ROUNDS {
        let mut seen: HashSet<(u32, u32)> = HashSet::new();
        let mut split: HashMap<(u32, u32), P> = HashMap::new();
        // the face of each edge that is on no curve
        let mut within: HashMap<(u32, u32), u32> = HashMap::new();
        for (c, &f) in tris.iter().zip(&tags) {
            for i in 0..3 {
                let e = key(c[i], c[(i + 1) % 3]);
                if !seen.insert(e) || refused.contains(&e) || (still.contains(&e.0) && still.contains(&e.1)) {
                    continue;
                }
                let on = curves.get(&e).copied();
                if !on.map_or(exact(f) || free(f), |g| g.iter().any(|&f| exact(f) || free(f))) {
                    continue;
                }
                let (a, b) = (x[e.0 as usize], x[e.1 as usize]);
                let m = [0, 1, 2].map(|k| 0.5 * (a[k] + b[k]));
                let q = match on {
                    Some(g) if free(g[0]) || free(g[1]) => bent.on_curve(g, e, a, b).map(|q| {
                        // (on the exact face beside it, where there is one)
                        g.iter().filter(|f| !free(**f)).filter_map(|f| analytic[*f as usize].as_ref()?.project(q.0)).next().unwrap_or(q.0)
                    }),
                    Some(g) => geometry.project_curve(g, m),
                    None if free(f) => bent.on_face(f, e, a, b).map(|q| q.0),
                    None => geometry.project_face(f, m),
                };
                let Some(q) = q else { continue };
                // (further off than a quarter of the edge is another part of the surface)
                let off = dist2(q, m).sqrt();
                let length = dist2(a, b).sqrt();
                // (a free-form face's edge by the finest place it goes through: left whole beside facets that were
                // split there, it would make a crease with them)
                let tol = if on.map_or(free(f), |g| free(g[0]) || free(g[1])) {
                    FREE * (0..=8).map(|i| tol([0, 1, 2].map(|k| a[k] + (b[k] - a[k]) * f64::from(i) / 8.0))).fold(f64::INFINITY, f64::min)
                } else {
                    tol(m)
                };
                if q.iter().all(|v| v.is_finite()) && (off > tol || length > LONG * tol) && off < 0.25 * length {
                    split.insert(e, q);
                    within.insert(e, f);
                }
            }
        }
        // the splits that turn no triangle over, found by taking away those that do
        let made = loop {
            if split.is_empty() {
                break None;
            }
            let (mut y, mut id) = (x.clone(), HashMap::new());
            let mut order: Vec<_> = split.iter().collect();
            order.sort_unstable_by_key(|e| *e.0);
            for (e, q) in order {
                id.insert(*e, y.len() as u32);
                y.push(*q);
            }
            let (mut t2, mut f2, mut bad) = (Vec::with_capacity(tris.len() + 3 * id.len()), Vec::with_capacity(tris.len() + 3 * id.len()), Vec::new());
            for (c, &f) in tris.iter().zip(&tags) {
                let edges = [0, 1, 2].map(|i| key(c[i], c[(i + 1) % 3]));
                let new = parts(*c, edges.map(|e| id.get(&e).copied()), &y);
                if new.len() > 1 {
                    let n = normal(c.map(|v| y[v as usize]));
                    let fine = |t: &[u32; 3]| {
                        let c = t.map(|v| y[v as usize]);
                        let m = normal(c);
                        let along = |n: P| dot(m, n) > TURN * (dot(m, m) * dot(n, n)).sqrt();
                        // (a coarse facet may itself lie across its face)
                        along(n) || exact(f) && geometry.face_normal(f, [0, 1, 2].map(|k| (c[0][k] + c[1][k] + c[2][k]) / 3.0)).is_some_and(along)
                    };
                    if !new.iter().all(fine) {
                        bad.extend(edges);
                    }
                }
                f2.extend(std::iter::repeat_n(f, new.len()));
                t2.extend(new);
            }
            if bad.is_empty() {
                break Some((y, t2, f2, id));
            }
            for e in bad {
                split.remove(&e);
                refused.insert(e);
            }
        };
        let Some((y, t2, f2, id)) = made else { break };
        for (e, v) in id {
            let (a, b) = (x[e.0 as usize], x[e.1 as usize]);
            let on = curves.get(&e).copied();
            if let Some(g) = on.filter(|g| free(g[0]) || free(g[1])) {
                if let Some((_, t)) = bent.on_curve(g, e, a, b) {
                    bent.tangents.insert((v, g), t);
                }
            }
            let mut beside: Vec<u32> = on.map_or_else(Vec::new, |g| g.to_vec());
            if on.is_none() {
                beside.extend(within.get(&e));
            }
            for f in beside.into_iter().filter(|f| free(*f)) {
                if let Some((_, n)) = bent.on_face(f, e, a, b) {
                    bent.normals.insert((v, f), n);
                }
            }
            if let Some(g) = curves.remove(&e) {
                curves.insert(key(e.0, v), g);
                curves.insert(key(e.1, v), g);
            }
        }
        (x, tris, tags, any) = (y, t2, f2, true);
    }
    any.then_some((x, tris, tags))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fieldcraft_mesh::surface::SurfaceOptions;

    /// The same cylinder in facets of 20 degrees with its round face given as free-form: its own normals and
    /// curves bring it within a twentieth of what the facets were off.
    #[test]
    fn a_free_form_face_is_bent_by_its_own_normals() {
        let (s, _, options) = cylinder(18);
        let sag = 2.5 * (1.0 - (std::f64::consts::PI / 18.0).cos());
        let faces = vec![None, Some(AnalyticSurface::Plane { normal: [0.0, 0.0, -1.0], point: [0.0; 3] }), Some(AnalyticSurface::Plane { normal: [0.0, 0.0, 1.0], point: [0.0, 0.0, 3.0] })];
        let (x, t, f) = closer(&s, &faces, &|_| 0.002, &[]).unwrap();
        BoundarySurface::new(&x, &t, &f, &options).unwrap();
        let mut round = 0;
        for (c, _) in t.iter().zip(&f).filter(|(_, f)| **f == 0) {
            for i in 0..3 {
                let (a, b) = (x[c[i] as usize], x[c[(i + 1) % 3] as usize]);
                for q in [a, [0, 1, 2].map(|k| 0.5 * (a[k] + b[k]))] {
                    let off = (q[0].hypot(q[1]) - 2.5).abs();
                    assert!(off < 0.05 * sag + 0.002, "{off} of {sag} at {q:?}");
                }
                round += 1;
            }
        }
        assert!(round > 3 * 2 * 18 * 2);
        assert!(x.iter().zip(0..).all(|(q, _)| q[2] >= -1e-12 && q[2] <= 3.0 + 1e-12));
    }

    /// A cylinder in eight facets comes within the tolerance of itself, its flat ends stay flat, and it
    /// stays closed.
    #[test]
    fn a_cylinder_in_a_few_facets_is_made_round() {
        let (r, h) = (2.5, 3.0);
        let (s, faces, options) = cylinder(8);
        assert!(closer(&s, &faces, &|_| 1.0, &[]).is_none());
        assert!(closer(&s, &faces, &|_| 0.002, &[0, 1, 2]).is_none());
        let (x, t, f) = closer(&s, &faces, &|_| 0.002, &[]).unwrap();
        let made = BoundarySurface::new(&x, &t, &f, &options).unwrap();
        let exact = std::f64::consts::PI * r * r * h;
        assert!((made.volume() / exact - 1.0).abs() < 2e-3, "{} of {exact}", made.volume());
        // (its flat ends' middles are the only points off the round)
        assert_eq!(x.iter().filter(|q| (q[0].hypot(q[1]) - r).abs() > 1e-9).count(), 2);
    }

    /// 2.5 mm in radius and 3 mm high, in `n` facets.
    fn cylinder(n: u32) -> (BoundarySurface, Vec<Option<AnalyticSurface>>, SurfaceOptions) {
        let (r, h) = (2.5, 3.0);
        let mut p: Vec<P> = Vec::new();
        for z in [0.0, h] {
            for i in 0..n {
                let a = std::f64::consts::TAU * f64::from(i) / f64::from(n);
                p.push([r * a.cos(), r * a.sin(), z]);
            }
        }
        p.extend([[0.0, 0.0, 0.0], [0.0, 0.0, h]]);
        let (mut t, mut f) = (Vec::new(), Vec::new());
        for i in 0..n {
            let j = (i + 1) % n;
            t.extend([[i, j, n + j], [i, n + j, n + i], [2 * n, j, i], [2 * n + 1, n + i, n + j]]);
            f.extend([0, 0, 1, 2]);
        }
        let faces = vec![
            Some(AnalyticSurface::Cylinder { origin: [0.0; 3], axis: [0.0, 0.0, 1.0], radius: r }),
            Some(AnalyticSurface::Plane { normal: [0.0, 0.0, -1.0], point: [0.0; 3] }),
            Some(AnalyticSurface::Plane { normal: [0.0, 0.0, 1.0], point: [0.0, 0.0, h] }),
        ];
        let options = SurfaceOptions { weld_distance: 0.0, ..SurfaceOptions::default() };
        let s = BoundarySurface::new(&p, &t, &f, &options).unwrap().smooth_inside(&[true; 3]);
        (s, faces, options)
    }
}
